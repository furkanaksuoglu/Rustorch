//! `rustorch.nn`: `Parameter`, `Module`, `Sequential`, `ModuleList` and the layers.

use super::{int_args, new_size, type_name};
use crate::{
    Conv2d, DType, Embedding, LayerNorm, Linear, RunningStatistics, Scalar, Tensor, TensorError,
};
use pyo3::exceptions::{
    PyAttributeError, PyIndexError, PyKeyError, PyNotImplementedError, PyRecursionError,
    PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyIterator, PyList, PyMapping, PySlice, PyString, PyTuple};
use pyo3::{PyTraverseError, PyVisit, ffi};
use std::cell::Cell;
use std::collections::HashSet;

/// How many modules may be inside each other in a call, `train` or `repr`. Python's own limit
/// does not stop native calls before they overflow the stack, which ends the process.
const MAX_NESTING: usize = 200;

thread_local! {
    static NESTING: Cell<usize> = const { Cell::new(0) };
}

/// Counts one level of nesting until it is dropped.
struct Nested;

impl Nested {
    fn enter() -> PyResult<Self> {
        NESTING.with(|depth| {
            if depth.get() >= MAX_NESTING {
                return Err(PyRecursionError::new_err(format!(
                    "maximum recursion depth exceeded: more than {MAX_NESTING} nested modules"
                )));
            }
            depth.set(depth.get() + 1);
            Ok(Self)
        })
    }
}

impl Drop for Nested {
    fn drop(&mut self) {
        NESTING.with(|depth| depth.set(depth.get() - 1));
    }
}

/// A tensor that `Module.parameters` finds. It shares its memory with `data`.
#[pyclass(module = "rustorch.nn", extends = Tensor)]
pub(super) struct Parameter;

#[pymethods]
impl Parameter {
    #[new]
    #[pyo3(signature = (data, requires_grad = true))]
    fn new(data: PyRef<'_, Tensor>, requires_grad: bool) -> PyResult<PyClassInitializer<Self>> {
        let mut tensor = data.detach();
        tensor.set_requires_grad(requires_grad)?;
        Ok(PyClassInitializer::from(tensor).add_subclass(Self))
    }

    fn __repr__(slf: PyRef<'_, Self>) -> String {
        format!("Parameter containing:\n{}", slf.as_super().__repr__())
    }
}

/// The base of all layers and models. Python subclasses define `forward`.
#[pyclass(module = "rustorch.nn", subclass)]
pub(super) struct Module {
    #[pyo3(get, set)]
    training: bool,
    /// The attributes that are a `Parameter`, a `Module` or a buffer (any other tensor that
    /// belongs to the state of the model), or None in place of one.
    members: Py<PyDict>,
    /// Other attributes of a bare `Module` or `Linear`, which have no `__dict__`. PyO3's own
    /// `dict` option hides them from the garbage collector, so cycles would leak.
    others: Py<PyDict>,
}

impl Module {
    fn with_members(members: Bound<'_, PyDict>) -> Self {
        Self {
            training: true,
            others: PyDict::new(members.py()).unbind(),
            members: members.unbind(),
        }
    }

    fn members<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyDict> {
        slf.borrow().members.bind(slf.py()).clone()
    }

    fn others<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyDict> {
        slf.borrow().others.bind(slf.py()).clone()
    }

    /// The direct child modules, in a list that Python code cannot change meanwhile.
    fn children<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<(String, Bound<'py, Self>)>> {
        let mut children = Vec::new();
        for (name, value) in Self::members(slf) {
            if let Ok(child) = value.cast_into::<Self>() {
                children.push((name.extract()?, child));
            }
        }
        Ok(children)
    }

    /// This module and everything inside it, each one once, with names like "layers.first".
    fn tree<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<(String, Bound<'py, Self>)>> {
        let mut seen = HashSet::new();
        let mut found = Vec::new();
        let mut waiting = vec![(String::new(), slf.clone())];
        while let Some((name, module)) = waiting.pop() {
            if seen.insert(module.as_ptr()) {
                for (child_name, child) in Self::children(&module)?.into_iter().rev() {
                    waiting.push((join(&name, &child_name), child));
                }
                found.push((name, module));
            }
        }
        Ok(found)
    }

    fn all_parameters<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<Vec<(String, Bound<'py, Parameter>)>> {
        let mut seen = HashSet::new();
        let mut found = Vec::new();
        for (prefix, module) in Self::tree(slf)? {
            for (key, value) in Self::members(&module) {
                if let Ok(parameter) = value.cast::<Parameter>()
                    && seen.insert(parameter.as_ptr())
                {
                    let name = join(&prefix, &key.extract::<String>()?);
                    found.push((name, parameter.clone()));
                }
            }
        }
        Ok(found)
    }

    /// The layers and their names. A layer replaced by None keeps its place, and calling the
    /// model then raises an error.
    fn layers<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
        Self::members(slf)
            .into_iter()
            .filter(|(_, value)| !value.is_instance_of::<Tensor>())
            .map(|(name, value)| Ok((name.extract()?, value)))
            .collect()
    }

    fn add_layer(slf: &Bound<'_, Self>, name: &str, module: &Bound<'_, PyAny>) -> PyResult<()> {
        if !module.is_none() && !module.is_instance_of::<Self>() {
            return Err(PyTypeError::new_err(format!(
                "{} is not a Module subclass",
                type_name(module)
            )));
        }
        if name.is_empty() || name.contains('.') {
            return Err(PyKeyError::new_err(format!(
                "module name can't be empty or contain \".\", got: \"{name}\""
            )));
        }
        let members = Self::members(slf);
        if !members.contains(name)? && slf.hasattr(name)? {
            return Err(PyKeyError::new_err(format!(
                "attribute '{name}' already exists"
            )));
        }
        members.set_item(name, module)
    }

    fn layer<'py>(slf: &Bound<'py, Self>, index: isize) -> PyResult<(String, Bound<'py, PyAny>)> {
        let mut layers = Self::layers(slf)?;
        let position = if index < 0 {
            index.checked_add_unsigned(layers.len())
        } else {
            Some(index)
        };
        match position.and_then(|position| usize::try_from(position).ok()) {
            Some(position) if position < layers.len() => Ok(layers.swap_remove(position)),
            _ => Err(PyIndexError::new_err(format!(
                "index {index} is out of range"
            ))),
        }
    }

    /// Every parameter and buffer with its name in `state_dict`: a shared one appears under each
    /// name.
    fn state<'py>(
        slf: &Bound<'py, Self>,
        prefix: &str,
        found: &mut Vec<(String, Bound<'py, Tensor>)>,
    ) -> PyResult<()> {
        let _nested = Nested::enter()?;
        for buffers in [false, true] {
            for (key, value) in Self::members(slf) {
                if let Ok(tensor) = value.cast_into::<Tensor>()
                    && tensor.is_instance_of::<Parameter>() != buffers
                {
                    found.push((join(prefix, &key.extract::<String>()?), tensor));
                }
            }
        }
        for (name, child) in Self::children(slf)? {
            Self::state(&child, &join(prefix, &name), found)?;
        }
        Ok(())
    }

    fn all_buffers<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<(String, Bound<'py, Tensor>)>> {
        let mut seen = HashSet::new();
        let mut found = Vec::new();
        for (prefix, module) in Self::tree(slf)? {
            for (key, value) in Self::members(&module) {
                if let Ok(buffer) = value.cast_into::<Tensor>()
                    && !buffer.is_instance_of::<Parameter>()
                    && seen.insert(buffer.as_ptr())
                {
                    found.push((join(&prefix, &key.extract::<String>()?), buffer));
                }
            }
        }
        Ok(found)
    }
}

/// The result of `load_state_dict`, a named tuple as in PyTorch.
fn incompatible_keys(
    py: Python<'_>,
    missing: Vec<String>,
    unexpected: Vec<String>,
) -> PyResult<Bound<'_, PyAny>> {
    static TYPE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let class = TYPE.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        let fields = ("_IncompatibleKeys", ("missing_keys", "unexpected_keys"));
        let class = py
            .import("collections")?
            .call_method1("namedtuple", fields)?;
        Ok(class.unbind())
    })?;
    class.bind(py).call1((missing, unexpected))
}

fn quoted(names: &[String]) -> String {
    let names: Vec<_> = names.iter().map(|name| format!("\"{name}\"")).collect();
    names.join(", ")
}

fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.into()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Set an attribute the way `object` does, or delete it if `value` is None.
fn set_plain_attribute(
    module: &Bound<'_, Module>,
    name: &Bound<'_, PyString>,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    // Descriptors such as `training` and `in_features` belong to the type.
    if !module.hasattr("__dict__")? && !module.get_type().hasattr(name)? {
        let others = Module::others(module);
        return match value {
            Some(value) => others.set_item(name, value),
            None if others.contains(name)? => others.del_item(name),
            None => Err(missing(module, name)),
        };
    }
    let value = value.map_or(std::ptr::null_mut(), Bound::as_ptr);
    // SAFETY: `module` and `name` are valid Python objects, the GIL is held, and a null
    // `value` means deleting the attribute.
    let status = unsafe { ffi::PyObject_GenericSetAttr(module.as_ptr(), name.as_ptr(), value) };
    if status == 0 {
        Ok(())
    } else {
        Err(PyErr::fetch(module.py()))
    }
}

fn missing(module: &Bound<'_, Module>, name: &Bound<'_, PyString>) -> PyErr {
    PyAttributeError::new_err(format!(
        "'{}' object has no attribute '{name}'",
        type_name(module)
    ))
}

#[pymethods]
impl Module {
    /// Subclasses may take any arguments; their `__init__` handles them.
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        Self::with_members(PyDict::new(py))
    }

    /// Only called for names that are not plain attributes.
    fn __getattr__<'py>(
        slf: &Bound<'py, Self>,
        name: &Bound<'py, PyString>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match Self::members(slf).get_item(name)? {
            Some(member) => Ok(member),
            None => Self::others(slf)
                .get_item(name)?
                .ok_or_else(|| missing(slf, name)),
        }
    }

    fn __setattr__(
        slf: &Bound<'_, Self>,
        name: &Bound<'_, PyString>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let members = Self::members(slf);
        if value.is_instance_of::<Parameter>() || value.is_instance_of::<Self>() {
            // A plain attribute of the same name would hide the member.
            let plain = match slf.getattr("__dict__") {
                Ok(plain) => plain,
                Err(_) => Self::others(slf).into_any(),
            };
            if plain.contains(name)? {
                plain.del_item(name)?;
            }
            // So would a class attribute, and the parameter could never be read.
            let is_new = value.is_instance_of::<Parameter>() && !members.contains(name)?;
            if is_new && slf.hasattr(name)? {
                return Err(PyKeyError::new_err(format!(
                    "attribute '{name}' already exists"
                )));
            }
            return members.set_item(name, value);
        }
        if members.contains(name)? {
            let is_buffer = |member: &Bound<'_, PyAny>| {
                member.is_instance_of::<Tensor>() && !member.is_instance_of::<Parameter>()
            };
            let old = members.get_item(name)?;
            if value.is_none() || is_buffer(value) && old.is_some_and(|old| is_buffer(&old)) {
                return members.set_item(name, value);
            }
            // Otherwise the parameter would silently stop being trained.
            return Err(PyTypeError::new_err(format!(
                "cannot assign '{}' as '{name}' (Parameter, Module or None expected)",
                type_name(value)
            )));
        }
        set_plain_attribute(slf, name, Some(value))
    }

    fn __delattr__(slf: &Bound<'_, Self>, name: &Bound<'_, PyString>) -> PyResult<()> {
        let members = Self::members(slf);
        if members.contains(name)? {
            return members.del_item(name);
        }
        set_plain_attribute(slf, name, None)
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _nested = Nested::enter()?;
        if !slf.hasattr("forward")? {
            return Err(PyNotImplementedError::new_err(format!(
                "Module [{}] is missing the required \"forward\" function",
                type_name(slf)
            )));
        }
        slf.getattr("forward")?.call(args, kwargs)
    }

    /// An iterator over (name, parameter), with every parameter once.
    fn named_parameters<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let items = Self::all_parameters(slf)?.into_iter();
        PyList::new(slf.py(), items.collect::<Vec<_>>())?.try_iter()
    }

    fn parameters<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let items = Self::all_parameters(slf)?.into_iter().map(|(_, p)| p);
        PyList::new(slf.py(), items.collect::<Vec<_>>())?.try_iter()
    }

    /// Adds a tensor that is saved with the model, but that optimizers do not change.
    #[pyo3(signature = (name, tensor, persistent = true))]
    fn register_buffer(
        slf: &Bound<'_, Self>,
        name: &str,
        tensor: Option<&Bound<'_, Tensor>>,
        persistent: bool,
    ) -> PyResult<()> {
        if !persistent {
            return Err(PyNotImplementedError::new_err(
                "register_buffer(persistent=False) is not supported",
            ));
        }
        if name.is_empty() || name.contains('.') {
            return Err(PyKeyError::new_err(format!(
                "buffer name can't be empty or contain \".\", got: \"{name}\""
            )));
        }
        let members = Self::members(slf);
        let old = members.get_item(name)?;
        let is_buffer = old.is_some_and(|old| {
            old.is_instance_of::<Tensor>() && !old.is_instance_of::<Parameter>()
        });
        if !is_buffer && slf.hasattr(name)? {
            return Err(PyKeyError::new_err(format!(
                "attribute '{name}' already exists"
            )));
        }
        members.set_item(name, tensor)
    }

    /// An iterator over (name, buffer), with every buffer once.
    fn named_buffers<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(slf.py(), Self::all_buffers(slf)?)?.try_iter()
    }

    fn buffers<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let items = Self::all_buffers(slf)?
            .into_iter()
            .map(|(_, buffer)| buffer);
        PyList::new(slf.py(), items.collect::<Vec<_>>())?.try_iter()
    }

    /// The parameters and buffers by name. They share their memory with the model.
    fn state_dict<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let mut found = Vec::new();
        Self::state(slf, "", &mut found)?;
        let result = ordered_dict(slf.py())?.call0()?;
        for (name, parameter) in found {
            let tensor = parameter.borrow().detach();
            result.set_item(name, Bound::new(slf.py(), tensor)?)?;
        }
        Ok(result)
    }

    /// Copies values into the parameters. If anything does not fit, nothing is changed.
    #[pyo3(signature = (state_dict, strict = true))]
    fn load_state_dict<'py>(
        slf: &Bound<'py, Self>,
        state_dict: &Bound<'py, PyAny>,
        strict: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let state = state_dict.cast::<PyMapping>().map_err(|_| {
            PyTypeError::new_err(format!(
                "Expected state_dict to be dict-like, got {}.",
                type_name(state_dict)
            ))
        })?;
        let mut parameters = Vec::new();
        Self::state(slf, "", &mut parameters)?;
        let mut unexpected = Vec::new();
        let names: HashSet<&str> = parameters.iter().map(|(name, _)| name.as_str()).collect();
        for key in state.keys()? {
            let key: String = key.extract()?;
            if !names.contains(key.as_str()) {
                unexpected.push(key);
            }
        }
        let (mut missing, mut misfits, mut copies) = (Vec::new(), Vec::new(), Vec::new());
        for (name, parameter) in &parameters {
            if !state.contains(name)? {
                missing.push(name.clone());
                continue;
            }
            let value = state.get_item(name)?;
            let Ok(value) = value.cast_into::<Tensor>() else {
                misfits.push(format!(
                    "While copying the parameter named \"{name}\", expected a Tensor."
                ));
                continue;
            };
            let (from, to) = (value.borrow().py_shape(), parameter.borrow().py_shape());
            if from != to {
                misfits.push(format!(
                    "size mismatch for {name}: copying a param with shape {from:?} from \
                     checkpoint, the shape in current model is {to:?}."
                ));
            }
            copies.push((parameter, value));
        }
        let mut errors = Vec::new();
        if strict && !missing.is_empty() {
            errors.push(format!(
                "Missing key(s) in state_dict: {}. ",
                quoted(&missing)
            ));
        }
        if strict && !unexpected.is_empty() {
            errors.push(format!(
                "Unexpected key(s) in state_dict: {}. ",
                quoted(&unexpected)
            ));
        }
        errors.append(&mut misfits);
        if !errors.is_empty() {
            return Err(PyRuntimeError::new_err(format!(
                "Error(s) in loading state_dict for {}:\n\t{}",
                type_name(slf),
                errors.join("\n\t")
            )));
        }
        crate::no_grad(|| -> PyResult<()> {
            for (parameter, value) in copies {
                let value = value.borrow().snapshot()?;
                let parameter = parameter.borrow();
                parameter.overwrite(value.to(parameter.dtype())?)?;
            }
            Ok(())
        })?;
        incompatible_keys(slf.py(), missing, unexpected)
    }

    fn zero_grad(slf: &Bound<'_, Self>) -> PyResult<()> {
        for (_, parameter) in Self::all_parameters(slf)? {
            parameter.borrow().as_super().clear_grad();
        }
        Ok(())
    }

    /// Goes through the children's own `train`, which a subclass may override.
    #[pyo3(signature = (mode = true))]
    fn train<'py>(slf: &Bound<'py, Self>, mode: bool) -> PyResult<Bound<'py, Self>> {
        let _nested = Nested::enter()?;
        slf.borrow_mut().training = mode;
        for (_, child) in Self::children(slf)? {
            child.call_method1("train", (mode,))?;
        }
        Ok(slf.clone())
    }

    fn eval<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let _nested = Nested::enter()?;
        slf.call_method1("train", (false,))
    }

    /// What `repr` shows for the module itself; subclasses may override it.
    fn extra_repr(&self) -> &'static str {
        ""
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let _nested = Nested::enter()?;
        let extra: String = slf.call_method0("extra_repr")?.extract()?;
        let mut lines: Vec<String> = extra.lines().map(String::from).collect();
        let short = lines.len() <= 1;
        let is_list = slf.is_instance_of::<ModuleList>();
        let children = if is_list || slf.is_instance_of::<Sequential>() {
            Self::layers(slf)?
        } else {
            Self::children(slf)?
                .into_iter()
                .map(|(name, child)| (name, child.into_any()))
                .collect()
        };
        let mut texts = Vec::new();
        for (name, child) in &children {
            texts.push((name, child.repr()?.to_string().replace('\n', "\n  ")));
        }
        // A list shows equal neighbors as one line, like "(0-3): 4 x Block()".
        for group in texts.chunk_by(|(_, a), (_, b)| is_list && a == b) {
            let ((first, text), (last, _)) = (&group[0], &group[group.len() - 1]);
            lines.push(match group.len() {
                1 => format!("({first}): {text}"),
                count => format!("({first}-{last}): {count} x {text}"),
            });
        }
        let content = if short && children.is_empty() {
            extra
        } else {
            format!("\n  {}\n", lines.join("\n  "))
        };
        Ok(format!("{}({content})", type_name(slf)))
    }

    /// Lets Python's garbage collector see the members.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.members)?;
        visit.call(&self.others)
    }
}

#[pyclass(name = "Linear", module = "rustorch.nn", extends = Module)]
pub(super) struct PyLinear {
    #[pyo3(get)]
    in_features: usize,
    #[pyo3(get)]
    out_features: usize,
}

#[pymethods]
impl PyLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, bias = true, *, dtype = "float32"))]
    fn new(
        py: Python<'_>,
        in_features: usize,
        out_features: usize,
        bias: bool,
        dtype: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let layer = Linear::new(in_features, out_features, bias, dtype.parse()?)?;
        let members = PyDict::new(py);
        members.set_item("weight", Bound::new(py, (Parameter, layer.weight))?)?;
        let bias = layer.bias.map(|bias| Bound::new(py, (Parameter, bias)));
        members.set_item("bias", bias.transpose()?)?;
        let layer = Self {
            in_features,
            out_features,
        };
        Ok(PyClassInitializer::from(Module::with_members(members)).add_subclass(layer))
    }

    fn forward(slf: &Bound<'_, Self>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        let weight = slf.getattr("weight")?;
        let bias = slf.getattr("bias")?;
        py_linear(input, weight.extract()?, bias.extract()?)
    }

    fn extra_repr(slf: &Bound<'_, Self>) -> PyResult<String> {
        let layer = slf.borrow();
        let bias = if slf.getattr("bias")?.is_none() {
            "False"
        } else {
            "True"
        };
        Ok(format!(
            "in_features={}, out_features={}, bias={bias}",
            layer.in_features, layer.out_features
        ))
    }
}

#[pyclass(name = "Conv2d", module = "rustorch.nn", extends = Module)]
pub(super) struct PyConv2d {
    #[pyo3(get)]
    in_channels: usize,
    #[pyo3(get)]
    out_channels: usize,
    #[pyo3(get)]
    kernel_size: (usize, usize),
    #[pyo3(get)]
    stride: (usize, usize),
    #[pyo3(get)]
    padding: (usize, usize),
}

#[pymethods]
impl PyConv2d {
    /// `kernel_size`, `stride` and `padding` are an int, or two for the height and the width.
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride = None, padding = None, *, bias = true, dtype = "float32"))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: &Bound<'_, PyAny>,
        stride: Option<&Bound<'_, PyAny>>,
        padding: Option<&Bound<'_, PyAny>>,
        bias: bool,
        dtype: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let py = kernel_size.py();
        let layer = Conv2d::new(
            in_channels,
            out_channels,
            size_pair("kernel_size", Some(kernel_size), 0)?,
            size_pair("stride", stride, 1)?,
            size_pair("padding", padding, 0)?,
            bias,
            dtype.parse()?,
        )?;
        let members = PyDict::new(py);
        let shape = &layer.weight.shape;
        let sizes = Self {
            in_channels,
            out_channels,
            kernel_size: (shape[2], shape[3]),
            stride: layer.stride.into(),
            padding: layer.padding.into(),
        };
        members.set_item("weight", Bound::new(py, (Parameter, layer.weight))?)?;
        let bias = layer.bias.map(|bias| Bound::new(py, (Parameter, bias)));
        members.set_item("bias", bias.transpose()?)?;
        Ok(PyClassInitializer::from(Module::with_members(members)).add_subclass(sizes))
    }

    fn forward(slf: &Bound<'_, Self>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        let (weight, bias) = (slf.getattr("weight")?, slf.getattr("bias")?);
        let bias: Option<PyRef<'_, Tensor>> = bias.extract()?;
        let layer = slf.borrow();
        Ok(crate::conv2d(
            &input,
            &*weight.extract::<PyRef<'_, Tensor>>()?,
            bias.as_deref(),
            layer.stride.into(),
            layer.padding.into(),
        )?)
    }

    fn extra_repr(slf: &Bound<'_, Self>) -> PyResult<String> {
        let layer = slf.borrow();
        let mut text = format!(
            "{}, {}, kernel_size={:?}, stride={:?}",
            layer.in_channels, layer.out_channels, layer.kernel_size, layer.stride
        );
        if layer.padding != (0, 0) {
            text += &format!(", padding={:?}", layer.padding);
        }
        if slf.getattr("bias")?.is_none() {
            text += ", bias=False";
        }
        Ok(text)
    }
}

/// `kernel_size`, `stride` and `padding` as they were given, like PyTorch.
#[pyclass(name = "MaxPool2d", module = "rustorch.nn", extends = Module)]
pub(super) struct MaxPool2d {
    #[pyo3(get)]
    kernel_size: Py<PyAny>,
    #[pyo3(get)]
    stride: Py<PyAny>,
    #[pyo3(get)]
    padding: Py<PyAny>,
}

#[pymethods]
impl MaxPool2d {
    #[new]
    #[pyo3(signature = (kernel_size, stride = None, padding = None))]
    fn new(
        kernel_size: &Bound<'_, PyAny>,
        stride: Option<&Bound<'_, PyAny>>,
        padding: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let py = kernel_size.py();
        let layer = Self {
            kernel_size: kernel_size.clone().unbind(),
            stride: stride.unwrap_or(kernel_size).clone().unbind(),
            padding: match padding {
                Some(padding) => padding.clone().unbind(),
                None => 0i64.into_pyobject(py)?.into_any().unbind(),
            },
        };
        Ok(PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(layer))
    }

    fn forward(&self, py: Python<'_>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        let [kernel_size, stride, padding] =
            [&self.kernel_size, &self.stride, &self.padding].map(|value| value.bind(py));
        py_max_pool2d(input, kernel_size, Some(stride), Some(padding))
    }

    fn extra_repr(&self) -> String {
        format!(
            "kernel_size={}, stride={}, padding={}, dilation=1, ceil_mode=False",
            self.kernel_size, self.stride, self.padding
        )
    }
}

#[pyfunction]
#[pyo3(name = "max_pool2d", signature = (input, kernel_size, stride = None, padding = None))]
pub(super) fn py_max_pool2d(
    input: PyRef<'_, Tensor>,
    kernel_size: &Bound<'_, PyAny>,
    stride: Option<&Bound<'_, PyAny>>,
    padding: Option<&Bound<'_, PyAny>>,
) -> PyResult<Tensor> {
    let kernel = size_pair("kernel_size", Some(kernel_size), 0)?;
    let stride = match stride {
        Some(stride) => size_pair("stride", Some(stride), 0)?,
        None => kernel,
    };
    let padding = size_pair("padding", padding, 0)?;
    Ok(crate::max_pool2d(&input, kernel, stride, padding)?)
}

/// `kernel_size`, `stride` and `padding` as they were given, like PyTorch.
#[pyclass(name = "AvgPool2d", module = "rustorch.nn", extends = Module)]
pub(super) struct AvgPool2d {
    #[pyo3(get)]
    kernel_size: Py<PyAny>,
    #[pyo3(get)]
    stride: Py<PyAny>,
    #[pyo3(get)]
    padding: Py<PyAny>,
    #[pyo3(get)]
    count_include_pad: bool,
}

#[pymethods]
impl AvgPool2d {
    #[new]
    #[pyo3(signature = (kernel_size, stride = None, padding = None, *, count_include_pad = true))]
    fn new(
        kernel_size: &Bound<'_, PyAny>,
        stride: Option<&Bound<'_, PyAny>>,
        padding: Option<&Bound<'_, PyAny>>,
        count_include_pad: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let py = kernel_size.py();
        let layer = Self {
            kernel_size: kernel_size.clone().unbind(),
            stride: stride.unwrap_or(kernel_size).clone().unbind(),
            padding: match padding {
                Some(padding) => padding.clone().unbind(),
                None => 0i64.into_pyobject(py)?.into_any().unbind(),
            },
            count_include_pad,
        };
        Ok(PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(layer))
    }

    fn forward(&self, py: Python<'_>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        let [kernel_size, stride, padding] =
            [&self.kernel_size, &self.stride, &self.padding].map(|value| value.bind(py));
        let include = self.count_include_pad;
        py_avg_pool2d(input, kernel_size, Some(stride), Some(padding), include)
    }

    fn extra_repr(&self) -> String {
        format!(
            "kernel_size={}, stride={}, padding={}",
            self.kernel_size, self.stride, self.padding
        )
    }
}

#[pyfunction]
#[pyo3(name = "avg_pool2d", signature = (input, kernel_size, stride = None, padding = None, *, count_include_pad = true))]
pub(super) fn py_avg_pool2d(
    input: PyRef<'_, Tensor>,
    kernel_size: &Bound<'_, PyAny>,
    stride: Option<&Bound<'_, PyAny>>,
    padding: Option<&Bound<'_, PyAny>>,
    count_include_pad: bool,
) -> PyResult<Tensor> {
    let kernel = size_pair("kernel_size", Some(kernel_size), 0)?;
    let stride = match stride {
        Some(stride) => size_pair("stride", Some(stride), 0)?,
        None => kernel,
    };
    let padding = size_pair("padding", padding, 0)?;
    let result = crate::avg_pool2d(&input, kernel, stride, padding, count_include_pad)?;
    Ok(result)
}

/// `output_size` is an int, or two ints or None for the height and the width.
#[pyclass(name = "AdaptiveAvgPool2d", module = "rustorch.nn", extends = Module)]
pub(super) struct AdaptiveAvgPool2d {
    #[pyo3(get)]
    output_size: Py<PyAny>,
}

#[pymethods]
impl AdaptiveAvgPool2d {
    #[new]
    fn new(py: Python<'_>, output_size: Py<PyAny>) -> PyClassInitializer<Self> {
        let layer = Self { output_size };
        PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(layer)
    }

    fn forward(&self, py: Python<'_>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        py_adaptive_avg_pool2d(input, self.output_size.bind(py))
    }

    fn extra_repr(&self) -> String {
        format!("output_size={}", self.output_size)
    }
}

#[pyfunction]
#[pyo3(name = "adaptive_avg_pool2d")]
pub(super) fn py_adaptive_avg_pool2d(
    input: PyRef<'_, Tensor>,
    output_size: &Bound<'_, PyAny>,
) -> PyResult<Tensor> {
    let sizes: [Option<usize>; 2] = match output_size.extract::<usize>() {
        Ok(size) => [Some(size); 2],
        Err(_) => output_size.extract().map_err(|_| {
            PyTypeError::new_err("output_size must be an int >= 0, or a pair of those or None")
        })?,
    };
    Ok(crate::adaptive_avg_pool2d(&input, sizes)?)
}

macro_rules! batch_norm_layers {
    ($($layer:ident, $name:literal, $dims:pat, $expected:literal;)*) => {$(
        /// Normalizes each channel with the mean and the variance of the batch, and in `eval`
        /// mode with the averages of those that it has seen.
        #[pyclass(name = $name, module = "rustorch.nn", extends = Module)]
        pub(super) struct $layer {
            #[pyo3(get)]
            num_features: usize,
            #[pyo3(get)]
            eps: f64,
            #[pyo3(get, set)]
            momentum: Option<f64>,
            #[pyo3(get)]
            affine: bool,
            #[pyo3(get)]
            track_running_stats: bool,
        }

        #[pymethods]
        impl $layer {
            /// `momentum` None means the average of everything that it has seen.
            #[new]
            #[pyo3(signature = (num_features, eps = 1e-5, momentum = Some(0.1), affine = true, track_running_stats = true, *, dtype = "float32"))]
            fn new(
                py: Python<'_>,
                num_features: usize,
                eps: f64,
                momentum: Option<f64>,
                affine: bool,
                track_running_stats: bool,
                dtype: &str,
            ) -> PyResult<PyClassInitializer<Self>> {
                let members = batch_norm_members(py, num_features, affine, track_running_stats, dtype)?;
                let layer = Self { num_features, eps, momentum, affine, track_running_stats };
                Ok(PyClassInitializer::from(Module::with_members(members)).add_subclass(layer))
            }

            fn forward(slf: &Bound<'_, Self>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
                if !matches!(input.shape.len(), $dims) {
                    return Err(PyValueError::new_err(format!(
                        "expected {} input (got {}D input)", $expected, input.shape.len()
                    )));
                }
                let (momentum, eps) = {
                    let layer = slf.borrow();
                    (layer.momentum, layer.eps)
                };
                batch_norm_forward(slf.as_super(), &input, momentum, eps)
            }

            fn extra_repr(&self, py: Python<'_>) -> PyResult<String> {
                let eps = PyFloat::new(py, self.eps).repr()?;
                let momentum = self.momentum.into_pyobject(py)?;
                let name = |value: bool| if value { "True" } else { "False" };
                Ok(format!(
                    "{}, eps={eps}, momentum={momentum}, affine={}, track_running_stats={}",
                    self.num_features, name(self.affine), name(self.track_running_stats)
                ))
            }
        }
    )*};
}

batch_norm_layers! {
    BatchNorm1d, "BatchNorm1d", 2 | 3, "2D or 3D";
    BatchNorm2d, "BatchNorm2d", 4, "4D";
}

fn batch_norm_members<'py>(
    py: Python<'py>,
    channels: usize,
    affine: bool,
    track: bool,
    dtype: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let dtype = dtype.parse()?;
    let members = PyDict::new(py);
    for (name, one) in [("weight", true), ("bias", false)] {
        let tensor = affine.then(|| -> PyResult<_> {
            let mut tensor = constant(channels, one, dtype)?;
            tensor.set_requires_grad(true)?;
            Bound::new(py, (Parameter, tensor))
        });
        members.set_item(name, tensor.transpose()?)?;
    }
    for (name, one) in [("running_mean", false), ("running_var", true)] {
        let tensor = track.then(|| Bound::new(py, constant(channels, one, dtype)?));
        members.set_item(name, tensor.transpose()?)?;
    }
    let count = track.then(|| Bound::new(py, Tensor::zeros_dtype(vec![], DType::Int64)?));
    members.set_item("num_batches_tracked", count.transpose()?)?;
    Ok(members)
}

fn constant(len: usize, one: bool, dtype: DType) -> Result<Tensor, TensorError> {
    if one {
        Tensor::ones_dtype(vec![len], dtype)
    } else {
        Tensor::zeros_dtype(vec![len], dtype)
    }
}

fn batch_norm_forward(
    module: &Bound<'_, Module>,
    input: &Tensor,
    momentum: Option<f64>,
    eps: f64,
) -> PyResult<Tensor> {
    let training = module.borrow().training;
    let get = |name: &str| -> PyResult<Option<PyRef<'_, Tensor>>> {
        Ok(module.getattr(name)?.extract()?)
    };
    let (mean, var) = (get("running_mean")?, get("running_var")?);
    let running = match (&mean, &var) {
        (Some(mean), Some(var)) => Some(RunningStatistics { mean, var }),
        _ => None,
    };
    let mut factor = momentum.unwrap_or(0.0);
    let (weight, bias, count) = (get("weight")?, get("bias")?, get("num_batches_tracked")?);
    if let Some(count) = count.as_ref().filter(|_| training) {
        let batches = count.add_scalar(1i64)?;
        if let (None, Scalar::Int(batches)) = (momentum, batches.item()?) {
            factor = 1.0 / batches as f64;
        }
        crate::no_grad(|| count.overwrite(batches))?;
    }
    Ok(crate::batch_norm(
        input,
        running,
        weight.as_deref(),
        bias.as_deref(),
        training,
        factor,
        eps,
    )?)
}

/// Joins the dimensions from `start_dim` to `end_dim` into one.
#[pyclass(name = "Flatten", module = "rustorch.nn", extends = Module)]
pub(super) struct Flatten {
    #[pyo3(get)]
    start_dim: isize,
    #[pyo3(get)]
    end_dim: isize,
}

#[pymethods]
impl Flatten {
    #[new]
    #[pyo3(signature = (start_dim = 1, end_dim = -1))]
    fn new(py: Python<'_>, start_dim: isize, end_dim: isize) -> PyClassInitializer<Self> {
        let layer = Self { start_dim, end_dim };
        PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(layer)
    }

    fn forward(&self, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        Ok(input.flatten(self.start_dim, self.end_dim)?)
    }

    fn extra_repr(&self) -> String {
        format!("start_dim={}, end_dim={}", self.start_dim, self.end_dim)
    }
}

/// An int for both the height and the width, or a sequence with one or two ints.
fn size_pair(name: &str, value: Option<&Bound<'_, PyAny>>, default: usize) -> PyResult<[usize; 2]> {
    let Some(value) = value else {
        return Ok([default; 2]);
    };
    let sizes = int_args(&PyTuple::new(value.py(), [value])?)
        .map_err(|_| PyTypeError::new_err(format!("{name} must be an int or a pair of ints")))?;
    let pair = match sizes[..] {
        [size] => [size; 2],
        [height, width] => [height, width],
        _ => {
            return Err(PyValueError::new_err(format!(
                "expected {name} to be a single integer value or a list of 2 values, but got \
                 {name}={sizes:?}"
            )));
        }
    };
    if pair[0] < 0 || pair[1] < 0 {
        return Err(PyValueError::new_err(format!(
            "negative {name} is not supported"
        )));
    }
    Ok(pair.map(|size| size as usize))
}

#[pyclass(name = "Embedding", module = "rustorch.nn", extends = Module)]
pub(super) struct PyEmbedding {
    #[pyo3(get)]
    num_embeddings: usize,
    #[pyo3(get)]
    embedding_dim: usize,
}

#[pymethods]
impl PyEmbedding {
    #[new]
    #[pyo3(signature = (num_embeddings, embedding_dim, *, dtype = "float32"))]
    fn new(
        py: Python<'_>,
        num_embeddings: usize,
        embedding_dim: usize,
        dtype: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let layer = Embedding::new(num_embeddings, embedding_dim, dtype.parse()?)?;
        let members = PyDict::new(py);
        members.set_item("weight", Bound::new(py, (Parameter, layer.weight))?)?;
        let layer = Self {
            num_embeddings,
            embedding_dim,
        };
        Ok(PyClassInitializer::from(Module::with_members(members)).add_subclass(layer))
    }

    fn forward(slf: &Bound<'_, Self>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        py_embedding(input, slf.getattr("weight")?.extract()?)
    }

    fn extra_repr(&self) -> String {
        format!("{}, {}", self.num_embeddings, self.embedding_dim)
    }
}

#[pyclass(name = "LayerNorm", module = "rustorch.nn", extends = Module)]
pub(super) struct PyLayerNorm {
    #[pyo3(get)]
    normalized_shape: Py<PyTuple>,
    #[pyo3(get)]
    eps: f64,
    #[pyo3(get)]
    elementwise_affine: bool,
}

#[pymethods]
impl PyLayerNorm {
    /// `normalized_shape` is an int or a sequence of ints.
    #[new]
    #[pyo3(signature = (normalized_shape, eps = 1e-5, elementwise_affine = true, bias = true, *, dtype = "float32"))]
    fn new(
        normalized_shape: &Bound<'_, PyAny>,
        eps: f64,
        elementwise_affine: bool,
        bias: bool,
        dtype: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let py = normalized_shape.py();
        let shape = new_size(&PyTuple::new(py, [normalized_shape])?)?;
        let layer = LayerNorm::new(
            shape,
            eps,
            elementwise_affine,
            elementwise_affine && bias,
            dtype.parse()?,
        )?;
        let members = PyDict::new(py);
        for (name, tensor) in [("weight", layer.weight), ("bias", layer.bias)] {
            let tensor = tensor.map(|tensor| Bound::new(py, (Parameter, tensor)));
            members.set_item(name, tensor.transpose()?)?;
        }
        let layer = Self {
            normalized_shape: PyTuple::new(py, layer.normalized_shape)?.unbind(),
            eps,
            elementwise_affine,
        };
        Ok(PyClassInitializer::from(Module::with_members(members)).add_subclass(layer))
    }

    fn forward(slf: &Bound<'_, Self>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        let (weight, bias) = (slf.getattr("weight")?, slf.getattr("bias")?);
        let layer = slf.borrow();
        py_layer_norm(
            input,
            layer.normalized_shape.extract(slf.py())?,
            weight.extract()?,
            bias.extract()?,
            layer.eps,
        )
    }

    fn extra_repr(&self, py: Python<'_>) -> PyResult<String> {
        let shape = self.normalized_shape.bind(py).repr()?;
        let eps = PyFloat::new(py, self.eps).repr()?;
        let affine = if self.elementwise_affine {
            "True"
        } else {
            "False"
        };
        Ok(format!("{shape}, eps={eps}, elementwise_affine={affine}"))
    }
}

/// Runs its layers one after another.
#[pyclass(module = "rustorch.nn", extends = Module, subclass)]
pub(super) struct Sequential;

impl Sequential {
    /// `layers` are modules, or one `OrderedDict` with their names.
    fn add_all(slf: &Bound<'_, Module>, layers: &Bound<'_, PyTuple>) -> PyResult<()> {
        if layers.len() == 1 {
            let first = layers.get_item(0)?;
            if first.is_instance(&ordered_dict(slf.py())?)? {
                for item in first.call_method0("items")?.try_iter()? {
                    let (name, module): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                    let name: String = name.extract().map_err(|_| {
                        PyTypeError::new_err(format!(
                            "module name should be a string. Got {}",
                            type_name(&name)
                        ))
                    })?;
                    Module::add_layer(slf, &name, &module)?;
                }
                return Ok(());
            }
        }
        for (index, module) in layers.iter().enumerate() {
            Module::add_layer(slf, &index.to_string(), &module)?;
        }
        Ok(())
    }
}

fn ordered_dict(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("collections")?.getattr("OrderedDict")
}

#[pymethods]
impl Sequential {
    /// `__init__` adds the layers, so that a subclass may take other arguments.
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyClassInitializer<Self> {
        PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(Self)
    }

    #[pyo3(signature = (*layers))]
    fn __init__(slf: &Bound<'_, Self>, layers: &Bound<'_, PyTuple>) -> PyResult<()> {
        Self::add_all(slf.as_super(), layers)
    }

    fn forward<'py>(
        slf: &Bound<'py, Self>,
        input: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Module::layers(slf.as_super())?
            .into_iter()
            .try_fold(input, |value, (_, layer)| layer.call1((value,)))
    }

    /// Adds a layer at the end and returns the model itself.
    fn append<'py>(
        slf: &Bound<'py, Self>,
        module: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        let name = Self::__len__(slf)?.to_string();
        Module::add_layer(slf.as_super(), &name, module)?;
        Ok(slf.clone())
    }

    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Ok(Module::layers(slf.as_super())?.len())
    }

    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let layers = Module::layers(slf.as_super())?;
        PyList::new(slf.py(), layers.into_iter().map(|(_, layer)| layer))?.try_iter()
    }

    /// One layer, or for a slice a model of the same type that shares its layers.
    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if index.is_instance_of::<PySlice>() {
            let layers = Module::layers(slf.as_super())?.into_iter();
            let chosen = PyList::new(slf.py(), layers.collect::<Vec<_>>())?
                .as_any()
                .get_item(index)?;
            let named = ordered_dict(slf.py())?.call1((chosen,))?;
            return slf.get_type().call1((named,));
        }
        Ok(Module::layer(slf.as_super(), index.extract()?)?.1)
    }

    fn __setitem__(slf: &Bound<'_, Self>, index: isize, module: &Bound<'_, PyAny>) -> PyResult<()> {
        let (name, _) = Module::layer(slf.as_super(), index)?;
        slf.setattr(name.as_str(), module)
    }
}

/// A list of modules whose parameters belong to the model that holds it. It cannot be called.
#[pyclass(module = "rustorch.nn", extends = Module, subclass)]
pub(super) struct ModuleList;

#[pymethods]
impl ModuleList {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyClassInitializer<Self> {
        PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(Self)
    }

    #[pyo3(signature = (modules = None))]
    fn __init__(slf: &Bound<'_, Self>, modules: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if let Some(modules) = modules {
            Self::extend(slf, modules)?;
        }
        Ok(())
    }

    /// Adds a module at the end and returns the list itself.
    fn append<'py>(
        slf: &Bound<'py, Self>,
        module: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        let name = Self::__len__(slf)?.to_string();
        Module::add_layer(slf.as_super(), &name, module)?;
        Ok(slf.clone())
    }

    /// Adds the modules of any iterable at the end and returns the list itself.
    fn extend<'py>(
        slf: &Bound<'py, Self>,
        modules: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        // Collected first, because `modules` may be this list.
        let modules: Vec<_> = modules.try_iter()?.collect::<PyResult<_>>()?;
        for module in &modules {
            Self::append(slf, module)?;
        }
        Ok(slf.clone())
    }

    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Ok(Module::layers(slf.as_super())?.len())
    }

    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let modules = Module::layers(slf.as_super())?;
        PyList::new(slf.py(), modules.into_iter().map(|(_, module)| module))?.try_iter()
    }

    /// One module, or for a slice a new list of the same type that shares its modules.
    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if index.is_instance_of::<PySlice>() {
            let modules = Module::layers(slf.as_super())?;
            let modules = PyList::new(slf.py(), modules.into_iter().map(|(_, module)| module))?;
            return slf.get_type().call1((modules.as_any().get_item(index)?,));
        }
        Ok(Module::layer(slf.as_super(), index.extract()?)?.1)
    }

    fn __setitem__(slf: &Bound<'_, Self>, index: isize, module: &Bound<'_, PyAny>) -> PyResult<()> {
        let (name, _) = Module::layer(slf.as_super(), index)?;
        slf.setattr(name.as_str(), module)
    }
}

fn reject_inplace(inplace: bool) -> PyResult<()> {
    if inplace {
        return Err(PyNotImplementedError::new_err(
            "dropout with inplace=True is not supported",
        ));
    }
    Ok(())
}

/// While training, replaces random elements by 0 and scales up the others.
#[pyclass(module = "rustorch.nn", extends = Module)]
pub(super) struct Dropout {
    #[pyo3(get)]
    p: f64,
}

#[pymethods]
impl Dropout {
    #[new]
    #[pyo3(signature = (p = 0.5, inplace = false))]
    fn new(py: Python<'_>, p: f64, inplace: bool) -> PyResult<PyClassInitializer<Self>> {
        reject_inplace(inplace)?;
        crate::random::check_probability(p)?;
        Ok(
            PyClassInitializer::from(Module::with_members(PyDict::new(py)))
                .add_subclass(Self { p }),
        )
    }

    #[getter]
    fn inplace(&self) -> bool {
        false
    }

    fn forward(slf: &Bound<'_, Self>, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        let training = slf.as_super().borrow().training;
        Ok(input.dropout(slf.borrow().p, training)?)
    }

    fn extra_repr(&self, py: Python<'_>) -> PyResult<String> {
        let p = PyFloat::new(py, self.p).repr()?;
        Ok(format!("p={p}, inplace=False"))
    }
}

#[pyfunction]
#[pyo3(name = "dropout", signature = (input, p = 0.5, training = true, inplace = false))]
pub(super) fn py_dropout(
    input: PyRef<'_, Tensor>,
    p: f64,
    training: bool,
    inplace: bool,
) -> PyResult<Tensor> {
    reject_inplace(inplace)?;
    Ok(input.dropout(p, training)?)
}

/// A layer without settings that calls the tensor method of the same name.
macro_rules! activation {
    ($name:ident, $method:ident) => {
        #[pyclass(module = "rustorch.nn", extends = Module)]
        pub(super) struct $name;

        #[pymethods]
        impl $name {
            #[new]
            fn new(py: Python<'_>) -> PyClassInitializer<Self> {
                PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(Self)
            }

            fn forward(&self, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
                Ok(input.$method()?)
            }
        }
    };
}

activation!(Sigmoid, sigmoid);
activation!(Tanh, tanh);

/// The same for a method that works along one dimension.
macro_rules! activation_along {
    ($name:ident, $method:ident) => {
        #[pyclass(module = "rustorch.nn", extends = Module)]
        pub(super) struct $name {
            #[pyo3(get, set)]
            dim: isize,
        }

        #[pymethods]
        impl $name {
            #[new]
            fn new(py: Python<'_>, dim: isize) -> PyClassInitializer<Self> {
                PyClassInitializer::from(Module::with_members(PyDict::new(py)))
                    .add_subclass(Self { dim })
            }

            fn forward(&self, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
                Ok(input.$method(self.dim)?)
            }

            fn extra_repr(&self) -> String {
                format!("dim={}", self.dim)
            }
        }
    };
}

activation_along!(Softmax, softmax);
activation_along!(LogSoftmax, log_softmax);

#[pyclass(module = "rustorch.nn", extends = Module)]
pub(super) struct ReLU;

#[pymethods]
impl ReLU {
    #[new]
    #[pyo3(signature = (inplace = false))]
    fn new(py: Python<'_>, inplace: bool) -> PyResult<PyClassInitializer<Self>> {
        if inplace {
            return Err(PyNotImplementedError::new_err(
                "ReLU(inplace=True) is not supported; use ReLU()",
            ));
        }
        Ok(PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(Self))
    }

    #[getter]
    fn inplace(&self) -> bool {
        false
    }

    fn forward(&self, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        Ok(input.relu()?)
    }
}

/// Whether `approximate` asks for the `tanh` formula of `gelu`.
fn uses_tanh(approximate: &str) -> PyResult<bool> {
    match approximate {
        "none" => Ok(false),
        "tanh" => Ok(true),
        _ => Err(PyValueError::new_err(
            "approximate argument must be either none or tanh.",
        )),
    }
}

#[pyclass(name = "GELU", module = "rustorch.nn", extends = Module)]
pub(super) struct Gelu {
    tanh: bool,
}

#[pymethods]
impl Gelu {
    #[new]
    #[pyo3(signature = (approximate = "none"))]
    fn new(py: Python<'_>, approximate: &str) -> PyResult<PyClassInitializer<Self>> {
        let layer = Self {
            tanh: uses_tanh(approximate)?,
        };
        Ok(PyClassInitializer::from(Module::with_members(PyDict::new(py))).add_subclass(layer))
    }

    #[getter]
    fn approximate(&self) -> &'static str {
        if self.tanh { "tanh" } else { "none" }
    }

    fn forward(&self, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        Ok(input.gelu(self.tanh)?)
    }

    fn extra_repr(&self) -> String {
        format!("approximate='{}'", self.approximate())
    }
}

#[pyfunction]
#[pyo3(name = "gelu", signature = (input, *, approximate = "none"))]
pub(super) fn py_gelu(input: PyRef<'_, Tensor>, approximate: &str) -> PyResult<Tensor> {
    Ok(input.gelu(uses_tanh(approximate)?)?)
}

#[pyfunction]
#[pyo3(name = "layer_norm", signature = (input, normalized_shape, weight = None, bias = None, eps = 1e-5))]
pub(super) fn py_layer_norm(
    input: PyRef<'_, Tensor>,
    normalized_shape: Vec<usize>,
    weight: Option<PyRef<'_, Tensor>>,
    bias: Option<PyRef<'_, Tensor>>,
    eps: f64,
) -> PyResult<Tensor> {
    Ok(crate::layer_norm(
        &input,
        &normalized_shape,
        weight.as_deref(),
        bias.as_deref(),
        eps,
    )?)
}

#[pyfunction]
#[pyo3(name = "embedding")]
pub(super) fn py_embedding(
    input: PyRef<'_, Tensor>,
    weight: PyRef<'_, Tensor>,
) -> PyResult<Tensor> {
    Ok(crate::embedding(&input, &weight)?)
}

#[pyfunction]
#[pyo3(name = "conv2d", signature = (input, weight, bias = None, stride = None, padding = None))]
pub(super) fn py_conv2d(
    input: PyRef<'_, Tensor>,
    weight: PyRef<'_, Tensor>,
    bias: Option<PyRef<'_, Tensor>>,
    stride: Option<&Bound<'_, PyAny>>,
    padding: Option<&Bound<'_, PyAny>>,
) -> PyResult<Tensor> {
    Ok(crate::conv2d(
        &input,
        &weight,
        bias.as_deref(),
        size_pair("stride", stride, 1)?,
        size_pair("padding", padding, 0)?,
    )?)
}

#[pyfunction]
#[pyo3(name = "linear", signature = (input, weight, bias = None))]
pub(super) fn py_linear(
    input: PyRef<'_, Tensor>,
    weight: PyRef<'_, Tensor>,
    bias: Option<PyRef<'_, Tensor>>,
) -> PyResult<Tensor> {
    Ok(crate::linear(&input, &weight, bias.as_deref())?)
}
