//! `rustorch.nn`: `Parameter`, `Module`, `Sequential` and the layers.

use super::type_name;
use crate::{Linear, Tensor};
use pyo3::exceptions::{
    PyAttributeError, PyIndexError, PyKeyError, PyNotImplementedError, PyRecursionError,
    PyTypeError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList, PySlice, PyString, PyTuple, PyType};
use pyo3::{ffi, PyTraverseError, PyVisit};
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
    fn new(data: PyRef<'_, Tensor>, requires_grad: bool) -> PyResult<(Self, Tensor)> {
        let mut tensor = data.detach();
        tensor.set_requires_grad(requires_grad)?;
        Ok((Self, tensor))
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
    /// The attributes that are a `Parameter` or a `Module`, or None in place of one.
    members: Py<PyDict>,
    /// Other attributes of a bare `Module` or `Linear`, which have no `__dict__`. PyO3's own
    /// `dict` option hides them from the garbage collector, so cycles would leak.
    others: Py<PyDict>,
}

impl Module {
    fn with_members(members: Bound<'_, PyDict>) -> Self {
        Self {
            training: true,
            others: PyDict::new_bound(members.py()).unbind(),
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
            if let Ok(child) = value.downcast_into::<Self>() {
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
                if let Ok(parameter) = value.downcast::<Parameter>() {
                    if seen.insert(parameter.as_ptr()) {
                        let name = join(&prefix, &key.extract::<String>()?);
                        found.push((name, parameter.clone()));
                    }
                }
            }
        }
        Ok(found)
    }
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
        Self::with_members(PyDict::new_bound(py))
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
            if value.is_none() {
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
        let items = Self::all_parameters(slf)?
            .into_iter()
            .map(|item| -> PyObject { item.into_py(slf.py()) });
        PyList::new_bound(slf.py(), items.collect::<Vec<_>>())
            .as_any()
            .iter()
    }

    fn parameters<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let items = Self::all_parameters(slf)?.into_iter().map(|(_, p)| p);
        PyList::new_bound(slf.py(), items.collect::<Vec<_>>())
            .as_any()
            .iter()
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
        let children = match slf.downcast::<Sequential>() {
            Ok(model) => Sequential::layers(model)?,
            Err(_) => Self::children(slf)?
                .into_iter()
                .map(|(name, child)| (name, child.into_any()))
                .collect(),
        };
        for (name, child) in &children {
            let text = child.repr()?.to_string().replace('\n', "\n  ");
            lines.push(format!("({name}): {text}"));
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
    ) -> PyResult<(Self, Module)> {
        let layer = Linear::new(in_features, out_features, bias, dtype.parse()?)?;
        let members = PyDict::new_bound(py);
        members.set_item("weight", Bound::new(py, (Parameter, layer.weight))?)?;
        let bias = layer.bias.map(|bias| Bound::new(py, (Parameter, bias)));
        members.set_item("bias", bias.transpose()?)?;
        let layer = Self {
            in_features,
            out_features,
        };
        Ok((layer, Module::with_members(members)))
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

/// Runs its layers one after another.
#[pyclass(module = "rustorch.nn", extends = Module, subclass)]
pub(super) struct Sequential;

impl Sequential {
    /// The layers and their names. A layer replaced by None keeps its place, and calling the
    /// model then raises an error.
    fn layers<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
        Module::members(slf.downcast()?)
            .into_iter()
            .filter(|(_, value)| !value.is_instance_of::<Parameter>())
            .map(|(name, value)| Ok((name.extract()?, value)))
            .collect()
    }

    /// Adds a layer to `members`. `owner` is the model, or its type while it is being created.
    fn add(
        owner: &Bound<'_, PyAny>,
        members: &Bound<'_, PyDict>,
        name: &str,
        module: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if !module.is_none() && !module.is_instance_of::<Module>() {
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
        if !members.contains(name)? && owner.hasattr(name)? {
            return Err(PyKeyError::new_err(format!(
                "attribute '{name}' already exists"
            )));
        }
        members.set_item(name, module)
    }

    /// `layers` are modules, or one `OrderedDict` with their names.
    fn add_all(
        owner: &Bound<'_, PyAny>,
        members: &Bound<'_, PyDict>,
        layers: &Bound<'_, PyTuple>,
    ) -> PyResult<()> {
        if layers.len() == 1 {
            let first = layers.get_item(0)?;
            if first.is_instance(&ordered_dict(owner.py())?)? {
                for item in first.call_method0("items")?.iter()? {
                    let (name, module): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                    let name: String = name.extract().map_err(|_| {
                        PyTypeError::new_err(format!(
                            "module name should be a string. Got {}",
                            type_name(&name)
                        ))
                    })?;
                    Self::add(owner, members, &name, &module)?;
                }
                return Ok(());
            }
        }
        for (index, module) in layers.iter().enumerate() {
            Self::add(owner, members, &index.to_string(), &module)?;
        }
        Ok(())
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
}

fn ordered_dict(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import_bound("collections")?.getattr("OrderedDict")
}

#[pymethods]
impl Sequential {
    /// `Sequential(...)` itself gets its layers here, because PyO3 does not fill the type's
    /// `__init__` slot. A subclass gets them from the `__init__` below.
    #[new]
    #[classmethod]
    #[pyo3(signature = (*args, **kwargs))]
    fn new(
        cls: &Bound<'_, PyType>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(Self, Module)> {
        let members = PyDict::new_bound(cls.py());
        if cls.is(&cls.py().get_type_bound::<Self>()) {
            if kwargs.is_some_and(|kwargs| !kwargs.is_empty()) {
                return Err(PyTypeError::new_err(
                    "Sequential() takes no keyword arguments",
                ));
            }
            Self::add_all(cls, &members, args)?;
        }
        Ok((Self, Module::with_members(members)))
    }

    #[pyo3(signature = (*layers))]
    fn __init__(slf: &Bound<'_, Self>, layers: &Bound<'_, PyTuple>) -> PyResult<()> {
        Self::add_all(slf, &Module::members(slf.downcast()?), layers)
    }

    fn forward<'py>(
        slf: &Bound<'py, Self>,
        input: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::layers(slf)?
            .into_iter()
            .try_fold(input, |value, (_, layer)| layer.call1((value,)))
    }

    /// Adds a layer at the end and returns the model itself.
    fn append<'py>(
        slf: &Bound<'py, Self>,
        module: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        let name = Self::__len__(slf)?.to_string();
        Self::add(slf, &Module::members(slf.downcast()?), &name, module)?;
        Ok(slf.clone())
    }

    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Ok(Self::layers(slf)?.len())
    }

    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let layers = Self::layers(slf)?;
        PyList::new_bound(slf.py(), layers.into_iter().map(|(_, layer)| layer))
            .as_any()
            .iter()
    }

    /// One layer, or for a slice a model of the same type that shares its layers.
    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if index.is_instance_of::<PySlice>() {
            let layers = Self::layers(slf)?
                .into_iter()
                .map(|item| -> PyObject { item.into_py(slf.py()) });
            let chosen = PyList::new_bound(slf.py(), layers.collect::<Vec<_>>())
                .as_any()
                .get_item(index)?;
            let named = ordered_dict(slf.py())?.call1((chosen,))?;
            return slf.get_type().call1((named,));
        }
        Ok(Self::layer(slf, index.extract()?)?.1)
    }

    fn __setitem__(slf: &Bound<'_, Self>, index: isize, module: &Bound<'_, PyAny>) -> PyResult<()> {
        let (name, _) = Self::layer(slf, index)?;
        slf.setattr(name.as_str(), module)
    }
}

/// A layer without settings that calls the tensor method of the same name.
macro_rules! activation {
    ($name:ident, $method:ident) => {
        #[pyclass(module = "rustorch.nn", extends = Module)]
        pub(super) struct $name;

        #[pymethods]
        impl $name {
            #[new]
            fn new(py: Python<'_>) -> (Self, Module) {
                (Self, Module::with_members(PyDict::new_bound(py)))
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
            fn new(py: Python<'_>, dim: isize) -> (Self, Module) {
                (Self { dim }, Module::with_members(PyDict::new_bound(py)))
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
    fn new(py: Python<'_>, inplace: bool) -> PyResult<(Self, Module)> {
        if inplace {
            return Err(PyNotImplementedError::new_err(
                "ReLU(inplace=True) is not supported; use ReLU()",
            ));
        }
        Ok((Self, Module::with_members(PyDict::new_bound(py))))
    }

    #[getter]
    fn inplace(&self) -> bool {
        false
    }

    fn forward(&self, input: PyRef<'_, Tensor>) -> PyResult<Tensor> {
        Ok(input.relu()?)
    }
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
