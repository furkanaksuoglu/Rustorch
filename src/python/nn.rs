//! `rustorch.nn`: `Parameter`, `Module`, `Sequential`, `ModuleList` and the layers.

use super::{added_attributes, int_args, type_name};
use crate::{ConvOptions, Padding, RunningStatistics, Tensor};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{
    PyAttributeError, PyIndexError, PyKeyError, PyNotImplementedError, PyRecursionError,
    PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList, PyMapping, PySlice, PyString, PyTuple};
use pyo3::{PyTraverseError, PyVisit, ffi};
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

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
#[pyclass(module = "rustorch.nn", extends = Tensor, subclass)]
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

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let tensor = slf.borrow();
        let state = (
            tensor.as_super().detach(),
            tensor.as_super().requires_grad(),
        );
        // As in PyTorch, also for subclasses, whose arguments are not known.
        let create = slf.py().get_type::<Self>();
        (create, state, added_attributes(slf.as_any())?).into_bound_py_any(slf.py())
    }

    fn __repr__(slf: PyRef<'_, Self>) -> String {
        format!("Parameter containing:\n{}", slf.as_super().__repr__())
    }
}

/// A `Parameter` that keeps the gradient of `tensor`.
pub(super) fn parameter(py: Python<'_>, tensor: Tensor) -> PyResult<Bound<'_, Parameter>> {
    Bound::new(py, (Parameter, tensor))
}

/// Whether there was ever a hook for all modules. Without one, they cost nothing.
static HOOKS_FOR_ALL: AtomicBool = AtomicBool::new(false);

#[pyfunction]
pub(super) fn _use_hooks_for_all() {
    HOOKS_FOR_ALL.store(true, Ordering::Relaxed);
}

/// The base of all layers and models. Python subclasses define `forward`.
#[pyclass(module = "rustorch.nn", subclass)]
pub(super) struct Module {
    #[pyo3(get, set)]
    training: bool,
    /// The attributes that are a `Parameter`, a `Module` or a buffer (any other tensor that
    /// belongs to the state of the model), or None in place of one.
    members: Py<PyDict>,
    /// The names of the members that are buffers.
    buffers: HashSet<String>,
    /// The buffers that `state_dict` leaves out.
    unsaved: HashSet<String>,
    /// Functions that `register_forward_hook` and others added, or None.
    #[pyo3(get, set)]
    _hooks: Option<Py<PyAny>>,
    /// Other attributes of a bare `Module` or `Linear`, which have no `__dict__`. PyO3's own
    /// `dict` option hides them from the garbage collector, so cycles would leak.
    others: Py<PyDict>,
}

impl Module {
    /// The member of this name is no buffer any more.
    fn forget_buffer(&mut self, name: &str) {
        self.buffers.remove(name);
        self.unsaved.remove(name);
    }

    fn with_members(members: Bound<'_, PyDict>) -> Self {
        Self {
            training: true,
            buffers: HashSet::new(),
            unsaved: HashSet::new(),
            _hooks: None,
            others: PyDict::new(members.py()).unbind(),
            members: members.unbind(),
        }
    }

    /// Sets a member, after the hooks that watch all modules get their `kind` of members.
    fn set_member<'py>(
        slf: &Bound<'py, Self>,
        kind: &str,
        name: impl IntoPyObjectExt<'py>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let (py, members) = (slf.py(), Self::members(slf));
        let name = name.into_bound_py_any(py)?;
        if !HOOKS_FOR_ALL.load(Ordering::Relaxed) {
            return members.set_item(name, value);
        }
        let hooks = py.import("rustorch._layers")?;
        let value = hooks.call_method1("registered", (kind, slf, &name, value))?;
        members.set_item(name, value)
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

    /// The parameters or the buffers of this module, without those of its children.
    fn tensors<'py>(
        slf: &Bound<'py, Self>,
        buffers: bool,
    ) -> PyResult<Vec<(String, Bound<'py, Tensor>)>> {
        let mut found = Vec::new();
        for (key, value) in Self::members(slf) {
            let name = key.extract::<String>()?;
            if let Ok(tensor) = value.cast_into::<Tensor>()
                && slf.borrow().buffers.contains(&name) == buffers
            {
                found.push((name, tensor));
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
            for (name, tensor) in Self::tensors(&module, false)? {
                if let Ok(parameter) = tensor.cast_into::<Parameter>()
                    && seen.insert(parameter.as_ptr())
                {
                    found.push((join(&prefix, &name), parameter));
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
            .map(|(name, value)| Ok((name.extract::<String>()?, value)))
            .filter(|layer| !matches!(layer, Ok((name, _)) if slf.borrow().buffers.contains(name)))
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
        Self::set_member(slf, "module", name, module)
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
            for (name, tensor) in Self::tensors(slf, buffers)? {
                if !buffers || !slf.borrow().unsaved.contains(&name) {
                    found.push((join(prefix, &name), tensor));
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
            for (name, buffer) in Self::tensors(&module, true)? {
                if seen.insert(buffer.as_ptr()) {
                    found.push((join(&prefix, &name), buffer));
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
    let class = py
        .import("rustorch._layers")?
        .getattr("_IncompatibleKeys")?;
    class.call1((missing, unexpected))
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

    fn __setattr__<'py>(
        slf: &Bound<'py, Self>,
        name: &Bound<'py, PyString>,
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
            slf.borrow_mut().forget_buffer(&name.to_cow()?);
            let is_new = value.is_instance_of::<Parameter>() && !members.contains(name)?;
            if is_new && slf.hasattr(name)? {
                return Err(PyKeyError::new_err(format!(
                    "attribute '{name}' already exists"
                )));
            }
            let kind = match value.is_instance_of::<Parameter>() {
                true => "parameter",
                false => "module",
            };
            return Self::set_member(slf, kind, name, value);
        }
        if let Some(member) = members.get_item(name)? {
            let is_buffer = slf.borrow().buffers.contains(&*name.to_cow()?);
            if is_buffer && (value.is_none() || value.is_instance_of::<Tensor>()) {
                return Self::set_member(slf, "buffer", name, value);
            }
            if value.is_none() {
                return match member.is_instance_of::<Self>() {
                    true => Self::set_member(slf, "module", name, value),
                    false => members.set_item(name, value),
                };
            }
            // Otherwise the parameter would silently stop being trained.
            return Err(PyTypeError::new_err(format!(
                "cannot assign '{}' as '{name}' (Parameter, Module or None expected)",
                type_name(value)
            )));
        }
        let marked = match value.is_instance_of::<Tensor>() {
            true => value.getattr_opt("_is_buffer")?,
            false => None,
        };
        if marked.is_some_and(|marked| marked.is_truthy().unwrap_or(false)) {
            let persistent = value.getattr("persistent")?.extract()?;
            let buffer = Some(value.cast::<Tensor>()?);
            return Self::register_buffer(slf, &name.to_cow()?, buffer, persistent);
        }
        set_plain_attribute(slf, name, Some(value))
    }

    /// The parameters, buffers and modules by name. Changes count, and are not checked.
    #[getter]
    fn _members(&self, py: Python<'_>) -> Py<PyDict> {
        self.members.clone_ref(py)
    }

    #[getter]
    fn _buffer_names(&self) -> HashSet<String> {
        self.buffers.clone()
    }

    #[getter]
    fn _non_persistent_buffers_set(&self) -> HashSet<String> {
        self.unsaved.clone()
    }

    fn __delattr__(slf: &Bound<'_, Self>, name: &Bound<'_, PyString>) -> PyResult<()> {
        let members = Self::members(slf);
        if members.contains(name)? {
            slf.borrow_mut().forget_buffer(&name.to_cow()?);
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
        if HOOKS_FOR_ALL.load(Ordering::Relaxed) || slf.borrow()._hooks.is_some() {
            let call = slf.py().import("rustorch._layers")?;
            return call.call_method1("call_with_hooks", (slf, args, kwargs));
        }
        slf.getattr("forward")?.call(args, kwargs)
    }

    /// An iterator over (name, parameter), with every parameter once.
    fn named_parameters<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let items = Self::all_parameters(slf)?.into_iter();
        PyList::new(slf.py(), items.collect::<Vec<_>>())?.try_iter()
    }

    /// The direct children with their names, each one once.
    fn named_children<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let mut children = Self::children(slf)?;
        let mut seen = HashSet::new();
        children.retain(|(_, child)| seen.insert(child.as_ptr()));
        PyList::new(slf.py(), children)?.try_iter()
    }

    /// This module and everything inside it, each one once, with names like "layers.first".
    fn named_modules<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(slf.py(), Self::tree(slf)?)?.try_iter()
    }

    fn add_module(slf: &Bound<'_, Self>, name: &str, module: &Bound<'_, PyAny>) -> PyResult<()> {
        Self::add_layer(slf, name, module)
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
        if name.is_empty() || name.contains('.') {
            return Err(PyKeyError::new_err(format!(
                "buffer name can't be empty or contain \".\", got: \"{name}\""
            )));
        }
        if !slf.borrow().buffers.contains(name) && slf.hasattr(name)? {
            return Err(PyKeyError::new_err(format!(
                "attribute '{name}' already exists"
            )));
        }
        let mut module = slf.borrow_mut();
        module.buffers.insert(name.into());
        if persistent {
            module.unsaved.remove(name);
        } else {
            module.unsaved.insert(name.into());
        }
        drop(module);
        let tensor = tensor.map_or_else(
            || slf.py().None().into_bound(slf.py()),
            |x| x.clone().into_any(),
        );
        Self::set_member(slf, "buffer", name, &tensor)
    }

    fn register_parameter(
        slf: &Bound<'_, Self>,
        name: &str,
        param: Option<&Bound<'_, Parameter>>,
    ) -> PyResult<()> {
        if name.is_empty() || name.contains('.') {
            return Err(PyKeyError::new_err(format!(
                "parameter name can't be empty or contain \".\", got: \"{name}\""
            )));
        }
        if let Some(param) = param {
            return slf.setattr(name, param);
        }
        let members = Self::members(slf);
        if !members.contains(name)? && slf.hasattr(name)? {
            return Err(PyKeyError::new_err(format!(
                "attribute '{name}' already exists"
            )));
        }
        slf.borrow_mut().forget_buffer(name);
        members.set_item(name, slf.py().None())
    }

    /// Everything that a copy needs: `copy.deepcopy` and `pickle` call this.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let plain = slf.getattr("__dict__").ok();
        let module = slf.borrow();
        let state = (
            module.training,
            module.members.bind(py).copy()?,
            module.buffers.clone(),
            module.others.bind(py).copy()?,
            plain,
            module.unsaved.clone(),
            module._hooks.as_ref().map(|hooks| hooks.clone_ref(py)),
        );
        let blank = py.import("copyreg")?.getattr("__newobj__")?;
        (blank, (slf.get_type(),), state).into_bound_py_any(py)
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &Bound<'_, PyTuple>) -> PyResult<()> {
        type Dict<'py> = Bound<'py, PyDict>;
        let (training, buffers): (bool, HashSet<String>) =
            (state.get_item(0)?.extract()?, state.get_item(2)?.extract()?);
        let (members, others): (Dict<'_>, Dict<'_>) =
            (state.get_item(1)?.extract()?, state.get_item(3)?.extract()?);
        let plain: Option<Dict<'_>> = state.get_item(4)?.extract()?;
        let mut module = slf.borrow_mut();
        module.training = training;
        module.buffers = buffers;
        module.unsaved = state.get_item(5)?.extract()?;
        module._hooks = state.get_item(6)?.extract()?;
        module.members = members.copy()?.unbind();
        module.others = others.copy()?.unbind();
        drop(module);
        if let Some(plain) = plain {
            slf.getattr("__dict__")?
                .cast_into::<PyDict>()?
                .update(plain.as_mapping())?;
        }
        Ok(())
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
                // PyTorch also accepts old and plain files, which do not have this counter.
                if name.rsplit('.').next() != Some("num_batches_tracked") {
                    missing.push(name.clone());
                }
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
                if parameter.borrow().is_sparse() || value.borrow().is_sparse() {
                    parameter.call_method1("copy_", (value,))?;
                    continue;
                }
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
        visit.call(&self._hooks)?;
        visit.call(&self.others)
    }
}

/// The `padding` of a convolution: numbers, "same" or "valid".
fn conv_padding(padding: Option<&Bound<'_, PyAny>>) -> PyResult<Padding> {
    match padding.map(|padding| padding.extract::<String>()) {
        Some(Ok(name)) => match &*name {
            "same" => Ok(Padding::Same),
            "valid" => Ok(Padding::Zeros([0; 2])),
            _ => Err(PyValueError::new_err(format!(
                "Invalid padding string '{name}', should be one of 'valid', 'same'"
            ))),
        },
        _ => Ok(Padding::Zeros(size_pair("padding", padding, 0)?)),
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

/// One int for both directions, or two for the height and the width.
#[pyfunction]
pub(super) fn _size_pair(name: &str, value: &Bound<'_, PyAny>) -> PyResult<(usize, usize)> {
    Ok(size_pair(name, Some(value), 0)?.into())
}

/// The starting weights and bias of `Linear` and `Conv2d`.
#[pyfunction]
pub(super) fn _random_parameters(
    shape: Vec<usize>,
    bias: bool,
    dtype: &str,
) -> PyResult<(Tensor, Option<Tensor>)> {
    Ok(crate::nn::random_parameters(shape, bias, dtype.parse()?)?)
}

#[pyfunction]
#[pyo3(name = "batch_norm", signature = (input, running_mean, running_var, weight = None, bias = None, training = false, momentum = 0.1, eps = 1e-5))]
#[allow(clippy::too_many_arguments)] // PyTorch's arguments.
pub(super) fn py_batch_norm(
    input: PyRef<'_, Tensor>,
    running_mean: Option<PyRef<'_, Tensor>>,
    running_var: Option<PyRef<'_, Tensor>>,
    weight: Option<PyRef<'_, Tensor>>,
    bias: Option<PyRef<'_, Tensor>>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> PyResult<Tensor> {
    let running = match (&running_mean, &running_var) {
        (Some(mean), Some(var)) => Some(RunningStatistics { mean, var }),
        (None, None) if training => None,
        _ => {
            return Err(PyRuntimeError::new_err(
                "running_mean and running_var must be defined in evaluation mode",
            ));
        }
    };
    let (weight, bias) = (weight.as_deref(), bias.as_deref());
    Ok(crate::batch_norm(
        &input, running, weight, bias, training, momentum, eps,
    )?)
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

#[pyfunction]
#[pyo3(name = "dropout", signature = (input, p = 0.5, training = true, inplace = false))]
pub(super) fn py_dropout(
    input: PyRef<'_, Tensor>,
    p: f64,
    training: bool,
    #[allow(unused_variables)] inplace: bool,
) -> PyResult<Tensor> {
    Ok(input.dropout(p, training)?)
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
pub(super) fn _group_norm(
    input: PyRef<'_, Tensor>,
    groups: usize,
    weight: Option<PyRef<'_, Tensor>>,
    bias: Option<PyRef<'_, Tensor>>,
    eps: f64,
) -> PyResult<Tensor> {
    let (weight, bias) = (weight.as_deref(), bias.as_deref());
    Ok(crate::group_norm(&input, groups, weight, bias, eps)?)
}

/// One step of a GRU, see `crate::fused::gru_step`.
#[pyfunction]
pub(super) fn _gru_step(
    input: PyRef<'_, Tensor>,
    state: PyRef<'_, Tensor>,
    hidden: PyRef<'_, Tensor>,
) -> PyResult<Option<Tensor>> {
    Ok(crate::fused::gru_step(&input, &state, &hidden)?)
}

#[pyfunction]
pub(super) fn _attention(
    query: PyRef<'_, Tensor>,
    key: PyRef<'_, Tensor>,
    value: PyRef<'_, Tensor>,
    causal: bool,
    scale: Option<f64>,
) -> PyResult<Tensor> {
    Ok(crate::scaled_dot_product_attention(
        &query, &key, &value, causal, scale,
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
#[pyo3(name = "conv2d", signature = (input, weight, bias = None, stride = None, padding = None, dilation = None, groups = 1))]
pub(super) fn py_conv2d(
    input: PyRef<'_, Tensor>,
    weight: PyRef<'_, Tensor>,
    bias: Option<PyRef<'_, Tensor>>,
    stride: Option<&Bound<'_, PyAny>>,
    padding: Option<&Bound<'_, PyAny>>,
    dilation: Option<&Bound<'_, PyAny>>,
    groups: isize,
) -> PyResult<Tensor> {
    let options = ConvOptions {
        stride: size_pair("stride", stride, 1)?,
        padding: conv_padding(padding)?,
        dilation: size_pair("dilation", dilation, 1)?,
        // Negative ones become 0, which is an error.
        groups: usize::try_from(groups).unwrap_or(0),
    };
    Ok(crate::conv2d_with(
        &input,
        &weight,
        bias.as_deref(),
        options,
    )?)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)] // PyTorch's arguments.
pub(super) fn _conv_transpose2d(
    input: PyRef<'_, Tensor>,
    weight: PyRef<'_, Tensor>,
    bias: Option<PyRef<'_, Tensor>>,
    stride: &Bound<'_, PyAny>,
    padding: &Bound<'_, PyAny>,
    output_padding: &Bound<'_, PyAny>,
    groups: isize,
    dilation: &Bound<'_, PyAny>,
) -> PyResult<Tensor> {
    let options = crate::ConvTransposeOptions {
        stride: size_pair("stride", Some(stride), 1)?,
        padding: size_pair("padding", Some(padding), 0)?,
        output_padding: size_pair("output_padding", Some(output_padding), 0)?,
        dilation: size_pair("dilation", Some(dilation), 1)?,
        // Negative ones become 0, which is an error.
        groups: usize::try_from(groups).unwrap_or(0),
    };
    crate::conv_transpose2d(&input, &weight, bias.as_deref(), options)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
pub(super) fn _interpolate2d(
    input: PyRef<'_, Tensor>,
    output: [usize; 2],
    scale: [Option<f64>; 2],
    mode: &str,
    align_corners: bool,
) -> PyResult<Tensor> {
    let mode = match mode {
        "nearest" => crate::Interpolation::Nearest,
        "nearest-exact" => crate::Interpolation::NearestExact,
        _ => crate::Interpolation::Linear { align_corners },
    };
    Ok(crate::interpolate2d(&input, output, scale, mode)?)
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
