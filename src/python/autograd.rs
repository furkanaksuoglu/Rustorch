//! The graph of recorded operations for Python: hooks, functions of the user, and `backward`.

use super::sparse::{node_of, refuse};
use crate::autograd::{self, Edge, Hook, Joint, Kept, Moment, Node, Rule, lock};
use crate::{Tensor, TensorError};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

type Gradients = Vec<Option<Tensor>>;

thread_local! {
    /// The error of a Python function that runs inside of the Rust code, which only passes on its
    /// text.
    static RAISED: RefCell<Option<(String, PyErr)>> = const { RefCell::new(None) };
}

/// The error of a Python function, on its way through the Rust code.
pub(super) fn raised(error: PyErr) -> TensorError {
    let message = error.to_string();
    RAISED.set(Some((message.clone(), error)));
    TensorError(message)
}

pub(crate) fn found_nan(name: &str, index: usize) -> TensorError {
    raised(PyRuntimeError::new_err(format!(
        "Function '{name}' returned nan values in its {index}th output."
    )))
}

/// The error of the Python function that gave this message, if there is one.
pub(super) fn original(message: &str) -> Option<PyErr> {
    RAISED
        .take()
        .filter(|(text, _)| text == message)
        .map(|(_, error)| error)
}

/// The lines of Python that are running.
pub(crate) fn stack() -> Option<String> {
    Python::attach(|py| {
        let lines = py
            .import("traceback")?
            .call_method0("format_stack")?
            .extract::<Vec<String>>()?;
        Ok::<_, PyErr>(lines.concat())
    })
    .ok()
}

/// Tells where the operation was called whose derivative failed.
pub(crate) fn warn(name: &str, trace: Option<&str>) {
    let message = match trace {
        Some(trace) => format!(
            "Error detected in {name}. Traceback of forward call that caused the error:\n{trace}"
        ),
        None => format!(
            "Error detected in {name}. No forward pass information available. Enable detect \
             anomaly during forward pass for more information."
        ),
    };
    Python::attach(|py| {
        let warnings = py.import("warnings");
        // The error itself is more important than a problem with this warning.
        let _ = warnings.and_then(|warnings| warnings.call_method1("warn", (message,)));
    });
}

fn aliases(gradients: &[Option<Tensor>]) -> Gradients {
    let alias = |gradient: &Option<Tensor>| gradient.as_ref().map(Tensor::alias);
    gradients.iter().map(alias).collect()
}

fn extracted(result: &Bound<'_, PyAny>) -> PyResult<Gradients> {
    let gradients = result.extract::<Vec<Option<PyRef<'_, Tensor>>>>()?;
    let alias = |gradient: Option<PyRef<'_, Tensor>>| gradient.map(|gradient| gradient.alias());
    Ok(gradients.into_iter().map(alias).collect())
}

/// An operation in the graph, which PyTorch calls a `Node`.
#[pyclass(name = "Node", module = "rustorch.autograd.graph", weakref, frozen)]
pub(super) struct GradNode(Arc<Node>);

impl GradNode {
    /// The node that computes the gradient, for one of several results of a function.
    fn shown(node: &Arc<Node>) -> (Self, usize) {
        match (&node.rule, node.inputs.first()) {
            (
                Rule::Part(index),
                Some(Edge {
                    node: Some(joint), ..
                }),
            ) => (Self(Arc::clone(joint)), *index),
            _ => (Self(Arc::clone(node)), 0),
        }
    }

    /// The object that Python sees: for a function of the user, what `object` of `_join_results` gives.
    fn object(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let show = lock(self.0.extra())
            .object
            .as_ref()
            .map(|x| x.clone_ref(py));
        match show {
            Some(show) => show.call1(py, (self,)),
            None => Ok(Py::new(py, self)?.into_any()),
        }
    }
}

#[pymethods]
impl GradNode {
    fn name(&self) -> String {
        self.0.name()
    }

    /// Creation order.
    fn _sequence_nr(&self) -> u64 {
        self.0.order
    }

    /// For each input, the node of the operation that gave it, and which of its results it is.
    #[getter]
    fn next_functions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let next = |edge: &Edge| match &edge.node {
            Some(node) => {
                let (node, index) = Self::shown(node);
                Ok((Some(node.object(py)?), index))
            }
            None => Ok((None, 0)),
        };
        let functions = self.0.inputs.iter().map(next);
        PyTuple::new(py, functions.collect::<PyResult<Vec<_>>>()?)
    }

    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let new = pyo3::types::PyDict::new(py).into_any().unbind();
        let mut extra = lock(self.0.extra());
        Ok(extra.metadata.get_or_insert(new).clone_ref(py))
    }

    /// The leaf that collects its gradient here.
    #[getter]
    fn variable(&self) -> PyResult<Option<Tensor>> {
        match self.0.rule {
            Rule::Leaf(_) => Ok(self.0.leaf()),
            _ => Err(pyo3::exceptions::PyAttributeError::new_err(format!(
                "'{}' object has no attribute 'variable'",
                self.0.name()
            ))),
        }
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        let other = other.cast::<Self>();
        other.is_ok_and(|other| Arc::ptr_eq(&self.0, &other.get().0))
    }

    fn __hash__(&self) -> u64 {
        self.0.order
    }

    fn __repr__(&self) -> String {
        format!("<{} object at {:p}>", self.0.name(), Arc::as_ptr(&self.0))
    }

    /// Calls `function` at the given moment, and returns the number to `_remove` it. It gets two
    /// tuples of gradients, and returns None or new gradients in the place of the first ones.
    fn _add(&self, moment: &str, function: Py<PyAny>) -> PyResult<u64> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let moment = match moment {
            "tensor" => Moment::Tensor,
            "before" => Moment::Before,
            "after" => Moment::After,
            "collected" => Moment::Collected,
            _ => return Err(PyValueError::new_err("unknown moment")),
        };
        let hook = move |gradients: &[Option<Tensor>], results: &[Option<Tensor>]| {
            Python::attach(|py| {
                let first = PyTuple::new(py, aliases(gradients))?;
                let result = function.call1(py, (first, PyTuple::new(py, aliases(results))?))?;
                let result = result.bind(py);
                if result.is_none() {
                    return Ok(None);
                }
                let changed = extracted(result)?;
                if changed.len() != gradients.len() {
                    return Err(PyRuntimeError::new_err(format!(
                        "hook has returned an incorrect number of values (got {}, but expected {})",
                        changed.len(),
                        gradients.len()
                    )));
                }
                Ok(Some(changed))
            })
            .map_err(raised)
        };
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let hook: Hook = Arc::new(hook);
        lock(self.0.extra()).hooks.push((id, moment, hook));
        Ok(id)
    }

    /// Finds this node again as long as something else keeps it.
    fn _weak(&self) -> WeakNode {
        WeakNode(Arc::downgrade(&self.0))
    }

    fn _remove(&self, id: u64) {
        let mut extra = lock(self.0.extra());
        let place = extra.hooks.iter().position(|hook| hook.0 == id);
        let removed = place.map(|place| extra.hooks.remove(place));
        // It can run Python code when it goes.
        drop(extra);
        drop(removed);
    }

    /// Keep the gradient of this result as `grad`.
    fn _retain(&self) {
        lock(self.0.extra()).retained.get_or_insert(None);
    }

    fn _retains(&self) -> bool {
        lock(self.0.extra()).retained.is_some()
    }
}

#[pyclass(module = "rustorch", frozen)]
pub(super) struct WeakNode(Weak<Node>);

#[pymethods]
impl WeakNode {
    fn __call__(&self) -> Option<GradNode> {
        self.0.upgrade().map(GradNode)
    }
}

/// The number of the `backward` that is running in this thread, and whether it collects the
/// gradients of all leaves.
#[pyfunction]
pub(super) fn _running() -> Option<(u64, bool)> {
    autograd::running()
}

/// Which of these nodes the running `backward` goes through.
#[pyfunction]
pub(super) fn _will_run(nodes: Vec<PyRef<'_, GradNode>>) -> Vec<bool> {
    let nodes: Vec<&Node> = nodes.iter().map(|node| &*node.0).collect();
    autograd::will_run(&nodes)
}

/// Whether `outputs` were computed from a leaf that requires gradients and is not in `known`.
#[pyfunction]
pub(super) fn _leads_elsewhere(
    outputs: Vec<PyRef<'_, Tensor>>,
    known: Vec<PyRef<'_, Tensor>>,
) -> bool {
    let order = |tensor: &PyRef<'_, Tensor>| node_of(tensor).map(|node| node.order);
    let known: Vec<u64> = known.iter().filter_map(order).collect();
    let roots: Vec<Arc<Node>> = outputs.iter().filter_map(|x| node_of(x)).collect();
    let other = |node: &Node| {
        matches!(node.rule, Rule::Leaf(_)) && node.requires_grad() && !known.contains(&node.order)
    };
    autograd::reached(&roots, other).1
}

/// A tensor of the same shape and with the same graph, but without its memory.
#[pyfunction]
pub(super) fn _edge(tensor: PyRef<'_, Tensor>) -> PyResult<Tensor> {
    let zero = Tensor::zeros_dtype(Vec::new(), tensor.dtype()).map_err(PyErr::from)?;
    let mut edge = zero.view_of(0, tensor.shape.clone(), vec![0; tensor.shape.len()]);
    edge.node = tensor.node.clone();
    Ok(edge)
}

/// Whether `retain_grad` was called for this result.
pub(super) fn retains(tensor: &Tensor) -> bool {
    let retains = |node: &Arc<Node>| lock(node.extra()).retained.is_some();
    node_of(tensor).as_ref().is_some_and(retains)
}

/// Puts `result` in the place of a tensor, which still retains its gradient if it did before.
pub(super) fn take_over(slf: &Bound<'_, Tensor>, result: Tensor) -> PyResult<()> {
    let earlier = slf.borrow().node.clone();
    let retained = earlier.and_then(|node| lock(node.extra()).retained.take());
    if let (Some(retained), Some(node)) = (retained, &result.node) {
        let fits = retained.filter(|gradient| gradient.shape == result.shape);
        lock(node.extra()).retained = Some(fits);
    }
    *slf.try_borrow_mut()? = result;
    Ok(())
}

/// The node that made `tensor`, or for a leaf the one that collects its gradient. For one of
/// several results, `shown` asks for the function that made them all.
#[pyfunction]
pub(super) fn _node(
    py: Python<'_>,
    tensor: PyRef<'_, Tensor>,
    shown: bool,
) -> PyResult<Option<(Py<PyAny>, usize)>> {
    let Some(node) = node_of(&tensor).filter(|_| tensor.requires_grad()) else {
        return Ok(None);
    };
    if shown {
        let (node, index) = GradNode::shown(&node);
        return Ok(Some((node.object(py)?, index)));
    }
    Ok(Some((Py::new(py, GradNode(node))?.into_any(), 0)))
}

/// `backward`, or with `collect` false the gradients of the sum of all `outputs` for `inputs`.
#[pyfunction]
pub(super) fn _run_backward(
    outputs: Vec<Bound<'_, Tensor>>,
    gradients: Vec<Option<Bound<'_, Tensor>>>,
    inputs: Option<Vec<Bound<'_, Tensor>>>,
    retain_graph: bool,
    create_graph: bool,
    collect: bool,
) -> PyResult<Option<Gradients>> {
    // Not borrowed any more when a function of the user runs, which may change them.
    let alias = |tensor: &Bound<'_, Tensor>| tensor.borrow().alias();
    let outputs: Vec<Tensor> = outputs.iter().map(alias).collect();
    let gradients: Gradients = gradients.iter().map(|x| x.as_ref().map(alias)).collect();
    let inputs: Option<Vec<Tensor>> = inputs.map(|inputs| inputs.iter().map(alias).collect());
    let roots: Vec<_> = outputs
        .iter()
        .zip(gradients.iter().map(Option::as_ref))
        .collect();
    let inputs: Option<Vec<&Tensor>> = inputs.as_ref().map(|inputs| inputs.iter().collect());
    let result = match collect {
        true => {
            let inputs = inputs.as_deref();
            Tensor::backward_of(&roots, inputs, retain_graph, create_graph).map(|()| None)
        }
        false => {
            let inputs = inputs.unwrap_or_default();
            Tensor::gradients_of(&roots, &inputs, retain_graph, create_graph).map(Some)
        }
    };
    Ok(result?)
}

/// The values of `outputs` as the results of one function of `inputs`. `backward` gets a tuple with
/// the gradient or None for each of them, and whether it can be asked again. It returns a gradient
/// or None for each input. `object` gets the node and returns what `grad_fn` shows.
#[pyfunction]
pub(super) fn _join_results(
    outputs: Vec<Bound<'_, Tensor>>,
    inputs: Vec<Bound<'_, Tensor>>,
    backward: Py<PyAny>,
    name: String,
    object: Option<Py<PyAny>>,
) -> PyResult<(Vec<Tensor>, Option<GradNode>)> {
    let alias = |tensor: &Bound<'_, Tensor>| tensor.borrow().alias();
    let inputs: Vec<Tensor> = inputs.iter().map(alias).collect();
    refuse(&inputs.iter().collect::<Vec<_>>())?;
    let mut outputs: Vec<Tensor> = outputs.iter().map(|x| x.borrow().detach()).collect();
    if !autograd::tracks(&inputs.iter().collect::<Vec<_>>()) {
        return Ok((outputs, None));
    }
    if outputs.iter().any(Tensor::is_sparse) {
        return Err(PyRuntimeError::new_err(
            "a function with gradients cannot return a sparse tensor",
        ));
    }
    let edge = |tensor: &Tensor, node: Option<Arc<Node>>| Edge {
        node,
        shape: tensor.shape.clone(),
        dtype: tensor.dtype(),
    };
    let edges = inputs
        .iter()
        .map(|input| edge(input, input.node.clone().filter(|_| input.requires_grad())));
    let count = outputs.len();
    let function: Joint = Arc::new(move |gradients: Gradients, retain: bool| {
        Python::attach(|py| {
            let result = backward.call1(py, (PyTuple::new(py, gradients)?, retain))?;
            extracted(result.bind(py))
        })
        .map_err(raised)
    });
    let joint = Node::new(Rule::Joint(name, function, count), edges.collect());
    lock(joint.extra()).object = object;
    for (index, output) in outputs.iter_mut().enumerate() {
        let edges = vec![edge(output, Some(Arc::clone(&joint)))];
        output.node = Some(Node::new(Rule::Part(index), edges));
    }
    Ok((outputs, Some(GradNode(joint))))
}

/// A tensor that a formula needs later: calling this gives its values now, with its graph.
#[pyclass(module = "rustorch", frozen)]
pub(super) struct KeptTensor {
    kept: Kept,
    from: Origin,
}

enum Origin {
    Node(Option<Arc<Node>>),
    /// The result with this number of a function. The function itself keeps this value, so it must
    /// not keep the function.
    Result(Weak<Node>, usize),
}

#[pymethods]
impl KeptTensor {
    fn __call__(&self) -> PyResult<Tensor> {
        let value = match &self.kept {
            Kept::Tensor(value) => value.alias(),
            Kept::Packed(unpack) => unpack().map_err(PyErr::from)?,
        };
        let node = match &self.from {
            Origin::Node(node) => node.clone(),
            Origin::Result(joint, index) => joint.upgrade().map(|joint| {
                let edge = Edge {
                    node: Some(joint),
                    shape: value.shape.clone(),
                    dtype: value.dtype(),
                };
                Node::new(Rule::Part(*index), vec![edge])
            }),
        };
        Ok(Tensor { node, ..value })
    }
}

#[pyfunction]
pub(super) fn _keep(tensor: PyRef<'_, Tensor>) -> PyResult<KeptTensor> {
    refuse(&[&tensor])?;
    Ok(KeptTensor {
        kept: tensor.snapshot()?.kept().map_err(PyErr::from)?,
        from: Origin::Node(tensor.node.clone()),
    })
}

/// `_keep` for a result of `_join_results`, to be kept by that function.
#[pyfunction]
pub(super) fn _keep_result(tensor: PyRef<'_, Tensor>) -> PyResult<KeptTensor> {
    let from = match tensor.node.as_deref() {
        Some(Node {
            rule: Rule::Part(index),
            inputs,
            ..
        }) => {
            let joint = inputs[0].node.as_ref();
            Origin::Result(joint.map(Arc::downgrade).unwrap_or_default(), *index)
        }
        _ => Origin::Node(None),
    };
    Ok(KeptTensor {
        kept: tensor.snapshot()?.kept().map_err(PyErr::from)?,
        from,
    })
}

/// `pack` gets each tensor that this thread saves, and returns the function that brings it back.
#[pyfunction]
#[pyo3(signature = (pack))]
pub(super) fn _set_pack(pack: Option<Py<PyAny>>) {
    let wrap = |pack: Py<PyAny>| -> autograd::Pack {
        Arc::new(move |tensor: Tensor| {
            let unpack = Python::attach(|py| pack.call1(py, (tensor,))).map_err(raised)?;
            Ok(Kept::Packed(Arc::new(move || {
                Python::attach(|py| {
                    let result = unpack.call0(py)?;
                    let tensor = result.extract::<PyRef<'_, Tensor>>(py)?;
                    Ok::<_, PyErr>(tensor.detach())
                })
                .map_err(raised)
            })))
        })
    };
    autograd::set_pack(pack.map(wrap));
}

/// Whether the next calls of `backward` compute tangents, which do not go through hooks. None only
/// asks. Returns the setting before.
#[pyfunction]
#[pyo3(signature = (forward))]
pub(super) fn _set_forward(forward: Option<bool>) -> bool {
    autograd::set_forward(forward)
}

/// Whether operations remember where they were called, and whether `backward` looks for nan.
/// Returns the setting before.
#[pyfunction]
pub(super) fn _set_anomaly(enabled: bool, check_nan: bool) -> (bool, bool) {
    autograd::set_anomaly((enabled, check_nan))
}
