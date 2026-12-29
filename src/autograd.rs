//! Reverse-mode automatic differentiation.
//!
//! An operation on a tensor that requires gradients gives its result a `Node`, which holds
//! the inputs' nodes and what the derivative needs. `Tensor::backward` visits the nodes from
//! the newest to the oldest, so every node has its whole gradient before it passes it on.

use crate::attention::Attention;
use crate::backend::{Regions, Resizing, Storage, UnaryOp, Windows};
use crate::{Comparison, DType, IndexTarget, Tensor, TensorError, TensorIndex, layout};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const ALL: TensorIndex<'static> = TensorIndex::Slice {
    start: None,
    stop: None,
    step: 1,
};

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Set whether this thread records operations; returns the previous setting.
pub(crate) fn set_grad_enabled(enabled: bool) -> bool {
    GRAD_ENABLED.replace(enabled)
}

/// Run `body` without recording operations for `backward`, like `torch.no_grad()`.
pub fn no_grad<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_grad_enabled(self.0);
        }
    }
    let _restore = Restore(set_grad_enabled(false));
    body()
}

/// The values that a derivative needs, until `backward` uses them up.
pub(crate) type Saved = Mutex<Option<[Option<Tensor>; 2]>>;

/// Turns the gradient of a result into those of its inputs.
#[cfg(feature = "python")]
pub(crate) type Function =
    Arc<dyn Fn(&Tensor) -> Result<Vec<Option<Tensor>>, TensorError> + Send + Sync>;

/// How a node turns the gradient of its result into the gradients of its inputs.
pub(crate) enum Rule {
    /// A tensor the user marked; its gradient is kept instead of passed on.
    Leaf(Mutex<Option<Tensor>>),
    /// `clone` and conversions between float dtypes.
    Copy,
    Add,
    Sub,
    Mul(Saved),
    Div(Saved),
    /// `left ** right`, saving both.
    Pow(Saved),
    Matmul(Saved),
    /// Saves the queries and keys, then the values and the shares.
    Attention(Attention, Box<[Saved; 2]>),
    Neg,
    /// Saves the input for `abs`, `square` and `log`, otherwise the result.
    Unary(UnaryOp, Saved),
    /// `leaky_relu` with this slope, saving the input.
    LeakyRelu(f64, Saved),
    /// A function of each element, saving its slope there.
    Slope(Saved),
    /// `1 / input`, saving the result.
    Reciprocal(Saved),
    /// `softmax`, or `log_softmax` if `log`.
    Softmax {
        dim: isize,
        log: bool,
        result: Saved,
    },
    /// `layer_norm` over rows of this length, saving the result and the scale of each row.
    Normalize(usize, Saved),
    /// `take_rows`: the row of the input that each row of the result comes from.
    Rows(Mutex<Option<Arc<Vec<usize>>>>),
    /// The input shape with every summed dimension as size 1.
    Sum(Vec<usize>),
    /// `cumsum` along this dimension.
    Cumsum(usize),
    Mean(Vec<usize>),
    /// Also the reduced dimension (None for all), and the saved input and result.
    Product(Vec<usize>, Option<usize>, Saved),
    /// `amax` and `amin`, saving the input and the result.
    Extremum(Vec<usize>, Saved),
    /// `reshape`, `squeeze` and others that keep the order of the elements.
    Reshape,
    /// The input dimension that each result dimension comes from.
    Permute(Vec<usize>),
    /// Basic indexing: the result's offset and strides within a contiguous input.
    Slice(usize, Vec<usize>),
    /// `conv2d` with this many groups, saving the filters and the images.
    Convolution(Windows, usize, Saved),
    /// A formula in Python.
    #[cfg(feature = "python")]
    Function(Mutex<Option<Function>>),
    /// The function with this name has no derivative, which only matters for `backward`.
    Missing(String),
    /// Cutting images into patches for `conv2d`.
    Windows(Windows),
    /// Adding up patches to images for `conv_transpose2d`.
    Patches(Windows),
    /// `interpolate2d`.
    Resize(Resizing),
    /// Average pooling.
    Averages(Regions),
    /// `input[index] = value`: the elements that come from the value.
    #[cfg(feature = "python")]
    Assign(Region),
    /// Index tensors: the position of each result element in a contiguous input.
    Elements(Mutex<Option<Arc<Vec<usize>>>>),
    /// `accumulate`: the position in the result that each added element belongs to.
    Accumulate(Mutex<Option<Arc<Vec<usize>>>>),
    /// `where`, `clamp`, `maximum` and `minimum`: each result element comes from one input.
    Select(Mutex<Option<Selection>>),
    /// `cat`, or `stack` if `dim` is new.
    Join {
        dim: usize,
        new_dim: bool,
    },
}

/// Elements of a contiguous tensor that an index selects.
#[cfg(feature = "python")]
pub(crate) enum Region {
    View {
        offset: usize,
        shape: Vec<usize>,
        strides: Vec<usize>,
    },
    Elements {
        offsets: Vec<usize>,
        shape: Vec<usize>,
    },
}

/// Where each input receives the gradient of the result.
pub(crate) struct Selection {
    /// One bool mask per input; None for all false.
    masks: Vec<Option<Tensor>>,
    /// Where two inputs were equal, so that each gets half of the gradient.
    ties: Option<Tensor>,
}

impl Rule {
    pub(crate) fn select(masks: Vec<Option<Tensor>>, ties: Option<Tensor>) -> Self {
        Self::Select(Mutex::new(Some(Selection { masks, ties })))
    }

    pub(crate) fn rows(rows: Vec<usize>) -> Self {
        Self::Rows(Mutex::new(Some(Arc::new(rows))))
    }

    pub(crate) fn accumulate(offsets: Vec<usize>) -> Self {
        Self::Accumulate(Mutex::new(Some(Arc::new(offsets))))
    }

    pub(crate) fn elements(offsets: Vec<usize>) -> Self {
        Self::Elements(Mutex::new(Some(Arc::new(offsets))))
    }
}

struct Edge {
    /// None if the input does not require gradients.
    node: Option<Arc<Node>>,
    shape: Vec<usize>,
    dtype: DType,
}

pub(crate) struct Node {
    /// Creation order. A result is always newer than its inputs.
    order: u64,
    /// Only a leaf can turn this off.
    requires_grad: AtomicBool,
    rule: Rule,
    inputs: Vec<Edge>,
}

impl Node {
    fn new(rule: Rule, inputs: Vec<Edge>) -> Arc<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Arc::new(Self {
            order: NEXT.fetch_add(1, Ordering::Relaxed),
            requires_grad: AtomicBool::new(true),
            rule,
            inputs,
        })
    }
}

/// Printing the graph could repeat shared parts endlessly, so only the position is shown.
impl fmt::Debug for Node {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Node({})", self.order)
    }
}

/// Frees long graphs in a loop: the default recursion would overflow the stack.
impl Drop for Node {
    fn drop(&mut self) {
        let mut pending = std::mem::take(&mut self.inputs);
        while let Some(edge) = pending.pop() {
            if let Some(mut node) = edge.node.and_then(Arc::into_inner) {
                pending.append(&mut node.inputs);
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Every update is a single assignment, so a panic cannot leave a partial value.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether an operation on `inputs` must be recorded.
pub(crate) fn tracks(inputs: &[&Tensor]) -> bool {
    GRAD_ENABLED.get() && inputs.iter().any(|input| input.requires_grad())
}

/// Reject an operation without a derivative rule, which would silently lose gradients.
pub(crate) fn reject(name: &str, inputs: &[&Tensor]) -> Result<(), TensorError> {
    if tracks(inputs) {
        return Err(TensorError(format!(
            "{name} does not support gradients yet. Use detach() or no_grad if you do not need them."
        )));
    }
    Ok(())
}

#[cfg(feature = "python")]
pub(crate) const SHARED: &str = "an in-place operation on a tensor that shares its memory does \
    not support gradients yet. Write `x = x + y` instead of `x += y`, and `x[0] = x[0] + y` \
    instead of `x[0] += y`";

/// Fails unless a recorded in-place operation may put its result in the place of `target`.
/// Views of the old values would not see the change. `source` may be such a view, if the
/// caller checks that its values stay.
#[cfg(feature = "python")]
pub(crate) fn check_replaceable(
    target: &Tensor,
    source: Option<&Tensor>,
) -> Result<(), TensorError> {
    if target.requires_grad() && target.is_leaf() {
        return reject_write(target, target);
    }
    let known = source.is_some_and(|source| {
        source.storage.is_same(&target.storage) && !std::ptr::eq(source, target)
    });
    if target.storage.tensors() > 1 + usize::from(known) {
        return Err(TensorError(SHARED.into()));
    }
    Ok(())
}

/// Reject writing to `target` if either tensor is tracked.
pub(crate) fn reject_write(target: &Tensor, value: &Tensor) -> Result<(), TensorError> {
    if tracks(&[target]) && target.is_leaf() {
        return Err(TensorError(
            "a leaf Variable that requires grad is being used in an in-place operation.".into(),
        ));
    }
    reject("an in-place operation", &[target, value])
}

/// Save the operands of a product: each one only if the other needs a gradient.
pub(crate) fn saved(left: &Tensor, right: &Tensor) -> Result<Saved, TensorError> {
    let save = |tensor: &Tensor, other: &Tensor| {
        other.requires_grad().then(|| tensor.snapshot()).transpose()
    };
    Ok(Mutex::new(Some([save(left, right)?, save(right, left)?])))
}

/// Like `saved`, for a matrix product, which reads flipped matrices without a copy.
pub(crate) fn saved_matrices(left: &Tensor, right: &Tensor) -> Result<Saved, TensorError> {
    let save = |tensor: &Tensor, other: &Tensor| {
        let snapshot = || match tensor.flipped()? {
            Some(flipped) => flipped.snapshot()?.transpose(-1, -2),
            None => tensor.snapshot(),
        };
        other.requires_grad().then(snapshot).transpose()
    };
    Ok(Mutex::new(Some([save(left, right)?, save(right, left)?])))
}

/// Save the operands of `left / right`: the divisor is always needed.
pub(crate) fn saved_quotient(left: &Tensor, right: &Tensor) -> Result<Saved, TensorError> {
    let left = right.requires_grad().then(|| left.snapshot()).transpose()?;
    Ok(Mutex::new(Some([left, Some(right.snapshot()?)])))
}

/// Keep two values that no later write can change.
pub(crate) fn keep(values: [Tensor; 2]) -> Saved {
    Mutex::new(Some(values.map(Some)))
}

/// Keep the slope of a function, which nothing else can change.
pub(crate) fn save_slope(slope: Option<Tensor>) -> Saved {
    Mutex::new(Some([slope, None]))
}

/// Save the one value that a derivative needs.
pub(crate) fn save(tensor: &Tensor) -> Result<Saved, TensorError> {
    Ok(Mutex::new(Some([Some(tensor.snapshot()?), None])))
}

/// Save the input and the result of a reduction.
pub(crate) fn save_with_result(input: &Tensor, result: &Tensor) -> Result<Saved, TensorError> {
    Ok(Mutex::new(Some([
        Some(input.snapshot()?),
        Some(result.snapshot()?),
    ])))
}

/// The gradient of `prod` over `dim` (all dimensions if None), with PyTorch's formulas.
/// `gradient` and `result` have size 1 in the reduced dimensions.
fn product_gradient(
    gradient: &Tensor,
    input: &Tensor,
    result: &Tensor,
    dim: Option<usize>,
) -> Result<Tensor, TensorError> {
    if input.ndim() == 0 {
        return Ok(gradient.alias());
    }
    let is_zero = input
        .compare_scalar(0.0, Comparison::Eq)?
        .to(DType::Int64)?;
    let zeros = is_zero.sum()?;
    if zeros.compare_scalar(0, Comparison::Eq)?.is_truthy()? {
        return gradient.mul(&result.div(input)?);
    }
    if dim.is_none() && zeros.compare_scalar(1, Comparison::Gt)?.is_truthy()? {
        return Tensor::zeros_dtype(input.shape.clone(), input.dtype());
    }
    // Dividing by zero is impossible: multiply all the other elements instead.
    let (len, inner) = match dim {
        Some(dim) => (input.shape[dim], input.shape[dim + 1..].iter().product()),
        None => (input.numel(), 1),
    };
    let others = Tensor {
        storage: input.dense()?.products_of_others(len, inner)?.into(),
        ..input.snapshot()?
    };
    gradient.mul(&others)
}

/// Where every given condition holds; None if none is given.
pub(crate) fn both(
    first: Option<Result<Tensor, TensorError>>,
    second: Option<Result<Tensor, TensorError>>,
) -> Result<Option<Tensor>, TensorError> {
    match (first.transpose()?, second.transpose()?) {
        (Some(first), Some(second)) => first.bitwise_and(&second).map(Some),
        (first, second) => Ok(first.or(second)),
    }
}

/// `maximum` (`loses` is Lt) or `minimum` (Gt). As in PyTorch, both inputs get the whole
/// gradient where either is NaN.
pub(crate) fn extremum_rule(
    left: &Tensor,
    right: &Tensor,
    loses: Comparison,
) -> Result<Rule, TensorError> {
    let keeps = |a: &Tensor, b: &Tensor| a.compare(b, loses)?.bitwise_not().map(Some);
    Ok(Rule::select(
        vec![keeps(left, right)?, keeps(right, left)?],
        Some(left.compare(right, Comparison::Eq)?),
    ))
}

/// `clamp` with tensor bounds: the masks of the input, then of the bounds that are given.
pub(crate) fn clamp_rule(
    input: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
) -> Result<Rule, TensorError> {
    let mut masks = vec![both(
        min.map(|min| input.compare(min, Comparison::Ge)),
        max.map(|max| input.compare(max, Comparison::Le)),
    )?];
    if let Some(min) = min {
        masks.push(both(
            Some(input.compare(min, Comparison::Lt)),
            max.map(|max| min.compare(max, Comparison::Lt)),
        )?);
    }
    if let Some(max) = max {
        let above = input.compare(max, Comparison::Gt)?;
        masks.push(Some(match min {
            Some(min) => above.bitwise_or(&max.compare(min, Comparison::Lt)?)?,
            None => above,
        }));
    }
    Ok(Rule::select(masks, None))
}

/// The sum of two gradients of one shape and dtype, in the memory of the first if possible.
fn add_up(earlier: Tensor, gradient: &Tensor) -> Result<Tensor, TensorError> {
    let total = earlier.snapshot()?;
    drop(earlier);
    if total.storage.is_unshared() {
        total.plus(gradient)
    } else {
        total.add(gradient)
    }
}

/// Add the `gradient` of a part, which `Rule::Slice` describes, to the gradient of the whole input
/// without going through all of it. False if other tensors use that memory.
fn add_part(
    whole: &Tensor,
    gradient: &Tensor,
    offset: usize,
    strides: &[usize],
) -> Result<bool, TensorError> {
    let alone = whole.storage.tensors() == 1 && whole.storage.is_unshared();
    if !alone || !whole.owns_all(gradient.dtype()) {
        return Ok(false);
    }
    let part = whole.view_of(offset, gradient.shape.clone(), strides.to_vec());
    // A caller can change the public `shape` of a view after it was recorded.
    part.validate()?;
    let sum = part.add(gradient)?;
    whole.assign(&IndexTarget::View(part), &sum)?;
    Ok(true)
}

/// A tensor like `gradient`, computed by `kernel` from its values and those of `saved`.
fn combine(
    gradient: &Tensor,
    saved: &Tensor,
    kernel: impl Fn(&Storage, &Storage) -> Result<Storage, TensorError>,
) -> Result<Tensor, TensorError> {
    // Only a caller that changed the public `shape` of a result can get this error.
    if gradient.shape != saved.shape {
        return Err(TensorError(format!(
            "a gradient of shape {:?} does not fit a result of shape {:?}",
            gradient.shape, saved.shape
        )));
    }
    let storage = kernel(&*gradient.dense()?, &*saved.dense()?)?;
    Ok(Tensor {
        storage: storage.into(),
        offset: 0,
        node: None,
        shape: saved.shape.clone(),
        strides: layout(&saved.shape)?.1,
    })
}

/// `combine` with a kernel that can use a `gradient` of one number for all elements.
fn by_element(
    gradient: &Tensor,
    saved: &Tensor,
    kernel: impl Fn(&Storage, &Storage) -> Result<Storage, TensorError>,
) -> Result<Tensor, TensorError> {
    let single = gradient.numel() > 1 && gradient.strides.iter().all(|&stride| stride == 0);
    if !single || gradient.shape != saved.shape {
        return combine(gradient, saved, kernel);
    }
    let number = gradient.view_of(gradient.offset, vec![], vec![]).dense()?;
    Ok(Tensor {
        storage: kernel(&number, &*saved.dense()?)?.into(),
        ..saved.snapshot()?
    })
}

/// Repeat a reduction's `gradient`, first given the shape `kept`, over the `input`. A single number
/// is not copied for each element.
fn expand(gradient: &Tensor, kept: &[usize], input: &Edge) -> Result<Tensor, TensorError> {
    let gradient = with_shape(gradient, kept)?;
    let strides = gradient.broadcast_strides(input.shape.len())?;
    let values = gradient.storage_as(input.dtype)?;
    if gradient.numel() == 1 {
        return Ok(Tensor {
            storage: values.into(),
            offset: 0,
            node: None,
            shape: input.shape.clone(),
            strides,
        });
    }
    Ok(Tensor {
        storage: values.gather_view(0, &input.shape, &strides)?.into(),
        offset: 0,
        node: None,
        shape: input.shape.clone(),
        strides: layout(&input.shape)?.1,
    })
}

/// Sum the dimensions that broadcasting added, giving a gradient of the input's `shape`.
fn sum_to(gradient: Tensor, shape: &[usize]) -> Result<Tensor, TensorError> {
    if gradient.shape == shape {
        return Ok(gradient);
    }
    // Only a caller that changed the public `shape` of a result can get this error.
    let added = gradient.ndim().checked_sub(shape.len()).ok_or_else(|| {
        TensorError(format!(
            "a gradient of shape {:?} does not fit an input of shape {shape:?}",
            gradient.shape
        ))
    })?;
    let dims: Vec<isize> = (0..gradient.ndim())
        .filter(|&dim| dim < added || (shape[dim - added] == 1 && gradient.shape[dim] != 1))
        .map(|dim| dim as isize)
        .collect();
    with_shape(&gradient.sum_dims(&dims, true)?, shape)
}

/// `gradient * other` for an input that may have been broadcast. If each of its numbers was
/// multiplied by many that follow each other, this adds up the products as they are made.
fn product_to(gradient: &Tensor, other: &Tensor, edge: &Edge) -> Result<Tensor, TensorError> {
    let shape = &gradient.shape;
    // The dimensions that were not broadcast must be next to each other.
    let kept = shape.len().checked_sub(edge.shape.len()).and_then(|added| {
        let kept = |&dim: &usize| dim >= added && edge.shape[dim - added] != 1;
        let first = (0..shape.len()).find(kept)?;
        let last = (0..shape.len()).rfind(kept)?;
        let same = (first..=last).all(|dim| edge.shape[dim - added] == shape[dim]);
        same.then_some(first..last + 1)
    });
    if let Some(kept) = kept
        && other.shape == *shape
        && gradient.dtype() == edge.dtype
        && other.dtype() == edge.dtype
        && gradient.is_contiguous()
        && gradient.numel() > 0
    {
        let run: usize = shape[kept.end..].iter().product();
        let count: usize = shape[kept].iter().product();
        if run >= 32 {
            let sums = gradient.dense()?;
            let sums = sums.sum_products(&*other.dense()?, run, count)?;
            return Ok(Tensor {
                storage: sums.into(),
                offset: 0,
                node: None,
                shape: edge.shape.clone(),
                strides: layout(&edge.shape)?.1,
            });
        }
    }
    gradient.mul(other)
}

fn with_shape(tensor: &Tensor, shape: &[usize]) -> Result<Tensor, TensorError> {
    tensor.reshape(&shape.iter().map(|&size| size as isize).collect::<Vec<_>>())
}

/// The gradients of `left @ right`, with 1-D operands treated as a row and a column.
fn matmul_gradients(
    gradient: &Tensor,
    edges: &[Edge],
    [left, right]: [Option<Tensor>; 2],
) -> Result<Vec<Option<Tensor>>, TensorError> {
    let (a, b) = (&edges[0].shape, &edges[1].shape);
    if b.len() > 2 {
        // One product for each matrix, summed over the dimensions that were broadcast.
        let row = [&[1], &a[..]].concat();
        let a_matrix = if a.len() == 1 { &row } else { a };
        let mut shape = gradient.shape.clone();
        if a.len() == 1 {
            shape.insert(shape.len().saturating_sub(1), 1);
        }
        let gradient = with_shape(gradient, &shape)?;
        let for_left = |right: Tensor| {
            // One matrix on the left, as in a convolution: add up the products as they are made.
            let batch = &b[..b.len() - 2];
            if let (&[m, k], Some(&n)) = (&a_matrix[..], b.last())
                && gradient.shape == [batch, &[m, n]].concat()
                && right.shape == *b
                && gradient.dtype() == right.dtype()
                && right.is_contiguous()
                && ![m, k, n].contains(&0)
            {
                let (gradient, right) = (gradient.dense()?, right.dense()?);
                let count = batch.iter().product();
                if let Some(sum) = gradient.matmul_sum(&right, (m, n, k), count)? {
                    let sum = Tensor {
                        storage: sum.into(),
                        offset: 0,
                        node: None,
                        shape: vec![m, k],
                        strides: vec![k, 1],
                    };
                    return with_shape(&sum, a);
                }
            }
            let result = gradient.matmul(&right.transpose(-1, -2)?)?;
            with_shape(&sum_to(result, a_matrix)?, a)
        };
        let for_right = |left: Tensor| {
            let left = with_shape(&left, a_matrix)?.transpose(-1, -2)?;
            sum_to(left.matmul(&gradient)?, b)
        };
        return Ok(vec![
            right.map(for_left).transpose()?,
            left.map(for_right).transpose()?,
        ]);
    }
    // With one matrix on the right, all matrices on the left act as a single tall one.
    let rows = a[..a.len() - 1].iter().product();
    let columns = if b.len() == 2 { b[1] } else { 1 };
    let gradient = with_shape(gradient, &[rows, columns])?;
    let for_left = |right: Tensor| {
        let right = with_shape(&right, &[b[0], columns])?;
        let right = right.t()?;
        // PyTorch multiplies by a vector here, which keeps -0.0; matmul adds to +0.0.
        let result = if b.len() == 1 {
            gradient.mul(&right)?
        } else {
            gradient.matmul(&right)?
        };
        with_shape(&result, a)
    };
    let for_right = |left: Tensor| {
        let left = with_shape(&left, &[rows, b[0]])?;
        let left = left.t()?;
        let result = if a.len() == 1 && b.len() == 1 {
            left.mul(&gradient)?
        } else {
            left.matmul(&gradient)?
        };
        with_shape(&result, b)
    };
    Ok(vec![
        right.map(for_left).transpose()?,
        left.map(for_right).transpose()?,
    ])
}

/// Take the values saved for a derivative, or use `keep` to leave them for the next time.
fn take_saved<T>(
    saved: &Mutex<Option<T>>,
    retain_graph: bool,
    keep: impl Fn(&T) -> T,
) -> Result<T, TensorError> {
    let mut saved = lock(saved);
    let values = if retain_graph {
        saved.as_ref().map(keep)
    } else {
        saved.take()
    };
    values.ok_or_else(|| {
        TensorError(
            "Trying to backward through the graph a second time (or directly access saved \
             tensors after they have already been freed). Specify retain_graph=True if you \
             need to backward through the graph a second time."
                .into(),
        )
    })
}

impl Node {
    /// The gradient of every input, before it is reduced to the input's shape and dtype.
    fn input_gradients(
        &self,
        gradient: Tensor,
        retain_graph: bool,
    ) -> Result<Vec<Option<Tensor>>, TensorError> {
        let take = |saved: &Saved| {
            take_saved(saved, retain_graph, |values| {
                values.each_ref().map(|t| t.as_ref().map(Tensor::alias))
            })
        };
        let one = |value: Option<Tensor>| {
            value.ok_or_else(|| TensorError("internal error: a saved value is missing".into()))
        };
        // These rules can use one number for all elements, see `expand`. Others may read the
        // gradient several times.
        let gradient = match &self.rule {
            Rule::Copy | Rule::Add | Rule::Sub | Rule::Neg => gradient,
            Rule::Mul(_) | Rule::Slope(_) | Rule::Unary(..) | Rule::LeakyRelu(..) => gradient,
            _ if gradient.is_contiguous() => gradient,
            _ => gradient.snapshot()?,
        };
        Ok(match &self.rule {
            Rule::Leaf(_) => Vec::new(),
            Rule::Copy => vec![Some(gradient)],
            Rule::Add => vec![Some(gradient.alias()), Some(gradient)],
            Rule::Sub => {
                let negated = self.inputs[1].node.is_some().then(|| gradient.neg());
                vec![Some(gradient), negated.transpose()?]
            }
            Rule::Mul(saved) => {
                let [left, right] = take(saved)?;
                let part = |other: Option<Tensor>, edge: &Edge| {
                    let part = other.map(|other| product_to(&gradient, &other, edge));
                    part.transpose()
                };
                vec![part(right, &self.inputs[0])?, part(left, &self.inputs[1])?]
            }
            Rule::Matmul(saved) => matmul_gradients(&gradient, &self.inputs, take(saved)?)?,
            Rule::Attention(sizes, saved) => {
                let [first, second] = &**saved;
                let ([query, key], [value, shares]) = (take(first)?, take(second)?);
                let saved = [one(query)?, one(key)?, one(value)?, one(shares)?];
                sizes.input_gradients(&gradient, saved)?.map(Some).into()
            }
            Rule::Div(saved) => {
                let [left, right] = take(saved)?;
                let right = one(right)?;
                let for_left = self.inputs[0].node.is_some().then(|| gradient.div(&right));
                let for_right =
                    left.map(|left| gradient.neg()?.mul(&left.div(&right)?.div(&right)?));
                vec![for_left.transpose()?, for_right.transpose()?]
            }
            Rule::Pow(saved) => {
                let [left, right] = take(saved)?;
                let (left, right) = (one(left)?, one(right)?);
                let zero = Tensor::zeros_dtype(Vec::new(), gradient.dtype())?;
                let for_left = || {
                    let slope = right.mul(&left.pow(&right.sub_scalar(1i64)?)?)?;
                    // Also where the power is infinite.
                    let constant = right.compare_scalar(0i64, Comparison::Eq)?;
                    Tensor::where_cond(&constant, &zero, &gradient.mul(&slope)?)
                };
                let for_right = || {
                    let slope = left.pow(&right)?.mul(&left.to(gradient.dtype())?.log()?)?;
                    let constant = left
                        .compare_scalar(0i64, Comparison::Eq)?
                        .bitwise_and(&right.compare_scalar(0i64, Comparison::Ge)?)?;
                    Tensor::where_cond(&constant, &zero, &gradient.mul(&slope)?)
                };
                let needed = |index: usize| self.inputs[index].node.is_some();
                vec![
                    needed(0).then(for_left).transpose()?,
                    needed(1).then(for_right).transpose()?,
                ]
            }
            Rule::Reshape => vec![Some(with_shape(&gradient, &self.inputs[0].shape)?)],
            Rule::Permute(order) => {
                let mut inverse = vec![0; order.len()];
                for (result_dim, &input_dim) in order.iter().enumerate() {
                    inverse[input_dim] = result_dim as isize;
                }
                vec![Some(gradient.permute(&inverse)?)]
            }
            #[cfg(feature = "python")]
            Rule::Function(function) => {
                let gradients = take_saved(function, retain_graph, Arc::clone)?(&gradient)?;
                if gradients.len() != self.inputs.len() {
                    return Err(TensorError(
                        "internal error: a formula has the wrong size".into(),
                    ));
                }
                gradients
            }
            Rule::Missing(name) => {
                return Err(TensorError(format!(
                    "the derivative for '{name}' is not implemented"
                )));
            }
            Rule::Slice(offset, strides) => {
                let input = &self.inputs[0];
                let result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                let part = result.view_of(*offset, gradient.shape.clone(), strides.clone());
                // A caller can change the public `shape` of a view after it was recorded.
                part.validate()?;
                result.assign(&IndexTarget::View(part), &gradient)?;
                vec![Some(result)]
            }
            Rule::Normalize(len, saved) => {
                let [output, scales] = take(saved)?;
                let scales = one(scales)?.dense()?;
                vec![Some(combine(
                    &gradient,
                    &one(output)?,
                    |gradient, output| gradient.normalize_rows_gradient(output, &scales, *len),
                )?)]
            }
            Rule::Rows(rows) => {
                let rows = take_saved(rows, retain_graph, Arc::clone)?;
                let input = &self.inputs[0];
                let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                let values = gradient.dense()?;
                result.storage = values
                    .add_rows(&rows, input.shape[1..].iter().product(), result.numel())?
                    .into();
                vec![Some(result)]
            }
            Rule::Convolution(windows, groups, saved) => {
                // A convolution is a matrix product with the patches of the images.
                let [weight, images] = take(saved)?;
                let [filters, patch] = {
                    let shape = &self.inputs[0].shape;
                    [shape[0], shape[1..].iter().product()]
                };
                let positions = windows.output.iter().product();
                let (batch, groups) = (windows.batch, *groups);
                let mut shapes = [
                    vec![filters / groups, patch],
                    vec![batch, patch, positions],
                    vec![batch, filters / groups, positions],
                ];
                if groups > 1 {
                    shapes[0].insert(0, groups);
                    shapes[1].insert(1, groups);
                    shapes[2].insert(1, groups);
                }
                let patches = |images: Tensor| -> Result<Tensor, TensorError> {
                    with_shape(&crate::conv::patches(&images, *windows)?, &shapes[1])
                };
                let saved = [
                    weight
                        .map(|weight| with_shape(&weight, &shapes[0]))
                        .transpose()?,
                    images.map(patches).transpose()?,
                ];
                let edges = [0, 1].map(|index| Edge {
                    node: self.inputs[index].node.clone(),
                    shape: shapes[index].clone(),
                    dtype: self.inputs[index].dtype,
                });
                let gradient = with_shape(&gradient, &shapes[2])?;
                let mut gradients = matmul_gradients(&gradient, &edges, saved)?.into_iter();
                let weight = gradients.next().flatten();
                let patches = gradients.next().flatten();
                let input = &self.inputs[1];
                let images = |patches: Tensor| {
                    let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                    result.storage = patches.dense()?.add_windows(windows)?.into();
                    Ok::<_, TensorError>(result)
                };
                vec![
                    weight
                        .map(|weight| with_shape(&weight, &self.inputs[0].shape))
                        .transpose()?,
                    patches.map(images).transpose()?,
                ]
            }
            Rule::Windows(windows) => {
                let input = &self.inputs[0];
                let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                result.storage = gradient.dense()?.add_windows(windows)?.into();
                vec![Some(result)]
            }
            Rule::Patches(windows) => {
                let input = &self.inputs[0];
                let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                result.storage = gradient.dense()?.take_windows(windows)?.into();
                vec![Some(result)]
            }
            Rule::Resize(resizing) => {
                let input = &self.inputs[0];
                let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                result.storage = gradient.dense()?.resize_gradient(resizing)?.into();
                vec![Some(result)]
            }
            Rule::Averages(regions) => {
                let input = &self.inputs[0];
                let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                if gradient.numel() > 0 {
                    let gradient = gradient.dense()?;
                    result.storage = gradient.average_regions_gradient(regions)?.into();
                }
                vec![Some(result)]
            }
            #[cfg(feature = "python")]
            Rule::Assign(region) => {
                let size = &self.inputs[1].shape;
                let base = gradient.snapshot()?;
                drop(gradient);
                let (part, target) = match region {
                    Region::View {
                        offset,
                        shape,
                        strides,
                    } => {
                        let view = base.view_of(*offset, shape.clone(), strides.clone());
                        view.validate()?;
                        (view.snapshot()?, IndexTarget::View(view))
                    }
                    Region::Elements { offsets, shape } => {
                        let part = Tensor {
                            storage: base.storage.read().gather(offsets)?.into(),
                            offset: 0,
                            node: None,
                            strides: layout(shape)?.1,
                            shape: shape.clone(),
                        };
                        let target = IndexTarget::Elements {
                            offsets: offsets.clone(),
                            shape: shape.clone(),
                            rule: crate::ValueRule::Convert,
                        };
                        (part, target)
                    }
                };
                let for_value = self.inputs[1].node.is_some().then(|| {
                    // Assigning ignores the leading size-1 dimensions of the value.
                    let extra = size.len().saturating_sub(part.ndim());
                    with_shape(&sum_to(part, &size[extra..])?, size)
                });
                let for_value = for_value.transpose()?;
                if self.inputs[0].node.is_some() {
                    base.assign(&target, &Tensor::zeros_dtype(Vec::new(), base.dtype())?)?;
                }
                vec![self.inputs[0].node.is_some().then_some(base), for_value]
            }
            Rule::Elements(offsets) => {
                let offsets = take_saved(offsets, retain_graph, Arc::clone)?;
                let input = &self.inputs[0];
                let result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                let values = gradient.dense()?;
                result
                    .storage
                    .write(|output| output.scatter_add(&offsets, &values))?;
                vec![Some(result)]
            }
            Rule::Accumulate(offsets) => {
                let offsets = take_saved(offsets, retain_graph, Arc::clone)?;
                let shape = &self.inputs[1].shape;
                let for_values = self.inputs[1].node.is_some().then(|| {
                    Ok(Tensor {
                        storage: gradient.dense()?.gather(&offsets)?.into(),
                        offset: 0,
                        node: None,
                        strides: layout(shape)?.1,
                        shape: shape.clone(),
                    })
                });
                vec![Some(gradient), for_values.transpose()?]
            }
            Rule::Select(selection) => {
                let Selection { masks, ties } =
                    take_saved(selection, retain_graph, |selection| Selection {
                        masks: selection
                            .masks
                            .iter()
                            .map(|mask| mask.as_ref().map(Tensor::alias))
                            .collect(),
                        ties: selection.ties.as_ref().map(Tensor::alias),
                    })?;
                let gradient = match ties {
                    Some(ties) => Tensor::where_cond(&ties, &gradient.div_scalar(2.0)?, &gradient)?,
                    None => gradient,
                };
                let zero = Tensor::zeros_dtype(Vec::new(), gradient.dtype())?;
                masks
                    .into_iter()
                    .zip(&self.inputs)
                    .map(|(mask, edge)| {
                        mask.filter(|_| edge.node.is_some())
                            .map(|mask| Tensor::where_cond(&mask, &gradient, &zero))
                            .transpose()
                    })
                    .collect::<Result<_, _>>()?
            }
            Rule::Join { dim, new_dim } => {
                let mut start = 0;
                let mut gradients = Vec::with_capacity(self.inputs.len());
                for input in &self.inputs {
                    // `cat` skips tensors of shape [0], whatever the shape of the others.
                    let size = match (new_dim, &input.shape[..]) {
                        (true, _) => 1,
                        (false, [0]) => 0,
                        (false, shape) => shape[*dim],
                    };
                    let mut index = vec![ALL; *dim];
                    index.push(TensorIndex::Slice {
                        start: Some(start),
                        stop: Some(start + size as isize),
                        step: 1,
                    });
                    start += size as isize;
                    gradients.push(match input.node {
                        Some(_) => Some(with_shape(&gradient.index(&index)?, &input.shape)?),
                        None => None,
                    });
                }
                gradients
            }
            Rule::Neg => vec![Some(gradient.neg()?)],
            Rule::Slope(saved) => {
                let [slope, _] = take(saved)?;
                vec![Some(gradient.mul(&one(slope)?)?)]
            }
            Rule::Unary(operation, saved) => {
                let [value, _] = take(saved)?;
                let value = one(value)?;
                vec![Some(by_element(&gradient, &value, |gradient, saved| {
                    gradient.unary_gradient(saved, *operation)
                })?)]
            }
            Rule::LeakyRelu(slope, saved) => {
                let [input, _] = take(saved)?;
                vec![Some(by_element(
                    &gradient,
                    &one(input)?,
                    |gradient, input| gradient.leaky_relu_gradient(input, *slope),
                )?)]
            }
            Rule::Softmax { dim, log, result } => {
                let [result, _] = take(result)?;
                let result = one(result)?;
                vec![Some(if *dim + 1 == result.ndim() as isize {
                    let len = result.shape.last().copied().unwrap_or(1);
                    combine(&gradient, &result, |gradient, result| {
                        gradient.softmax_gradient(result, len, *log)
                    })?
                } else if *log {
                    let sum = gradient.sum_dims(&[*dim], true)?;
                    gradient.sub(&result.exp()?.mul(&sum)?)?
                } else {
                    let sum = gradient.mul(&result)?.sum_dims(&[*dim], true)?;
                    gradient.sub(&sum)?.mul(&result)?
                })]
            }
            Rule::Reciprocal(saved) => {
                let [result, _] = take(saved)?;
                let result = one(result)?;
                vec![Some(gradient.neg()?.mul(&result.mul(&result)?)?)]
            }
            Rule::Cumsum(dim) => vec![Some(gradient.cumsum_along(*dim, true)?)],
            Rule::Sum(kept) => vec![Some(expand(&gradient, kept, &self.inputs[0])?)],
            Rule::Product(kept, dim, saved) => {
                let [input, result] = take(saved)?;
                let result = with_shape(&one(result)?, kept)?;
                let gradient = with_shape(&gradient, kept)?;
                vec![Some(product_gradient(
                    &gradient,
                    &one(input)?,
                    &result,
                    *dim,
                )?)]
            }
            Rule::Extremum(kept, saved) => {
                let [input, result] = take(saved)?;
                // Equal extremes share the gradient; NaN gives 0 / 0 = NaN, as in PyTorch.
                let chosen =
                    one(input)?.compare(&with_shape(&one(result)?, kept)?, Comparison::Eq)?;
                let count = sum_to(chosen.to(DType::Int64)?, kept)?;
                let gradient = with_shape(&gradient, kept)?;
                vec![Some(gradient.mul(&chosen)?.div(&count)?)]
            }
            Rule::Mean(kept) => {
                let input = &self.inputs[0];
                let size = |shape: &[usize]| shape.iter().product::<usize>();
                // The number of elements in each mean; an empty input has no gradients.
                let count = size(&input.shape).checked_div(size(kept)).unwrap_or(1);
                let gradient = gradient.div_scalar(count as i64)?;
                vec![Some(expand(&gradient, kept, input)?)]
            }
        })
    }
}

impl Tensor {
    /// Whether operations on this tensor are recorded for `backward`.
    pub fn requires_grad(&self) -> bool {
        self.node
            .as_ref()
            .is_some_and(|node| node.requires_grad.load(Ordering::Relaxed))
    }

    /// Whether the tensor was created by the user rather than by a recorded operation.
    pub fn is_leaf(&self) -> bool {
        self.node
            .as_ref()
            .is_none_or(|node| matches!(node.rule, Rule::Leaf(_)))
    }

    /// Start or stop recording operations on this tensor, like `torch.Tensor.requires_grad_`.
    pub fn set_requires_grad(&mut self, requires_grad: bool) -> Result<(), TensorError> {
        if !self.is_leaf() {
            if requires_grad {
                return Ok(());
            }
            return Err(TensorError(
                "you can only change requires_grad flags of leaf variables. Use detach() to \
                 get a tensor that does not require gradients."
                    .into(),
            ));
        }
        if requires_grad && crate::category(self.dtype()) != 2 {
            return Err(TensorError(
                "only Tensors of floating point dtype can require gradients".into(),
            ));
        }
        match &self.node {
            Some(node) => node.requires_grad.store(requires_grad, Ordering::Relaxed),
            None if requires_grad => {
                self.node = Some(Node::new(Rule::Leaf(Mutex::new(None)), Vec::new()));
            }
            None => {}
        }
        Ok(())
    }

    /// The gradient that `backward` collected in this leaf. It shares the leaf's memory of
    /// it, so later `backward` calls and writes are visible.
    pub fn grad(&self) -> Option<Self> {
        match &self.node.as_ref()?.rule {
            Rule::Leaf(gradient) => lock(gradient).as_ref().map(Self::alias),
            _ => None,
        }
    }

    /// Forget the collected gradient, like `t.grad = None`.
    pub fn clear_grad(&self) {
        if let Some(Rule::Leaf(gradient)) = self.node.as_ref().map(|node| &node.rule) {
            *lock(gradient) = None;
        }
    }

    /// Replace the collected gradient of a leaf that requires gradients.
    pub fn keep_grad(&self, gradient: Self) -> Result<(), TensorError> {
        let Some(Rule::Leaf(kept)) = self.node.as_ref().map(|node| &node.rule) else {
            return Err(TensorError(
                "only a leaf that requires gradients can keep one".into(),
            ));
        };
        if gradient.shape != self.shape || gradient.dtype() != self.dtype() {
            return Err(TensorError(format!(
                "assigned grad has shape {:?} and dtype {}, but the tensor has {:?} and {}",
                gradient.shape,
                gradient.dtype(),
                self.shape,
                self.dtype()
            )));
        }
        *lock(kept) = Some(gradient.detach());
        Ok(())
    }

    /// The same data without gradient recording; writes are visible in both tensors.
    pub fn detach(&self) -> Self {
        self.view_of(self.offset, self.shape.clone(), self.strides.clone())
    }

    /// Record that `rule` made this tensor from `inputs`, if any of them requires gradients.
    pub(crate) fn recorded(
        mut self,
        inputs: &[&Self],
        rule: impl FnOnce(&Self) -> Result<Rule, TensorError>,
    ) -> Result<Self, TensorError> {
        if tracks(inputs) {
            let edges = inputs
                .iter()
                .map(|input| Edge {
                    node: input.node.clone().filter(|_| input.requires_grad()),
                    shape: input.shape.clone(),
                    dtype: input.dtype(),
                })
                .collect();
            self.node = Some(Node::new(rule(&self)?, edges));
        }
        Ok(self)
    }

    /// The gradients of this tensor for `inputs`, which may also be results of operations. None
    /// for an input that it was not computed from. The gradients of the leaves do not change.
    pub fn gradients(
        &self,
        inputs: &[&Self],
        gradient: Option<&Self>,
        retain_graph: bool,
    ) -> Result<Vec<Option<Self>>, TensorError> {
        let mut orders = Vec::with_capacity(inputs.len());
        for input in inputs {
            match input.node.as_ref().filter(|_| input.requires_grad()) {
                Some(node) => orders.push(node.order),
                None => {
                    return Err(TensorError(
                        "One of the differentiated Tensors does not require grad".into(),
                    ));
                }
            }
        }
        let oldest = orders.iter().copied().min().unwrap_or(0);
        let mut found = BTreeMap::new();
        no_grad(|| {
            self.pass_back(gradient, retain_graph, oldest, |node, gradient| {
                if orders.contains(&node.order) {
                    // A copy, because the memory of `gradient` may be used for the next one.
                    let copy = Self::zeros_dtype(gradient.shape.clone(), gradient.dtype())?;
                    found.insert(node.order, copy.add(gradient)?);
                }
                Ok(())
            })
        })?;
        Ok(orders
            .iter()
            .map(|order| found.get(order).map(Self::alias))
            .collect())
    }

    /// Runs through the graph from the result to the inputs, and calls `visit` for each node with
    /// its whole gradient. Nodes older than `oldest` are left out.
    fn pass_back(
        &self,
        gradient: Option<&Self>,
        retain_graph: bool,
        oldest: u64,
        mut visit: impl FnMut(&Arc<Node>, &Self) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        let Some(root) = self.node.clone().filter(|_| self.requires_grad()) else {
            return Err(TensorError(
                "element 0 of tensors does not require grad and does not have a grad_fn".into(),
            ));
        };
        let gradient = match gradient {
            Some(gradient) if gradient.shape != self.shape => {
                return Err(TensorError(format!(
                    "Mismatch in shape: grad_output[0] has a shape of {:?} and output[0] has a \
                     shape of {:?}.",
                    gradient.shape, self.shape
                )));
            }
            Some(gradient) => gradient.detach(),
            None if self.numel() == 1 => Self::ones_dtype(self.shape.clone(), self.dtype())?,
            None => {
                return Err(TensorError(
                    "grad can be implicitly created only for scalar outputs".into(),
                ));
            }
        };
        let mut pending = BTreeMap::from([(root.order, (root, gradient.to(self.dtype())?))]);
        while let Some((order, (node, gradient))) = pending.pop_last() {
            if order < oldest {
                break;
            }
            visit(&node, &gradient)?;
            if matches!(node.rule, Rule::Leaf(_)) || order == oldest {
                continue;
            }
            if let Rule::Slice(offset, strides) = &node.rule
                && let Some(input) = &node.inputs[0].node
                && let Some((_, whole)) = pending.get(&input.order)
                && add_part(whole, &gradient, *offset, strides)?
            {
                continue;
            }
            let gradients = node.input_gradients(gradient, retain_graph)?;
            for (edge, gradient) in node.inputs.iter().zip(gradients) {
                let (Some(input), Some(gradient)) = (&edge.node, gradient) else {
                    continue;
                };
                let gradient = sum_to(gradient, &edge.shape)?.to(edge.dtype)?;
                let total = match pending.remove(&input.order) {
                    Some((_, earlier)) => add_up(earlier, &gradient)?,
                    None => gradient,
                };
                pending.insert(input.order, (Arc::clone(input), total));
            }
        }
        Ok(())
    }

    /// Add the gradient of this one-element tensor to every leaf it was computed from.
    pub fn backward(&self) -> Result<(), TensorError> {
        self.backward_with(None, false)
    }

    /// `backward` from a tensor of any shape, weighted by `gradient`. `retain_graph` keeps
    /// the saved values, so that `backward` can run through the same graph again.
    ///
    /// If this fails, no leaf gradient has changed.
    pub fn backward_with(
        &self,
        gradient: Option<&Self>,
        retain_graph: bool,
    ) -> Result<(), TensorError> {
        no_grad(|| {
            let mut leaves = Vec::new();
            self.pass_back(gradient, retain_graph, 0, |node, gradient| {
                if matches!(node.rule, Rule::Leaf(_)) {
                    leaves.push((Arc::clone(node), gradient.alias()));
                }
                Ok(())
            })?;
            // Prepare every update before the first write, so that an error changes nothing.
            // The leaves are in creation order, so two threads cannot deadlock here.
            let mut updates = Vec::new();
            for (node, gradient) in &leaves {
                let Rule::Leaf(collected) = &node.rule else {
                    continue;
                };
                if !node.requires_grad.load(Ordering::Relaxed) {
                    continue;
                }
                let collected = lock(collected);
                let total = match &*collected {
                    Some(earlier) if earlier.shape != gradient.shape => {
                        return Err(TensorError(format!(
                            "a gradient of shape {:?} cannot be added to one of shape {:?}",
                            gradient.shape, earlier.shape
                        )));
                    }
                    // Added in place below, where nothing can fail any more.
                    Some(earlier) if earlier.owns_all(gradient.dtype()) => {
                        gradient.easy_to_add()?
                    }
                    Some(earlier) => earlier.add(gradient)?,
                    None => gradient.snapshot()?,
                };
                updates.push((collected, total));
            }
            for (mut collected, total) in updates {
                match &*collected {
                    // Write into the tensor that `grad` returned before, as PyTorch does.
                    Some(earlier) if earlier.owns_all(total.dtype()) => {
                        earlier.add_in_place(&total)?;
                    }
                    Some(earlier) => earlier.overwrite(total)?,
                    None => *collected = Some(total),
                }
            }
            Ok(())
        })
    }
}
