//! Reverse-mode automatic differentiation.
//!
//! An operation on a tensor that requires gradients gives its result a `Node`, which holds
//! the inputs' nodes and what the derivative needs. `Tensor::backward` visits the nodes from
//! the newest to the oldest, so every node has its whole gradient before it passes it on.

use crate::attention::Attention;
use crate::backend::{Activation, Regions, Resizing, Storage, UnaryOp, Windows};
use crate::fused::{self, Places};
use crate::{Comparison, Complex, DType, IndexTarget, Tensor, TensorError, TensorIndex, layout};
use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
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
    with_grad(false, body)
}

/// Run `body` with the recording of operations switched on or off.
fn with_grad<R>(enabled: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_grad_enabled(self.0);
        }
    }
    let _restore = Restore(set_grad_enabled(enabled));
    body()
}

/// Whether this thread records operations. While `backward` runs, this is only so for gradients
/// that can be differentiated again.
pub(crate) fn recording() -> bool {
    GRAD_ENABLED.get()
}

/// The values that a derivative needs, until `backward` uses them up.
pub(crate) type Saved = Mutex<Option<[Option<Kept>; 2]>>;

/// A value that a derivative needs.
pub(crate) enum Kept {
    Tensor(Tensor),
    /// What `saved_tensors_hooks` keeps in its place, as the function that brings it back.
    #[cfg(feature = "python")]
    Packed(Unpack),
}

#[cfg(feature = "python")]
pub(crate) type Unpack = Arc<dyn Fn() -> Result<Tensor, TensorError> + Send + Sync>;

/// Decides what is kept in the place of a value.
#[cfg(feature = "python")]
pub(crate) type Pack = Arc<dyn Fn(Tensor) -> Result<Kept, TensorError> + Send + Sync>;

#[cfg(feature = "python")]
thread_local! {
    static PACK: std::cell::RefCell<Option<Pack>> = const { std::cell::RefCell::new(None) };
}

/// Set what happens to the values that this thread saves from now on.
#[cfg(feature = "python")]
pub(crate) fn set_pack(pack: Option<Pack>) {
    PACK.set(pack);
}

impl Tensor {
    /// What to keep of a value that a derivative needs.
    pub(crate) fn kept(self) -> Result<Kept, TensorError> {
        Kept::new(self)
    }
}

impl Kept {
    pub(crate) fn new(value: Tensor) -> Result<Self, TensorError> {
        #[cfg(feature = "python")]
        if let Some(pack) = PACK.with_borrow(Clone::clone) {
            return pack(value);
        }
        Ok(Self::Tensor(value))
    }

    fn again(&self) -> Self {
        match self {
            Self::Tensor(value) => Self::Tensor(value.alias()),
            #[cfg(feature = "python")]
            Self::Packed(unpack) => Self::Packed(Arc::clone(unpack)),
        }
    }

    pub(crate) fn value(self) -> Result<Tensor, TensorError> {
        match self {
            Self::Tensor(value) => Ok(value),
            #[cfg(feature = "python")]
            Self::Packed(unpack) => unpack(),
        }
    }
}

/// Turns the gradient of a result into those of its inputs.
#[cfg(feature = "python")]
pub(crate) type Function =
    Arc<dyn Fn(&Tensor) -> Result<Vec<Option<Tensor>>, TensorError> + Send + Sync>;

/// Turns the gradients of several results into those of the inputs. None stands for a result
/// that has none. The bool says whether this can be asked again.
#[cfg(feature = "python")]
pub(crate) type Joint = Arc<
    dyn Fn(Vec<Option<Tensor>>, bool) -> Result<Vec<Option<Tensor>>, TensorError> + Send + Sync,
>;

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
    Conj,
    /// The derivatives of the functions that have none in the sense of complex analysis. The
    /// gradient of a complex number is that of its real part plus i times that of the other.
    Size(Saved),
    Sgn(Saved),
    Angle(Saved),
    /// The real parts (0) or the imaginary parts (1).
    RealPart(usize),
    AsReal,
    AsComplex,
    /// `Tensor::fft`, `rfft` and `irfft`, where `len` counts the real numbers.
    Fourier {
        dim: usize,
        inverse: bool,
        scale: f64,
    },
    RealFourier {
        dim: usize,
        len: usize,
        scale: f64,
    },
    HalfFourier {
        dim: usize,
        len: usize,
        scale: f64,
    },
    /// A complex number from its two parts.
    Parts,
    /// Saves the input for `abs`, `square` and `log`, otherwise the result.
    Unary(UnaryOp, Saved),
    /// `leaky_relu` with this slope, saving the input.
    LeakyRelu(f64, Saved),
    /// An activation, saving its slope at each element, and its input.
    Slope(Activation, Saved),
    /// `1 / input`, saving the result.
    Reciprocal(Saved),
    /// `softmax`, or `log_softmax` if `log`.
    Softmax {
        dim: isize,
        log: bool,
        result: Saved,
    },
    /// `layer_norm` over rows of this length, with its `eps`, saving the result and the scale of
    /// each row.
    Normalize(usize, f64, Saved),
    /// `group_norm` with its weight and bias, over rows of the first length, where each channel has
    /// the second one, and with its `eps`. Saves the input and the weight, and the statistics of
    /// each row.
    ScaledChannels((usize, usize), f64, Box<[Saved; 3]>),
    /// `gru_step`, saving its inputs and its gates.
    GruStep(Box<[Saved; 2]>),
    /// `gather`: the element of a contiguous input that each result element comes from.
    Gather(Mutex<Option<Arc<Places>>>),
    /// `take_rows`: the row of the input that each row of the result comes from.
    Rows(Mutex<Option<Arc<Vec<usize>>>>),
    /// The input shape with every summed dimension as size 1.
    Sum(Vec<usize>),
    /// `cumsum` along this dimension, or from the end if true.
    Cumsum(usize, bool),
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
    /// A formula in Python, and its name.
    #[cfg(feature = "python")]
    Function(String, Mutex<Option<Function>>),
    /// A function of the user, with one gradient for each of its results, its name, and how many
    /// results it has.
    #[cfg(feature = "python")]
    Joint(String, Joint, usize),
    /// The result with this number of a `Joint`, its only input.
    #[cfg(feature = "python")]
    Part(usize),
    /// The function with this name has no derivative, which only matters for `backward`.
    Missing(String),
    /// The first input, whose values are constant for small changes of the second one.
    Flat,
    /// The input itself, for a function whose slope is constant in parts: the derivative of its
    /// gradient is 0, and not missing.
    #[cfg(feature = "python")]
    Bent,
    /// Cutting images into patches for `conv2d`.
    Windows(Windows),
    /// Adding up patches to images for `conv_transpose2d`.
    Patches(Windows),
    /// `interpolate2d`, or if true its derivative, which adds the pixels up.
    Resize(Arc<Resizing>, bool),
    /// Average pooling, or if true its derivative.
    Averages(Arc<Regions>, bool),
    /// `input[index] = value`: the elements that come from the value.
    Assign(Region),
    /// Index tensors: the position of each result element in a contiguous input.
    Elements(Mutex<Option<Arc<Vec<usize>>>>),
    /// `sum_rows`: the row of the result that each row of the input is added to.
    SumRows(Mutex<Option<Arc<Vec<usize>>>>),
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
pub(crate) enum Region {
    View {
        offset: usize,
        shape: Vec<usize>,
        strides: Vec<usize>,
    },
    #[cfg(feature = "python")]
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

    pub(crate) fn sum_rows(rows: Vec<usize>) -> Self {
        Self::SumRows(Mutex::new(Some(Arc::new(rows))))
    }

    pub(crate) fn accumulate(offsets: Vec<usize>) -> Self {
        Self::Accumulate(Mutex::new(Some(Arc::new(offsets))))
    }

    pub(crate) fn gather(places: Places) -> Self {
        Self::Gather(Mutex::new(Some(Arc::new(places))))
    }

    pub(crate) fn elements(offsets: Vec<usize>) -> Self {
        Self::Elements(Mutex::new(Some(Arc::new(offsets))))
    }
}

pub(crate) struct Edge {
    /// None if the input does not require gradients.
    pub(crate) node: Option<Arc<Node>>,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
}

/// When a function runs that the user added to a node.
#[cfg(feature = "python")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Moment {
    /// Once the whole gradient of the tensor is known. Its answer takes the place of the gradient.
    Tensor,
    /// The same, but only if the gradient is passed on.
    Before,
    /// Gets the gradients of the inputs, which its answer can replace, and those of the results.
    After,
    /// When a leaf has added the gradient to its own.
    Collected,
}

/// Gets the gradients that `Moment` describes. None leaves them as they are.
#[cfg(feature = "python")]
pub(crate) type Hook = Arc<
    dyn Fn(&[Option<Tensor>], &[Option<Tensor>]) -> Result<Option<Vec<Option<Tensor>>>, TensorError>
        + Send
        + Sync,
>;

/// What the user added to a node.
#[cfg(feature = "python")]
#[derive(Default)]
pub(crate) struct Extra {
    pub(crate) hooks: Vec<(u64, Moment, Hook)>,
    /// `retain_grad`: the gradient so far.
    pub(crate) retained: Option<Option<Tensor>>,
    /// Gives the object that Python shows for this node, and its `metadata`.
    pub(crate) object: Option<pyo3::Py<pyo3::PyAny>>,
    pub(crate) metadata: Option<pyo3::Py<pyo3::PyAny>>,
    /// The lines of Python that recorded the operation, for `detect_anomaly`.
    pub(crate) trace: Option<String>,
    /// Finds the tensor of a leaf again, if it still exists.
    pub(crate) leaf: Option<Box<dyn Fn() -> Option<Tensor> + Send>>,
}

pub(crate) struct Node {
    /// Creation order. A result is always newer than its inputs.
    pub(crate) order: u64,
    /// Only a leaf can turn this off.
    requires_grad: AtomicBool,
    pub(crate) rule: Rule,
    pub(crate) inputs: Vec<Edge>,
    /// Most nodes never have one.
    #[cfg(feature = "python")]
    extra: std::sync::OnceLock<Box<Mutex<Extra>>>,
}

impl Node {
    #[cfg(feature = "python")]
    pub(crate) fn requires_grad(&self) -> bool {
        self.requires_grad.load(Ordering::Relaxed)
    }

    #[cfg(feature = "python")]
    pub(crate) fn extra(&self) -> &Mutex<Extra> {
        self.extra.get_or_init(Box::default)
    }

    pub(crate) fn new(rule: Rule, inputs: Vec<Edge>) -> Arc<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Arc::new(Self {
            order: NEXT.fetch_add(1, Ordering::Relaxed),
            requires_grad: AtomicBool::new(true),
            rule,
            inputs,
            #[cfg(feature = "python")]
            extra: std::sync::OnceLock::new(),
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

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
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
        let value = other.requires_grad().then(|| tensor.snapshot()?.kept());
        value.transpose()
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
        let value = other.requires_grad().then(|| snapshot()?.kept());
        value.transpose()
    };
    Ok(Mutex::new(Some([save(left, right)?, save(right, left)?])))
}

/// Save the operands of `left / right`: the divisor is always needed.
pub(crate) fn saved_quotient(left: &Tensor, right: &Tensor) -> Result<Saved, TensorError> {
    let left = right.requires_grad().then(|| left.snapshot()?.kept());
    Ok(Mutex::new(Some([
        left.transpose()?,
        Some(right.snapshot()?.kept()?),
    ])))
}

/// Keep two values that no later write can change.
pub(crate) fn keep([first, second]: [Tensor; 2]) -> Result<Saved, TensorError> {
    let values = [Some(first.kept()?), Some(second.kept()?)];
    Ok(Mutex::new(Some(values)))
}

/// Keep the slope of a function, which nothing else can change, and its input.
pub(crate) fn save_slope(slope: Option<Tensor>, input: &Tensor) -> Result<Saved, TensorError> {
    let slope = slope.map(Tensor::kept).transpose()?;
    Ok(Mutex::new(Some([slope, Some(input.snapshot()?.kept()?)])))
}

/// Save the one value that a derivative needs.
pub(crate) fn save(tensor: &Tensor) -> Result<Saved, TensorError> {
    Ok(Mutex::new(Some([Some(tensor.snapshot()?.kept()?), None])))
}

/// Save the input and the result of a reduction.
pub(crate) fn save_with_result(input: &Tensor, result: &Tensor) -> Result<Saved, TensorError> {
    Ok(Mutex::new(Some([
        Some(input.snapshot()?.kept()?),
        Some(result.snapshot()?.kept()?),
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
    if tracks(&[&gradient]) {
        return gradient.mul(&Tensor::ones_dtype(input.shape.clone(), input.dtype)?);
    }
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
pub(crate) fn sum_to(gradient: Tensor, shape: &[usize]) -> Result<Tensor, TensorError> {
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
        && !tracks(&[gradient, other])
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

pub(crate) fn with_shape(tensor: &Tensor, shape: &[usize]) -> Result<Tensor, TensorError> {
    tensor.reshape(&shape.iter().map(|&size| size as isize).collect::<Vec<_>>())
}

/// The gradients of `left @ right`, with 1-D operands treated as a row and a column.
pub(crate) fn matmul_gradients(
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
                && !tracks(&[&gradient, &right])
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

pub(crate) fn one(value: Option<Tensor>) -> Result<Tensor, TensorError> {
    value.ok_or_else(|| TensorError("internal error: a saved value is missing".into()))
}

/// Take the values saved for a derivative, or use `keep` to leave them for the next time.
pub(crate) fn take_saved<T>(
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
             tensors after they have already been freed). Saved intermediate values of the graph \
             are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if \
             you need to backward through the graph a second time or if you need to access saved \
             tensors after calling backward."
                .into(),
        )
    })
}

/// The values of `saved`, which are only kept with `retain_graph`.
pub(crate) fn take(saved: &Saved, retain_graph: bool) -> Result<[Option<Tensor>; 2], TensorError> {
    let again = |values: &[Option<Kept>; 2]| values.each_ref().map(|x| x.as_ref().map(Kept::again));
    let [first, second] = take_saved(saved, retain_graph, again)?;
    Ok([
        first.map(Kept::value).transpose()?,
        second.map(Kept::value).transpose()?,
    ])
}

impl Node {
    /// A saved input again, as the result of the operations that gave it.
    pub(crate) fn linked(&self, input: usize, value: Tensor) -> Tensor {
        Tensor {
            node: self.inputs[input].node.clone(),
            ..value
        }
    }

    /// The saved result again, as the result of this node.
    pub(crate) fn own(self: &Arc<Self>, value: Tensor) -> Tensor {
        Tensor {
            node: Some(Arc::clone(self)),
            ..value
        }
    }

    /// The gradient of every input, before it is reduced to the input's shape and dtype. While
    /// operations are recorded, it can be differentiated again.
    fn input_gradients(
        self: &Arc<Self>,
        gradient: Tensor,
        retain_graph: bool,
    ) -> Result<Vec<Option<Tensor>>, TensorError> {
        // These rules multiply by a derivative. For complex numbers, the gradient is a product with
        // the mirrored derivative, which is the mirrored product with the mirrored gradient. While
        // a graph is recorded, the last two come from the rules of their steps, which do that already.
        let multiplies = matches!(
            self.rule,
            Rule::Mul(_)
                | Rule::Div(_)
                | Rule::Pow(_)
                | Rule::Matmul(_)
                | Rule::Unary(..)
                | Rule::Reciprocal(_)
                | Rule::Softmax { .. }
        ) || matches!(self.rule, Rule::Product(..) | Rule::Convolution(..))
            && !recording();
        if !multiplies || !gradient.dtype().is_complex() {
            return self.rule_gradients(gradient, retain_graph);
        }
        let gradients = self.rule_gradients(gradient.conj()?, retain_graph)?;
        let mirrored = |gradient: Option<Tensor>| gradient.map(|x| x.conj()).transpose();
        gradients.into_iter().map(mirrored).collect()
    }

    fn rule_gradients(
        self: &Arc<Self>,
        gradient: Tensor,
        retain_graph: bool,
    ) -> Result<Vec<Option<Tensor>>, TensorError> {
        let recording = recording();
        // Only `Embedding` and a few others make sparse gradients, which go to a leaf as they are.
        let gradient = match gradient.is_sparse() {
            true => gradient.to_dense()?,
            false => gradient,
        };
        // The rules below only combine recorded operations if these values are linked.
        let take = |saved: &Saved| take(saved, retain_graph);
        let take_inputs = |saved: &Saved| {
            let [left, right] = take(saved)?;
            Ok::<_, TensorError>(match recording {
                true => [
                    left.map(|left| self.linked(0, left)),
                    right.map(|right| self.linked(1, right)),
                ],
                false => [left, right],
            })
        };
        let take_result = |saved: &Saved| {
            let [result, _] = take(saved)?;
            let result = one(result)?;
            Ok::<_, TensorError>(if recording { self.own(result) } else { result })
        };
        // These rules can use one number for all elements, see `expand`. Others may read the
        // gradient several times.
        let gradient = match &self.rule {
            Rule::Copy | Rule::Add | Rule::Sub | Rule::Neg => gradient,
            Rule::Mul(_) | Rule::Slope(..) | Rule::Unary(..) | Rule::LeakyRelu(..) => gradient,
            _ if gradient.is_contiguous() => gradient,
            _ => gradient.contiguous()?,
        };
        if recording && let Some(gradients) = self.recorded_gradients(&gradient, retain_graph)? {
            return Ok(gradients);
        }
        Ok(match &self.rule {
            Rule::Leaf(_) => Vec::new(),
            Rule::Copy => vec![Some(gradient)],
            #[cfg(feature = "python")]
            Rule::Bent if recording => {
                let input = self.linked(0, gradient.detach());
                vec![Some(crate::higher::flat(gradient, &input)?)]
            }
            #[cfg(feature = "python")]
            Rule::Bent => vec![Some(gradient)],
            Rule::Add => vec![Some(gradient.alias()), Some(gradient)],
            Rule::Sub => {
                let negated = self.inputs[1].node.is_some().then(|| gradient.neg());
                vec![Some(gradient), negated.transpose()?]
            }
            Rule::Mul(saved) => {
                let [left, right] = take_inputs(saved)?;
                let part = |other: Option<Tensor>, edge: &Edge| {
                    let part = other.map(|other| product_to(&gradient, &other, edge));
                    part.transpose()
                };
                vec![part(right, &self.inputs[0])?, part(left, &self.inputs[1])?]
            }
            Rule::Matmul(saved) => matmul_gradients(&gradient, &self.inputs, take_inputs(saved)?)?,
            Rule::Attention(sizes, saved) => {
                let [first, second] = &**saved;
                let ([query, key], [value, shares]) = (take(first)?, take(second)?);
                let saved = [one(query)?, one(key)?, one(value)?, one(shares)?];
                sizes.input_gradients(&gradient, saved)?.map(Some).into()
            }
            Rule::Div(saved) => {
                let [left, right] = take_inputs(saved)?;
                let right = one(right)?;
                let for_left = self.inputs[0].node.is_some().then(|| gradient.div(&right));
                let for_right =
                    left.map(|left| gradient.neg()?.mul(&left.div(&right)?.div(&right)?));
                vec![for_left.transpose()?, for_right.transpose()?]
            }
            Rule::Pow(saved) => {
                let [left, right] = take_inputs(saved)?;
                let (left, right) = (one(left)?, one(right)?);
                let zero = Tensor::zeros_dtype(Vec::new(), gradient.dtype())?;
                let for_left = || {
                    // Also where the power is infinite.
                    let constant = right.compare_scalar(0i64, Comparison::Eq)?;
                    // Without an infinity, the next derivative is not nan.
                    let power = match recording && self.inputs[1].node.is_none() {
                        true => right.masked_fill(&constant, 1i64)?,
                        false => right.alias(),
                    };
                    let slope = right.mul(&left.pow(&power.sub_scalar(1i64)?)?)?;
                    Tensor::where_cond(&constant, &zero, &gradient.mul(&slope)?)
                };
                let for_right = || {
                    let slope = left.pow(&right)?.mul(&left.to(gradient.dtype())?.log()?)?;
                    let constant = left
                        .compare_scalar(0i64, Comparison::Eq)?
                        .bitwise_and(&right.real()?.compare_scalar(0i64, Comparison::Ge)?)?;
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
            Rule::Function(_, function) => {
                let gradients = take_saved(function, retain_graph, Arc::clone)?(&gradient)?;
                if gradients.len() != self.inputs.len() {
                    return Err(TensorError(
                        "internal error: a formula has the wrong size".into(),
                    ));
                }
                gradients
            }
            #[cfg(feature = "python")]
            Rule::Joint(..) | Rule::Part(_) => {
                return Err(TensorError(
                    "internal error: `pass_back` handles these nodes".into(),
                ));
            }
            Rule::Flat => {
                let input = &self.inputs[1];
                let zeros = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                vec![Some(gradient), Some(zeros)]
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
            Rule::Normalize(len, _, saved) => {
                let [output, scales] = take(saved)?;
                let scales = one(scales)?.dense()?;
                vec![Some(combine(
                    &gradient,
                    &one(output)?,
                    |gradient, output| gradient.normalize_rows_gradient(output, &scales, *len),
                )?)]
            }
            Rule::ScaledChannels(sizes, _, saved) => {
                fused::scaled_channels_gradients(&gradient, saved, *sizes, retain_graph)?
            }
            Rule::GruStep(saved) => fused::gru_gradients(&gradient, saved, retain_graph)?,
            Rule::Gather(places) => {
                let places = take_saved(places, retain_graph, Arc::clone)?;
                let input = &self.inputs[0];
                let (len, strides) = layout(&input.shape)?;
                vec![Some(Tensor {
                    storage: gradient.dense()?.add_places(&places, len)?.into(),
                    offset: 0,
                    node: None,
                    shape: input.shape.clone(),
                    strides,
                })]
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
            Rule::Resize(resizing, back) => {
                let input = &self.inputs[0];
                let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                let gradient = gradient.dense()?;
                result.storage = match back {
                    true => gradient.resize(resizing)?.into(),
                    false => gradient.resize_gradient(resizing)?.into(),
                };
                vec![Some(result)]
            }
            Rule::Averages(regions, back) => {
                let input = &self.inputs[0];
                let mut result = Tensor::zeros_dtype(input.shape.clone(), input.dtype)?;
                if gradient.numel() > 0 {
                    let gradient = gradient.dense()?;
                    result.storage = match back {
                        true => gradient.average_regions(regions)?.into(),
                        false => gradient.average_regions_gradient(regions)?.into(),
                    };
                }
                vec![Some(result)]
            }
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
                    #[cfg(feature = "python")]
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
            Rule::SumRows(rows) => {
                let rows = take_saved(rows, retain_graph, Arc::clone)?;
                let count = [rows.len()];
                vec![Some(gradient.take_rows(rows.to_vec(), &count)?)]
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
            Rule::Conj => vec![Some(gradient.conj()?)],
            Rule::Size(saved) => {
                let [input, _] = take_inputs(saved)?;
                vec![Some(one(input)?.sgn()?.mul(&gradient)?)]
            }
            Rule::Sgn(saved) => {
                // Only the part of the gradient along the circle counts.
                let [input, _] = take_inputs(saved)?;
                let input = one(input)?;
                let zero = input.compare_scalar(0i64, Comparison::Eq)?;
                let direction = input.sgn()?;
                let along = gradient.mul(&direction.conj()?)?.imag()?;
                let turned = direction.mul_scalar(Complex::new(0.0, 1.0))?;
                let size = input.masked_fill(&zero, 1i64)?.abs()?;
                vec![Some(turned.mul(&along.div(&size)?)?)]
            }
            Rule::Angle(saved) => {
                let [input, _] = take_inputs(saved)?;
                let input = one(input)?;
                let zero = input.compare_scalar(0i64, Comparison::Eq)?;
                let input = input.masked_fill(&zero, 1i64)?.conj()?;
                let slope = input.rdiv_scalar(Complex::new(0.0, 1.0))?;
                vec![Some(slope.mul(&gradient)?.masked_fill(&zero, 0i64)?)]
            }
            Rule::RealPart(0) => vec![Some(gradient.to(self.inputs[0].dtype)?)],
            Rule::RealPart(_) => vec![Some(
                gradient
                    .to(self.inputs[0].dtype)?
                    .mul_scalar(Complex::new(0.0, 1.0))?,
            )],
            Rule::AsReal => vec![Some(gradient.contiguous()?.view_as_complex()?)],
            Rule::AsComplex => vec![Some(gradient.view_as_real()?)],
            Rule::Fourier {
                dim,
                inverse,
                scale,
            } => vec![Some(gradient.fft(*dim as isize, !inverse, *scale)?)],
            Rule::RealFourier { dim, len, scale } => {
                vec![Some(gradient.rfft_gradient(*dim, *len, *scale)?)]
            }
            Rule::HalfFourier { dim, len, scale } => {
                vec![Some(gradient.irfft_gradient(*dim, *len, *scale)?)]
            }
            Rule::Parts => vec![Some(gradient.real()?), Some(gradient.imag()?)],
            Rule::Slope(_, saved) => {
                let [slope, _] = take(saved)?;
                vec![Some(gradient.mul(&one(slope)?)?)]
            }
            Rule::Unary(operation, saved) => {
                let [value, _] = take(saved)?;
                let value = one(value)?;
                if value.dtype().is_complex() {
                    return Ok(vec![Some(
                        gradient.mul(&crate::higher::slope(*operation, &value)?)?,
                    )]);
                }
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
                let result = take_result(result)?;
                vec![Some(if *dim + 1 == result.ndim() as isize && !recording {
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
                let result = take_result(saved)?;
                vec![Some(gradient.neg()?.mul(&result.mul(&result)?)?)]
            }
            Rule::Cumsum(dim, back) => vec![Some(gradient.cumsum_along(*dim, !back)?)],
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
        if let Some(parts) = self.storage.parts() {
            return lock(parts).values.requires_grad();
        }
        self.node
            .as_ref()
            .is_some_and(|node| node.requires_grad.load(Ordering::Relaxed))
    }

    /// Whether the tensor was created by the user rather than by a recorded operation.
    pub fn is_leaf(&self) -> bool {
        if let Some(parts) = self.storage.parts() {
            return lock(parts).values.is_leaf();
        }
        self.node
            .as_ref()
            .is_none_or(|node| matches!(node.rule, Rule::Leaf(_)))
    }

    /// Start or stop recording operations on this tensor, like `torch.Tensor.requires_grad_`.
    pub fn set_requires_grad(&mut self, requires_grad: bool) -> Result<(), TensorError> {
        if let Some(parts) = self.storage.parts() {
            return lock(parts).values.set_requires_grad(requires_grad);
        }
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
        if requires_grad && crate::category(self.dtype()) < 2 {
            return Err(TensorError(
                "only Tensors of floating point and complex dtype can require gradients".into(),
            ));
        }
        match &self.node {
            Some(node) => node.requires_grad.store(requires_grad, Ordering::Relaxed),
            None if requires_grad => {
                let node = Node::new(Rule::Leaf(Mutex::new(None)), Vec::new());
                #[cfg(feature = "python")]
                {
                    node.belongs_to(self);
                }
                self.node = Some(node);
            }
            None => {}
        }
        Ok(())
    }

    /// The gradient that `backward` collected in this leaf. It shares the leaf's memory of
    /// it, so later `backward` calls and writes are visible.
    pub fn grad(&self) -> Option<Self> {
        if let Some(parts) = self.parts() {
            let gradient = parts.values.grad()?;
            return self.gradient_from(&parts, gradient).ok();
        }
        let node = self.node.as_ref()?;
        match &node.rule {
            Rule::Leaf(gradient) => lock(gradient).as_ref().map(Self::alias),
            #[cfg(feature = "python")]
            _ => {
                let extra = lock(node.extra());
                extra.retained.as_ref()?.as_ref().map(Self::alias)
            }
            #[cfg(not(feature = "python"))]
            _ => None,
        }
    }

    /// Forget the collected gradient, like `t.grad = None`.
    pub fn clear_grad(&self) {
        if let Some(parts) = self.parts() {
            return parts.values.clear_grad();
        }
        let Some(node) = &self.node else {
            return;
        };
        // It goes after the lock, because it may run code of the user.
        let earlier = match &node.rule {
            Rule::Leaf(gradient) => lock(gradient).take(),
            #[cfg(feature = "python")]
            _ => lock(node.extra()).retained.as_mut().and_then(Option::take),
            #[cfg(not(feature = "python"))]
            _ => None,
        };
        drop(earlier);
    }

    /// Replace the collected gradient of a leaf that requires gradients.
    pub fn keep_grad(&self, gradient: Self) -> Result<(), TensorError> {
        let keeps = |node: &&Arc<Node>| match node.rule {
            Rule::Leaf(_) => true,
            #[cfg(feature = "python")]
            _ => lock(node.extra()).retained.is_some(),
            #[cfg(not(feature = "python"))]
            _ => false,
        };
        let Some(node) = self.node.as_ref().filter(keeps) else {
            return Err(TensorError(
                "only a leaf that requires gradients can keep one, or a result after retain_grad"
                    .into(),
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
        let earlier = match &node.rule {
            Rule::Leaf(kept) => lock(kept).replace(gradient),
            #[cfg(feature = "python")]
            _ => lock(node.extra())
                .retained
                .replace(Some(gradient))
                .flatten(),
            #[cfg(not(feature = "python"))]
            _ => None,
        };
        drop(earlier);
        Ok(())
    }

    /// The same data without gradient recording; writes are visible in both tensors.
    pub fn detach(&self) -> Self {
        if let Some(Ok(result)) = self.with_values(|values| Ok(values.detach())) {
            return result;
        }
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
            let node = Node::new(rule(&self)?, edges);
            #[cfg(feature = "python")]
            node.trace();
            self.node = Some(node);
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
        Self::gradients_of(&[(self, gradient)], inputs, retain_graph, false)
    }

    /// `gradients` that can be differentiated again, for gradients of gradients. The graph stays.
    pub fn gradients_with_graph(
        &self,
        inputs: &[&Self],
        gradient: Option<&Self>,
    ) -> Result<Vec<Option<Self>>, TensorError> {
        Self::gradients_of(&[(self, gradient)], inputs, true, true)
    }

    /// The gradients of the sum of all `roots`, each weighted by its gradient.
    pub(crate) fn gradients_of(
        roots: &[(&Self, Option<&Self>)],
        inputs: &[&Self],
        retain_graph: bool,
        create_graph: bool,
    ) -> Result<Vec<Option<Self>>, TensorError> {
        let orders = wanted(inputs)?;
        let mut found = BTreeMap::new();
        with_grad(create_graph, || {
            let roots = starts(roots, create_graph)?;
            let path = Path::to(&roots, &orders);
            pass_back(roots, retain_graph, Some(&path), |node, gradient| {
                if orders.contains(&node.order) {
                    let gradient = if create_graph {
                        gradient.alias()
                    } else {
                        // A copy, because the memory of `gradient` may be used for the next one.
                        gradient.detach().clone()
                    };
                    found.insert(node.order, gradient);
                }
                Ok(())
            })
        })?;
        Ok(orders
            .iter()
            .map(|order| found.get(order).map(Self::alias))
            .collect())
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
        Self::backward_of(&[(self, gradient)], None, retain_graph, false)
    }

    /// `backward` for the sum of all `roots`, each weighted by its gradient. Only the leaves in
    /// `inputs` collect a gradient if these are given.
    pub(crate) fn backward_of(
        roots: &[(&Self, Option<&Self>)],
        inputs: Option<&[&Self]>,
        retain_graph: bool,
        create_graph: bool,
    ) -> Result<(), TensorError> {
        let orders = inputs.map(wanted).transpose()?;
        let leaves = with_grad(create_graph, || {
            let roots = starts(roots, create_graph)?;
            let path = orders.as_ref().map(|orders| Path::to(&roots, orders));
            let mut leaves = Vec::new();
            pass_back(roots, retain_graph, path.as_ref(), |node, gradient| {
                if matches!(node.rule, Rule::Leaf(_)) {
                    #[cfg(feature = "python")]
                    if node.has_hooks() {
                        let changed = node.before(vec![Some(gradient.alias())])?;
                        leaves.extend(changed.into_iter().flatten().map(|x| (Arc::clone(node), x)));
                        return Ok(());
                    }
                    leaves.push((Arc::clone(node), gradient.alias()));
                }
                Ok(())
            })?;
            if create_graph {
                collect_recorded(&leaves)?;
            } else {
                collect(&leaves)?;
            }
            Ok::<_, TensorError>(leaves)
        })?;
        #[cfg(feature = "python")]
        for (node, gradient) in &leaves {
            node.collected(gradient)?;
        }
        let _ = leaves;
        Ok(())
    }
}

/// The nodes of tensors whose gradients are asked for.
fn wanted(inputs: &[&Tensor]) -> Result<Vec<u64>, TensorError> {
    let order = |input: &&Tensor| match input.node.as_ref().filter(|_| input.requires_grad()) {
        Some(node) => Ok(node.order),
        None => Err(TensorError(
            "One of the differentiated Tensors does not require grad".into(),
        )),
    };
    inputs.iter().map(order).collect()
}

/// The nodes where `backward` starts, with their gradients.
fn starts(
    roots: &[(&Tensor, Option<&Tensor>)],
    create_graph: bool,
) -> Result<Vec<(Arc<Node>, Tensor)>, TensorError> {
    let start = |(index, &(root, gradient)): (usize, &(&Tensor, Option<&Tensor>))| {
        let Some(node) = root.node.clone().filter(|_| root.requires_grad()) else {
            return Err(TensorError(format!(
                "element {index} of tensors does not require grad and does not have a grad_fn"
            )));
        };
        let gradient = match gradient {
            Some(gradient) if gradient.shape != root.shape => {
                return Err(TensorError(format!(
                    "Mismatch in shape: grad_output[{index}] has a shape of {:?} and \
                     output[{index}] has a shape of {:?}.",
                    gradient.shape, root.shape
                )));
            }
            Some(gradient) if create_graph => gradient.alias(),
            Some(gradient) => gradient.detach(),
            None if root.numel() == 1 && root.dtype().is_complex() => {
                return Err(TensorError(format!(
                    "grad can be implicitly created only for real scalar outputs but got {}",
                    root.dtype()
                )));
            }
            None if root.numel() == 1 => Tensor::ones_dtype(root.shape.clone(), root.dtype())?,
            None => {
                return Err(TensorError(
                    "grad can be implicitly created only for scalar outputs".into(),
                ));
            }
        };
        if gradient.dtype().is_complex() != root.dtype().is_complex() {
            return Err(TensorError(format!(
                "For complex Tensors, both grad_output and output are required to have the same \
                 dtype. Mismatch in dtype: grad_output[{index}] has a dtype of {} and \
                 output[{index}] has a dtype of {}.",
                gradient.dtype(),
                root.dtype()
            )));
        }
        Ok((node, gradient.to(root.dtype())?))
    };
    roots.iter().enumerate().map(start).collect()
}

/// The part of a graph that leads to certain nodes.
struct Path {
    /// The nodes asked for.
    ends: HashSet<u64>,
    /// The nodes that have to pass their gradient on.
    between: HashSet<u64>,
}

impl Path {
    fn to(roots: &[(Arc<Node>, Tensor)], ends: &[u64]) -> Self {
        let ends: HashSet<u64> = ends.iter().copied().collect();
        let oldest = ends.iter().copied().min().unwrap_or(u64::MAX);
        let mut seen: BTreeMap<u64, &Node> = BTreeMap::new();
        let mut open: Vec<&Node> = roots.iter().map(|(node, _)| &**node).collect();
        while let Some(node) = open.pop() {
            // Everything that a node leads to is older.
            if node.order > oldest && seen.insert(node.order, node).is_none() {
                open.extend(node.inputs.iter().filter_map(|edge| edge.node.as_deref()));
            }
        }
        let mut between = HashSet::new();
        for (&order, node) in &seen {
            let mut inputs = node.inputs.iter().filter_map(|edge| edge.node.as_ref());
            if inputs.any(|input| ends.contains(&input.order) || between.contains(&input.order)) {
                between.insert(order);
            }
        }
        Self { ends, between }
    }

    fn contains(&self, node: &Node) -> bool {
        self.ends.contains(&node.order) || self.between.contains(&node.order)
    }
}

/// A node whose results all have their whole gradient once its turn comes.
struct Arrival {
    node: Arc<Node>,
    gradient: Option<Tensor>,
    /// Those of the second result and the next ones, which only a `Rule::Joint` has.
    others: Vec<Option<Tensor>>,
}

/// Adds the `gradient` of the result with the number `index` of a node.
fn arrive(
    pending: &mut BTreeMap<u64, Arrival>,
    node: &Arc<Node>,
    index: usize,
    gradient: Tensor,
) -> Result<(), TensorError> {
    let arrival = pending.entry(node.order).or_insert_with(|| Arrival {
        node: Arc::clone(node),
        gradient: None,
        others: Vec::new(),
    });
    let place = match index {
        0 => &mut arrival.gradient,
        _ => {
            if arrival.others.len() < index {
                arrival.others.resize_with(index, || None);
            }
            &mut arrival.others[index - 1]
        }
    };
    *place = Some(match place.take() {
        Some(earlier) if recording() || earlier.is_sparse() || gradient.is_sparse() => {
            earlier.joined(&gradient)?
        }
        Some(earlier) => add_up(earlier, &gradient)?,
        None => gradient,
    });
    Ok(())
}

/// Runs through the graph from the roots to the inputs, and calls `visit` for each node with its
/// whole gradient. With a `path`, other nodes are left out.
fn pass_back(
    roots: Vec<(Arc<Node>, Tensor)>,
    retain_graph: bool,
    path: Option<&Path>,
    mut visit: impl FnMut(&Arc<Node>, &Tensor) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    #[cfg(feature = "python")]
    let _run = Run::start(&roots, path);
    let mut pending = BTreeMap::new();
    for (node, gradient) in roots {
        arrive(&mut pending, &node, 0, gradient)?;
    }
    while let Some((order, arrival)) = pending.pop_last() {
        let node = arrival.node;
        let goes_on = path.is_none_or(|path| path.between.contains(&order));
        #[cfg(feature = "python")]
        if let Rule::Joint(name, function, count) = &node.rule {
            let mut gradients = vec![arrival.gradient];
            gradients.extend(arrival.others);
            gradients.resize_with(*count, || None);
            if goes_on {
                let has_hooks = node.has_hooks();
                if has_hooks {
                    gradients = node.before(gradients)?;
                }
                let kept = (has_hooks && node.has_after()).then(|| again(&gradients));
                let found = node.explained(|| function(gradients, retain_graph))?;
                if found.len() != node.inputs.len() {
                    return Err(TensorError(format!(
                        "function {name} returned an incorrect number of gradients (expected {}, \
                         got {})",
                        node.inputs.len(),
                        found.len()
                    )));
                }
                node.pass_on(found, kept, path, &mut pending)?;
            }
            continue;
        }
        let Some(gradient) = arrival.gradient else {
            continue;
        };
        #[cfg(feature = "python")]
        let has_hooks = node.has_hooks();
        #[cfg(feature = "python")]
        let gradient = match has_hooks {
            true => node.arrived(gradient)?,
            false => gradient,
        };
        visit(&node, &gradient)?;
        if matches!(node.rule, Rule::Leaf(_)) || !goes_on {
            continue;
        }
        #[cfg(feature = "python")]
        if let Rule::Part(index) = node.rule {
            if let Some(joint) = &node.inputs[0].node {
                arrive(&mut pending, joint, index, gradient)?;
            }
            continue;
        }
        #[cfg(feature = "python")]
        let (gradient, plain) = match has_hooks {
            false => (gradient, true),
            true => match node.before(vec![Some(gradient)])?.pop().flatten() {
                Some(gradient) => (gradient, !node.has_after()),
                None => continue,
            },
        };
        #[cfg(not(feature = "python"))]
        let plain = true;
        if let Rule::Slice(offset, strides) = &node.rule
            && plain
            && !recording()
            && let Some(input) = &node.inputs[0].node
            && let Some(whole) = pending.get(&input.order)
            && let Some(whole) = &whole.gradient
            && add_part(whole, &gradient, *offset, strides)?
        {
            continue;
        }
        let kept = (!plain).then(|| vec![Some(gradient.alias())]);
        #[cfg(feature = "python")]
        let gradients = node.explained(|| node.input_gradients(gradient, retain_graph))?;
        #[cfg(not(feature = "python"))]
        let gradients = node.input_gradients(gradient, retain_graph)?;
        node.pass_on(gradients, kept, path, &mut pending)?;
    }
    Ok(())
}

#[cfg(feature = "python")]
thread_local! {
    /// The calls of `backward` that are running in this thread, the innermost one last.
    static RUNS: std::cell::RefCell<Vec<Run>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// What a call of `backward` goes through.
#[cfg(feature = "python")]
struct Run {
    number: u64,
    roots: Vec<Arc<Node>>,
    /// The nodes on the way to the inputs that were asked for. None if all leaves collect.
    path: Option<HashSet<u64>>,
}

/// Takes the innermost run away when it ends, also with an error.
#[cfg(feature = "python")]
struct Running;

#[cfg(feature = "python")]
impl Drop for Running {
    fn drop(&mut self) {
        // The nodes can run code of the user when they go, which may start another run.
        let last = RUNS.with_borrow_mut(Vec::pop);
        drop(last);
    }
}

#[cfg(feature = "python")]
impl Run {
    fn start(roots: &[(Arc<Node>, Tensor)], path: Option<&Path>) -> Running {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let run = Self {
            number: NEXT.fetch_add(1, Ordering::Relaxed),
            roots: roots.iter().map(|(node, _)| Arc::clone(node)).collect(),
            path: path.map(|path| path.ends.union(&path.between).copied().collect()),
        };
        RUNS.with_borrow_mut(|runs| runs.push(run));
        Running
    }
}

/// The number of the running `backward`, and whether it collects the gradients of all leaves.
#[cfg(feature = "python")]
pub(crate) fn running() -> Option<(u64, bool)> {
    RUNS.with_borrow(|runs| runs.last().map(|run| (run.number, run.path.is_none())))
}

/// Which of these nodes the running `backward` goes through.
#[cfg(feature = "python")]
pub(crate) fn will_run(nodes: &[&Node]) -> Vec<bool> {
    RUNS.with_borrow(|runs| {
        let Some(run) = runs.last() else {
            return vec![false; nodes.len()];
        };
        let seen = reached(&run.roots, |_| false).0;
        let on_path = |order: &u64| run.path.as_ref().is_none_or(|path| path.contains(order));
        let runs = |node: &&Node| seen.contains(&node.order) && on_path(&node.order);
        nodes.iter().map(runs).collect()
    })
}

/// The nodes that `roots` were computed from, until `stop` holds for one of them, and whether that
/// happened.
#[cfg(feature = "python")]
pub(crate) fn reached(roots: &[Arc<Node>], stop: impl Fn(&Node) -> bool) -> (HashSet<u64>, bool) {
    let mut seen = HashSet::new();
    let mut open: Vec<&Node> = roots.iter().map(|node| &**node).collect();
    while let Some(node) = open.pop() {
        if seen.insert(node.order) {
            if stop(node) {
                return (seen, true);
            }
            open.extend(node.inputs.iter().filter_map(|edge| edge.node.as_deref()));
        }
    }
    (seen, false)
}

/// The same gradients again.
#[cfg(feature = "python")]
fn again(gradients: &[Option<Tensor>]) -> Vec<Option<Tensor>> {
    let alias = |gradient: &Option<Tensor>| gradient.as_ref().map(Tensor::alias);
    gradients.iter().map(alias).collect()
}

impl Node {
    /// Gives the inputs their gradients. `results` are those of the results, if a function that
    /// the user added wants to see both.
    fn pass_on(
        &self,
        gradients: Vec<Option<Tensor>>,
        results: Option<Vec<Option<Tensor>>>,
        path: Option<&Path>,
        pending: &mut BTreeMap<u64, Arrival>,
    ) -> Result<(), TensorError> {
        let fit = |(edge, gradient): (&Edge, Option<Tensor>)| match (&edge.node, gradient) {
            (Some(_), Some(gradient)) => {
                let gradient = sum_to(gradient, &edge.shape)?;
                let gradient = match edge.dtype.is_complex() {
                    true => gradient,
                    // A change of the imaginary part is impossible.
                    false if gradient.dtype().is_complex() => gradient.real()?.clone(),
                    false => gradient,
                };
                let gradient = gradient.to(edge.dtype)?;
                Ok(Some(gradient))
            }
            _ => Ok(None),
        };
        let gradients = self.inputs.iter().zip(gradients).map(fit);
        #[cfg(not(feature = "python"))]
        let _ = results;
        #[cfg(feature = "python")]
        if let Some(results) = results {
            let gradients = gradients.collect::<Result<Vec<_>, TensorError>>()?;
            let gradients = self.after(gradients, &results)?;
            return self.send(gradients.into_iter().map(Ok), path, pending);
        }
        self.send(gradients, path, pending)
    }

    fn send(
        &self,
        gradients: impl Iterator<Item = Result<Option<Tensor>, TensorError>>,
        path: Option<&Path>,
        pending: &mut BTreeMap<u64, Arrival>,
    ) -> Result<(), TensorError> {
        for (edge, gradient) in self.inputs.iter().zip(gradients) {
            if let (Some(input), Some(gradient)) = (&edge.node, gradient?)
                && path.is_none_or(|path| path.contains(input))
            {
                arrive(pending, input, 0, gradient)?;
            }
        }
        Ok(())
    }
}

/// Adds to the gradients of the leaves with operations that are recorded.
fn collect_recorded(leaves: &[(Arc<Node>, Tensor)]) -> Result<(), TensorError> {
    let mut totals = Vec::new();
    for (node, gradient) in leaves {
        if let Rule::Leaf(collected) = &node.rule
            && node.requires_grad.load(Ordering::Relaxed)
        {
            let earlier = lock(collected).as_ref().map(Tensor::alias);
            let total = match earlier {
                Some(earlier) => earlier.joined(gradient)?,
                None => gradient.clone(),
            };
            totals.push((collected, total));
        }
    }
    for (collected, total) in totals {
        *lock(collected) = Some(total);
    }
    Ok(())
}

/// Adds to the gradients of the leaves, all of them or none.
fn collect(leaves: &[(Arc<Node>, Tensor)]) -> Result<(), TensorError> {
    // Prepare every update before the first write, so that an error changes nothing.
    // The leaves are in creation order, so two threads cannot deadlock here.
    let mut updates = Vec::new();
    for (node, gradient) in leaves {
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
            Some(earlier) if earlier.is_sparse() => earlier.joined(gradient)?,
            // Added in place below, where nothing can fail any more.
            Some(earlier) if earlier.owns_all(gradient.dtype()) => {
                gradient.to_dense()?.easy_to_add()?
            }
            Some(earlier) => earlier.joined(gradient)?,
            None => gradient.snapshot()?,
        };
        updates.push((collected, total));
    }
    for (mut collected, total) in updates {
        match &*collected {
            // Write into the tensor that `grad` returned before, as PyTorch does.
            Some(earlier) if earlier.owns_all(total.dtype()) => earlier.add_in_place(&total)?,
            Some(earlier) if !earlier.is_sparse() => earlier.overwrite(total)?,
            _ => *collected = Some(total),
        }
    }
    Ok(())
}

#[cfg(feature = "python")]
thread_local! {
    /// `detect_anomaly`: whether operations remember where they were called, and whether `backward`
    /// looks for nan.
    static ANOMALY: Cell<(bool, bool)> = const { Cell::new((false, false)) };
    /// Whether the running `backward` only serves to compute tangents.
    static FORWARD: Cell<bool> = const { Cell::new(false) };
}

#[cfg(feature = "python")]
pub(crate) fn set_forward(forward: Option<bool>) -> bool {
    match forward {
        Some(forward) => FORWARD.replace(forward),
        None => FORWARD.get(),
    }
}

#[cfg(feature = "python")]
pub(crate) fn set_anomaly(mode: (bool, bool)) -> (bool, bool) {
    ANOMALY.replace(mode)
}

#[cfg(feature = "python")]
impl Node {
    fn trace(&self) {
        if ANOMALY.get().0 {
            lock(self.extra()).trace = crate::python::autograd::stack();
        }
    }

    /// Runs the derivative of this node. With `detect_anomaly`, says where the operation was called
    /// if this fails or gives nan.
    fn explained(
        &self,
        run: impl FnOnce() -> Result<Vec<Option<Tensor>>, TensorError>,
    ) -> Result<Vec<Option<Tensor>>, TensorError> {
        let result = run();
        let (on, finds_nan) = ANOMALY.get();
        if !on {
            return result;
        }
        let result = result.and_then(|gradients| {
            for (index, gradient) in gradients.iter().enumerate() {
                if let Some(gradient) = gradient
                    && finds_nan
                    && gradient
                        .compare(gradient, Comparison::Ne)?
                        .to(DType::Int64)?
                        .sum()?
                        .is_truthy()?
                {
                    return Err(crate::python::autograd::found_nan(&self.name(), index));
                }
            }
            Ok(gradients)
        });
        if result.is_err() {
            crate::python::autograd::warn(&self.name(), lock(self.extra()).trace.as_deref());
        }
        result
    }

    fn hooks(&self, moment: Moment) -> Vec<Hook> {
        let extra = lock(self.extra());
        let hooks = extra.hooks.iter().filter(|hook| hook.1 == moment);
        hooks.map(|hook| Arc::clone(&hook.2)).collect()
    }

    /// Whether something waits for the gradient here. Most nodes have nothing, and skip a few steps.
    /// Tangents do not go through hooks.
    fn has_hooks(&self) -> bool {
        self.extra.get().is_some_and(|extra| {
            let extra = lock(extra);
            (!extra.hooks.is_empty() || extra.retained.is_some()) && !FORWARD.get()
        })
    }

    /// Remembers the tensor of this leaf, without keeping its memory.
    pub(crate) fn belongs_to(&self, tensor: &Tensor) {
        let (storage, offset) = (tensor.storage.weak(), tensor.offset);
        let (shape, strides) = (tensor.shape.clone(), tensor.strides.clone());
        lock(self.extra()).leaf = Some(Box::new(move || {
            Some(Tensor {
                storage: storage()?,
                offset,
                node: None,
                shape: shape.clone(),
                strides: strides.clone(),
            })
        }));
    }

    fn has_after(&self) -> bool {
        let extra = lock(self.extra());
        extra.hooks.iter().any(|hook| hook.1 == Moment::After)
    }

    /// The gradient of this tensor after the functions of `register_hook`.
    fn arrived(&self, mut gradient: Tensor) -> Result<Tensor, TensorError> {
        for hook in self.hooks(Moment::Tensor) {
            if let Some(mut changed) = hook(&[Some(gradient.alias())], &[])?
                && let Some(changed) = changed.pop().flatten()
            {
                if changed.shape != gradient.shape {
                    return Err(TensorError(format!(
                        "hook has changed the size of value: from {:?} to {:?}",
                        gradient.shape, changed.shape
                    )));
                }
                gradient = changed.to(gradient.dtype())?;
            }
        }
        let retained = lock(self.extra())
            .retained
            .as_ref()
            .map(|x| x.as_ref().map(Tensor::alias));
        if let Some(earlier) = retained {
            let total = match earlier {
                Some(earlier) => earlier.joined(&gradient)?,
                None if recording() => gradient.alias(),
                None => gradient.detach().clone(),
            };
            lock(self.extra()).retained = Some(Some(total));
        }
        Ok(gradient)
    }

    fn before(
        &self,
        mut gradients: Vec<Option<Tensor>>,
    ) -> Result<Vec<Option<Tensor>>, TensorError> {
        for hook in self.hooks(Moment::Before) {
            if let Some(changed) = hook(&gradients, &[])? {
                gradients = changed;
            }
        }
        Ok(gradients)
    }

    fn after(
        &self,
        mut gradients: Vec<Option<Tensor>>,
        results: &[Option<Tensor>],
    ) -> Result<Vec<Option<Tensor>>, TensorError> {
        for hook in self.hooks(Moment::After) {
            if let Some(changed) = hook(&gradients, results)? {
                gradients = changed;
            }
        }
        Ok(gradients)
    }

    fn collected(&self, gradient: &Tensor) -> Result<(), TensorError> {
        if self.has_hooks() {
            for hook in self.hooks(Moment::Collected) {
                hook(&[], &[])?;
            }
            self.after(Vec::new(), &[Some(gradient.alias())])?;
        }
        Ok(())
    }

    /// The tensor whose gradient this leaf collects.
    pub(crate) fn leaf(self: &Arc<Self>) -> Option<Tensor> {
        let found = lock(self.extra()).leaf.as_ref().and_then(|find| find());
        found.map(|tensor| self.own(tensor))
    }

    /// The name that PyTorch gives to such a node.
    pub(crate) fn name(&self) -> String {
        let name = match &self.rule {
            Rule::Leaf(_) => return "AccumulateGrad".into(),
            Rule::Function(name, _) | Rule::Joint(name, ..) => return name.clone(),
            Rule::Missing(name) => return format!("{name}Backward0"),
            Rule::Part(_) => "Part",
            Rule::Flat => "Flat",
            #[cfg(feature = "python")]
            Rule::Bent => "Bent",
            Rule::Copy => "Clone",
            Rule::Add => "Add",
            Rule::Sub => "Sub",
            Rule::Mul(_) => "Mul",
            Rule::Div(_) => "Div",
            Rule::Pow(_) | Rule::Unary(UnaryOp::Square, _) | Rule::Slope(Activation::Cube, _) => {
                "Pow"
            }
            Rule::Matmul(_) => "Mm",
            Rule::Attention(..) => "ScaledDotProductFlashAttentionForCpu",
            Rule::Neg => "Neg",
            Rule::Conj => "Conj",
            Rule::Size(_) => "Abs",
            Rule::Sgn(_) => "Sgn",
            Rule::Angle(_) => "Angle",
            Rule::RealPart(0) => "Real",
            Rule::RealPart(_) => "Imag",
            Rule::AsReal => "ViewAsReal",
            Rule::AsComplex => "ViewAsComplex",
            Rule::Fourier { .. } => "FftC2C",
            Rule::RealFourier { .. } => "FftR2C",
            Rule::HalfFourier { .. } => "FftC2R",
            Rule::Parts => "Complex",
            Rule::Unary(operation, _) => return format!("{operation:?}Backward0"),
            Rule::LeakyRelu(..) => "LeakyRelu",
            Rule::Slope(Activation::HardSwish, _) => "Hardswish",
            Rule::Slope(..) => "Gelu",
            Rule::Reciprocal(_) => "Reciprocal",
            Rule::Softmax { log: true, .. } => "LogSoftmax",
            Rule::Softmax { .. } => "Softmax",
            Rule::Normalize(..) => "NativeLayerNorm",
            Rule::ScaledChannels(..) => "NativeGroupNorm",
            Rule::GruStep(_) => "GruCell",
            Rule::Gather(_) => "Gather",
            Rule::Rows(_) => "Embedding",
            Rule::Sum(_) => "Sum",
            Rule::Cumsum(..) => "Cumsum",
            Rule::Mean(_) => "Mean",
            Rule::Product(..) => "Prod",
            Rule::Extremum(..) => "Amax",
            Rule::Reshape => "View",
            Rule::Permute(_) => "Permute",
            Rule::Slice(..) => "Slice",
            Rule::Convolution(..) => "Convolution",
            Rule::Windows(_) => "Im2Col",
            Rule::Patches(_) => "Col2Im",
            Rule::Resize(..) => "Upsample",
            Rule::Averages(..) => "AvgPool2D",
            Rule::Assign(_) => return "CopySlices".into(),
            Rule::Elements(_) => "Index",
            Rule::SumRows(_) => "IndexAdd",
            Rule::Accumulate(_) => "ScatterAdd",
            Rule::Select(_) => "Where",
            Rule::Join { new_dim: true, .. } => "Stack",
            Rule::Join { .. } => "Cat",
        };
        format!("{name}Backward0")
    }
}
