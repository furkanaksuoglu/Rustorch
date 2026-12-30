//! Optimizers, which update parameters from the gradients that `backward` collected.

use crate::sparse::Layout;
use crate::{Change, Scalar, Tensor, TensorError, no_grad};

/// What all optimizers can do.
pub trait Optimizer {
    fn lr(&self) -> f64;

    /// Change the learning rate of the next steps.
    fn set_lr(&mut self, lr: f64);

    /// Update every parameter that has a gradient, in place. What the optimizer remembers
    /// belongs to a position in `parameters`, so pass the same ones in the same order.
    fn step(&mut self, parameters: &[&Tensor]) -> Result<(), TensorError>;

    /// What the optimizer remembers for each parameter, with PyTorch's names. Empty before the
    /// first step.
    fn state(&self) -> Result<Vec<NamedTensors>, TensorError>;

    /// Continue from a result of `state`.
    fn set_state(&mut self, state: Vec<NamedTensors>) -> Result<(), TensorError>;
}

/// The state of one parameter; empty if it never had a gradient.
pub type NamedTensors = Vec<(String, Tensor)>;

/// A copy that later steps do not change.
fn named(name: &str, tensor: &Tensor) -> Result<(String, Tensor), TensorError> {
    Ok((name.into(), tensor.snapshot()?))
}

/// Run `update` on every parameter and its state, which starts empty in the first step.
fn update_all<S>(
    parameters: &[&Tensor],
    states: &mut Vec<Option<S>>,
    mut update: impl FnMut(&Tensor, &mut Option<S>) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    if states.is_empty() {
        states.resize_with(parameters.len(), || None);
    } else if states.len() != parameters.len() {
        return Err(TensorError(format!(
            "the optimizer got {} parameters, but {} in the first step",
            parameters.len(),
            states.len()
        )));
    }
    no_grad(|| {
        parameters
            .iter()
            .zip(states)
            .try_for_each(|(parameter, state)| update(parameter, state))
    })
}

/// The gradient of `parameter`, after checking that `state` was made for the same parameter.
fn gradient(parameter: &Tensor, state: Option<&Tensor>) -> Result<Option<Tensor>, TensorError> {
    let Some(gradient) = parameter.grad() else {
        return Ok(None);
    };
    if gradient.shape != parameter.shape {
        return Err(TensorError(format!(
            "the gradient has shape {:?}, but the parameter has {:?}",
            gradient.shape, parameter.shape
        )));
    }
    if state
        .is_some_and(|state| state.shape != parameter.shape || state.dtype() != parameter.dtype())
    {
        return Err(TensorError(
            "the optimizer got its parameters in a different order than before".into(),
        ));
    }
    Ok(Some(gradient))
}

/// The settings of `Sgd`, with PyTorch's names and defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SgdOptions {
    pub lr: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
    pub maximize: bool,
}

impl Default for SgdOptions {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            maximize: false,
        }
    }
}

/// Stochastic gradient descent, like `torch.optim.SGD`.
pub struct Sgd {
    options: SgdOptions,
    /// The momentum of each parameter, from its first step on.
    momenta: Vec<Option<Tensor>>,
}

impl Sgd {
    pub fn new(options: SgdOptions) -> Result<Self, TensorError> {
        for (name, value) in [
            ("learning rate", options.lr),
            ("momentum value", options.momentum),
            ("weight_decay value", options.weight_decay),
        ] {
            if value < 0.0 {
                return Err(TensorError(format!("Invalid {name}: {value}")));
            }
        }
        if options.nesterov && (options.momentum <= 0.0 || options.dampening != 0.0) {
            return Err(TensorError(
                "Nesterov momentum requires a momentum and zero dampening".into(),
            ));
        }
        Ok(Self {
            options,
            momenta: Vec::new(),
        })
    }
}

impl Optimizer for Sgd {
    fn lr(&self) -> f64 {
        self.options.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.options.lr = lr;
    }

    fn step(&mut self, parameters: &[&Tensor]) -> Result<(), TensorError> {
        let options = self.options;
        update_all(parameters, &mut self.momenta, |parameter, momentum| {
            sgd_update(&options, parameter, momentum)
        })
    }

    fn state(&self) -> Result<Vec<NamedTensors>, TensorError> {
        let state = |momentum: &Option<Tensor>| {
            let momentum = momentum.iter();
            momentum
                .map(|value| named("momentum_buffer", value))
                .collect()
        };
        self.momenta.iter().map(state).collect()
    }

    fn set_state(&mut self, state: Vec<NamedTensors>) -> Result<(), TensorError> {
        let momentum = |tensors: NamedTensors| {
            let mut tensors = tensors.into_iter();
            let found = tensors.find(|(name, _)| name == "momentum_buffer");
            found.map(|(_, tensor)| tensor.snapshot()).transpose()
        };
        self.momenta = state.into_iter().map(momentum).collect::<Result<_, _>>()?;
        Ok(())
    }
}

fn sgd_update(
    options: &SgdOptions,
    parameter: &Tensor,
    momentum: &mut Option<Tensor>,
) -> Result<(), TensorError> {
    let Some(mut change) = gradient(parameter, momentum.as_ref())? else {
        return Ok(());
    };
    if change.is_sparse() {
        return sparse_sgd_update(options, parameter, change, momentum);
    }
    if options.maximize {
        change = change.neg()?;
    }
    if options.weight_decay != 0.0 {
        change = change.add(&parameter.mul_scalar(options.weight_decay)?)?;
    }
    if options.momentum != 0.0 {
        let momentum = match momentum {
            Some(momentum) => {
                let change_momentum = Change::Scaled {
                    keep: options.momentum,
                    rate: 1.0 - options.dampening,
                };
                momentum.change(&change, &change, change_momentum)?;
                momentum
            }
            // Later changes to the gradient must not reach the momentum.
            None => momentum.insert(change.snapshot()?),
        };
        change = if options.nesterov {
            change.add(&momentum.mul_scalar(options.momentum)?)?
        } else {
            momentum.alias()
        };
    }
    let step = Change::Scaled {
        keep: 1.0,
        rate: -options.lr,
    };
    parameter.change(&change, &change, step)
}

/// `sgd_update` for a sparse gradient, as embeddings have. The momentum is sparse too.
fn sparse_sgd_update(
    options: &SgdOptions,
    parameter: &Tensor,
    mut change: Tensor,
    momentum: &mut Option<Tensor>,
) -> Result<(), TensorError> {
    if options.weight_decay != 0.0 {
        return Err(TensorError(
            "weight_decay is not supported for sparse gradients".into(),
        ));
    }
    let others = |tensor: &Tensor| !matches!(tensor.layout(), Layout::Strided | Layout::Coo);
    if others(parameter) || others(&change) {
        return Err(TensorError(
            "SGD only supports sparse tensors in the coo layout".into(),
        ));
    }
    if options.maximize {
        change = change.scaled(-1.0)?;
    }
    if options.momentum != 0.0 {
        let next = match momentum {
            Some(momentum) => {
                let change = change.scaled(1.0 - options.dampening)?;
                momentum.scaled(options.momentum)?.joined(&change)?
            }
            None => change.snapshot()?,
        };
        let next = momentum.insert(next);
        change = if options.nesterov {
            next.scaled(options.momentum)?.joined(&change)?
        } else {
            next.alias()
        };
    }
    if change.is_sparse() {
        return parameter.add_sparse(&change.scaled(-options.lr)?);
    }
    let step = Change::Scaled {
        keep: 1.0,
        rate: -options.lr,
    };
    parameter.change(&change, &change, step)
}

/// The settings of `Adam`, with PyTorch's names and defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamOptions {
    pub lr: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub weight_decay: f64,
    /// Shrink the parameters directly instead of adding to the gradient, as AdamW does.
    pub decoupled_weight_decay: bool,
    pub amsgrad: bool,
    pub maximize: bool,
}

impl Default for AdamOptions {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            betas: [0.9, 0.999],
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
            amsgrad: false,
            maximize: false,
        }
    }
}

impl AdamOptions {
    /// The defaults of `torch.optim.AdamW`.
    pub fn adamw() -> Self {
        Self {
            weight_decay: 1e-2,
            decoupled_weight_decay: true,
            ..Self::default()
        }
    }
}

/// Adam and AdamW, like `torch.optim.Adam` and `torch.optim.AdamW`.
pub struct Adam {
    options: AdamOptions,
    states: Vec<Option<AdamState>>,
}

struct AdamState {
    steps: i32,
    /// Running averages of the gradient and of its square.
    average: Tensor,
    square: Tensor,
    /// The largest `square` so far, only for `amsgrad`.
    largest: Option<Tensor>,
}

impl Adam {
    pub fn new(options: AdamOptions) -> Result<Self, TensorError> {
        // Written so that NaN is invalid too.
        for (name, value) in [
            ("learning rate", options.lr),
            ("epsilon value", options.eps),
            ("weight_decay value", options.weight_decay),
        ] {
            if !(0.0..=f64::INFINITY).contains(&value) {
                return Err(TensorError(format!("Invalid {name}: {value}")));
            }
        }
        for (index, beta) in options.betas.iter().enumerate() {
            if !(0.0..1.0).contains(beta) {
                return Err(TensorError(format!(
                    "Invalid beta parameter at index {index}: {beta}"
                )));
            }
        }
        Ok(Self {
            options,
            states: Vec::new(),
        })
    }
}

impl Optimizer for Adam {
    fn lr(&self) -> f64 {
        self.options.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.options.lr = lr;
    }

    fn step(&mut self, parameters: &[&Tensor]) -> Result<(), TensorError> {
        let options = self.options;
        update_all(parameters, &mut self.states, |parameter, state| {
            adam_update(&options, parameter, state)
        })
    }

    fn state(&self) -> Result<Vec<NamedTensors>, TensorError> {
        let state = |state: &Option<AdamState>| {
            let Some(state) = state else {
                return Ok(Vec::new());
            };
            let mut tensors = vec![
                (
                    "step".into(),
                    Tensor::new(vec![state.steps as f32], vec![])?,
                ),
                named("exp_avg", &state.average)?,
                named("exp_avg_sq", &state.square)?,
            ];
            if let Some(largest) = &state.largest {
                tensors.push(named("max_exp_avg_sq", largest)?);
            }
            Ok(tensors)
        };
        self.states.iter().map(state).collect()
    }

    fn set_state(&mut self, state: Vec<NamedTensors>) -> Result<(), TensorError> {
        let amsgrad = self.options.amsgrad;
        let read = |tensors: NamedTensors| {
            if tensors.is_empty() {
                return Ok(None);
            }
            let find = |wanted: &str| {
                let found = tensors.iter().find(|(name, _)| name == wanted);
                let missing = || TensorError(format!("the state of the optimizer has no {wanted}"));
                found.map(|(_, tensor)| tensor).ok_or_else(missing)
            };
            let steps = match find("step")?.item()? {
                Scalar::Float(steps) => steps as i32,
                Scalar::Int(steps) => i32::try_from(steps).unwrap_or(i32::MAX),
                Scalar::Bool(steps) => i32::from(steps),
                Scalar::Complex(_) => return Err(TensorError("a step must be real".into())),
            };
            let square = find("exp_avg_sq")?.snapshot()?;
            let largest = amsgrad.then(|| find("max_exp_avg_sq").unwrap_or(&square).snapshot());
            Ok(Some(AdamState {
                steps,
                average: find("exp_avg")?.snapshot()?,
                largest: largest.transpose()?,
                square,
            }))
        };
        self.states = state.into_iter().map(read).collect::<Result<_, _>>()?;
        Ok(())
    }
}

fn adam_update(
    options: &AdamOptions,
    parameter: &Tensor,
    state: &mut Option<AdamState>,
) -> Result<(), TensorError> {
    let average = state.as_ref().map(|state| &state.average);
    let Some(mut gradient) = gradient(parameter, average)? else {
        return Ok(());
    };
    if gradient.is_sparse() {
        return Err(TensorError(
            "Adam does not support sparse gradients, please consider SparseAdam instead".into(),
        ));
    }
    let mut keep = 1.0;
    if options.maximize {
        gradient = gradient.neg()?;
    }
    if options.weight_decay != 0.0 {
        if options.decoupled_weight_decay {
            keep = 1.0 - options.lr * options.weight_decay;
        } else {
            gradient = gradient.add(&parameter.mul_scalar(options.weight_decay)?)?;
        }
    }

    let zeros = || Tensor::zeros_dtype(parameter.shape.clone(), parameter.dtype());
    let state = match state {
        Some(state) => state,
        None => state.insert(AdamState {
            steps: 0,
            average: zeros()?,
            square: zeros()?,
            largest: options.amsgrad.then(zeros).transpose()?,
        }),
    };
    state.steps = state.steps.saturating_add(1);
    let [beta1, beta2] = options.betas;
    let change = Change::Towards(1.0 - beta1);
    state.average.change(&gradient, &gradient, change)?;
    let change = Change::AverageSquare(beta2);
    state.square.change(&gradient, &gradient, change)?;
    if let Some(largest) = &mut state.largest {
        *largest = if largest.dtype().is_complex() {
            let square = state.square.view_as_real()?;
            largest
                .view_as_real()?
                .maximum(&square)?
                .view_as_complex()?
        } else {
            largest.maximum(&state.square)?
        };
    }

    // The averages start at 0, so the first ones are too small by these factors.
    // `powf` rounds like PyTorch's `beta ** step`, unlike `powi`.
    let correction1 = 1.0 - beta1.powf(f64::from(state.steps));
    let correction2 = 1.0 - beta2.powf(f64::from(state.steps));
    let change = Change::AdamStep {
        keep,
        rate: options.lr / correction1,
        correction: correction2.sqrt(),
        eps: options.eps,
    };
    let square = state.largest.as_ref().unwrap_or(&state.square);
    parameter.change(&state.average, square, change)
}
