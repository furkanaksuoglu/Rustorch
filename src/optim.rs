//! Optimizers, which update parameters from the gradients that `backward` collected.

use crate::{no_grad, Tensor, TensorError};

/// What all optimizers can do.
pub trait Optimizer {
    fn lr(&self) -> f64;

    /// Change the learning rate of the next steps.
    fn set_lr(&mut self, lr: f64);

    /// Update every parameter that has a gradient, in place. What the optimizer remembers
    /// belongs to a position in `parameters`, so pass the same ones in the same order.
    fn step(&mut self, parameters: &[&Tensor]) -> Result<(), TensorError>;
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
}

fn sgd_update(
    options: &SgdOptions,
    parameter: &Tensor,
    momentum: &mut Option<Tensor>,
) -> Result<(), TensorError> {
    let Some(mut change) = gradient(parameter, momentum.as_ref())? else {
        return Ok(());
    };
    if options.maximize {
        change = change.neg()?;
    }
    if options.weight_decay != 0.0 {
        change = change.add(&parameter.mul_scalar(options.weight_decay)?)?;
    }
    if options.momentum != 0.0 {
        let next = match momentum.as_ref() {
            // Later changes to the gradient must not reach the momentum.
            None => change.snapshot()?,
            Some(previous) => previous
                .mul_scalar(options.momentum)?
                .add(&change.mul_scalar(1.0 - options.dampening)?)?,
        };
        change = if options.nesterov {
            change.add(&next.mul_scalar(options.momentum)?)?
        } else {
            next.alias()
        };
        *momentum = Some(next);
    }
    parameter.overwrite(parameter.sub(&change.mul_scalar(options.lr)?)?)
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
}

fn adam_update(
    options: &AdamOptions,
    parameter: &Tensor,
    state: &mut Option<AdamState>,
) -> Result<(), TensorError> {
    let previous = state.as_ref();
    let Some(mut gradient) = gradient(parameter, previous.map(|state| &state.average))? else {
        return Ok(());
    };
    let mut start = parameter.alias();
    if options.maximize {
        gradient = gradient.neg()?;
    }
    if options.weight_decay != 0.0 {
        if options.decoupled_weight_decay {
            start = start.mul_scalar(1.0 - options.lr * options.weight_decay)?;
        } else {
            gradient = gradient.add(&start.mul_scalar(options.weight_decay)?)?;
        }
    }

    let zeros;
    let (steps, average, square) = match previous {
        Some(state) => (state.steps, &state.average, &state.square),
        None => {
            zeros = Tensor::zeros_dtype(parameter.shape.clone(), parameter.dtype())?;
            (0, &zeros, &zeros)
        }
    };
    let steps = steps.saturating_add(1);
    let [beta1, beta2] = options.betas;
    let average = lerp(average, &gradient, 1.0 - beta1)?;
    let square = square
        .mul_scalar(beta2)?
        .add(&gradient.mul_scalar(1.0 - beta2)?.mul(&gradient)?)?;
    let largest = match (options.amsgrad, previous.and_then(|s| s.largest.as_ref())) {
        (false, _) => None,
        (true, None) => Some(square.alias()),
        (true, Some(largest)) => Some(largest.maximum(&square)?),
    };

    // The averages start at 0, so the first ones are too small by these factors.
    // `powf` rounds like PyTorch's `beta ** step`, unlike `powi`.
    let correction1 = 1.0 - beta1.powf(f64::from(steps));
    let correction2 = 1.0 - beta2.powf(f64::from(steps));
    let scale = largest
        .as_ref()
        .unwrap_or(&square)
        .sqrt()?
        .div_scalar(correction2.sqrt())?
        .add_scalar(options.eps)?;
    let change = average.mul_scalar(options.lr / correction1)?.div(&scale)?;
    parameter.overwrite(start.sub(&change)?)?;
    *state = Some(AdamState {
        steps,
        average,
        square,
        largest,
    });
    Ok(())
}

/// `start + weight * (end - start)`, computed from the nearer end as PyTorch does.
fn lerp(start: &Tensor, end: &Tensor, weight: f64) -> Result<Tensor, TensorError> {
    let distance = end.sub(start)?;
    if weight < 0.5 {
        start.add(&distance.mul_scalar(weight)?)
    } else {
        end.sub(&distance.mul_scalar(1.0 - weight)?)
    }
}
