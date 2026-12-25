//! Optimizers, which update parameters from the gradients that `backward` collected.

use crate::{no_grad, Tensor, TensorError};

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

    pub fn lr(&self) -> f64 {
        self.options.lr
    }

    /// Change the learning rate of the next steps.
    pub fn set_lr(&mut self, lr: f64) {
        self.options.lr = lr;
    }

    /// Update every parameter that has a gradient, in place. Momentum belongs to a position
    /// in `parameters`, so pass the same ones in the same order each time.
    pub fn step(&mut self, parameters: &[&Tensor]) -> Result<(), TensorError> {
        if self.momenta.is_empty() {
            self.momenta.resize_with(parameters.len(), || None);
        } else if self.momenta.len() != parameters.len() {
            return Err(TensorError(format!(
                "the optimizer got {} parameters, but {} in the first step",
                parameters.len(),
                self.momenta.len()
            )));
        }
        let options = self.options;
        no_grad(|| {
            parameters
                .iter()
                .zip(&mut self.momenta)
                .try_for_each(|(parameter, momentum)| update(&options, parameter, momentum))
        })
    }
}

fn update(
    options: &SgdOptions,
    parameter: &Tensor,
    momentum: &mut Option<Tensor>,
) -> Result<(), TensorError> {
    let Some(mut change) = parameter.grad() else {
        return Ok(());
    };
    if change.shape != parameter.shape {
        return Err(TensorError(format!(
            "the gradient has shape {:?}, but the parameter has {:?}",
            change.shape, parameter.shape
        )));
    }
    if let Some(momentum) = momentum {
        if momentum.shape != parameter.shape || momentum.dtype() != parameter.dtype() {
            return Err(TensorError(
                "the optimizer got its parameters in a different order than before".into(),
            ));
        }
    }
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
