//! Loss functions, composed of operations that already have gradients.

use crate::{DType, Tensor, TensorError, TensorIndex};

/// How a loss combines its elements into the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    /// Keep one loss per element.
    None,
    Mean,
    Sum,
}

impl Tensor {
    /// The squared differences from `target`, which broadcasts.
    pub fn mse_loss(&self, target: &Self, reduction: Reduction) -> Result<Self, TensorError> {
        let is_float = |tensor: &Self| matches!(tensor.dtype(), DType::Float32 | DType::Float64);
        if !is_float(self) && !is_float(target) {
            return Err(TensorError("mse_loss needs a float dtype".into()));
        }
        // `sub` rejects bool, but the loss is computed in the other tensor's float dtype.
        let losses = match (self.dtype(), target.dtype()) {
            (DType::Bool, dtype) => self.to(dtype)?.sub(target),
            (dtype, DType::Bool) => self.sub(&target.to(dtype)?),
            _ => self.sub(target),
        }?
        .square()?;
        match reduction {
            Reduction::None => Ok(losses),
            Reduction::Mean => losses.mean(),
            Reduction::Sum => losses.sum(),
        }
    }

    /// `-log(softmax(self))` at the int64 class in `target`, with shapes (classes) and (),
    /// or (batch, classes, ...) and (batch, ...).
    ///
    /// Elements whose target is `ignore_index` give 0 and do not count for the mean.
    pub fn cross_entropy(
        &self,
        target: &Self,
        ignore_index: i64,
        reduction: Reduction,
    ) -> Result<Self, TensorError> {
        self.validate()?;
        target.validate()?;
        if target.dtype() != DType::Int64 {
            return Err(TensorError(
                "cross_entropy needs int64 class indices as its target".into(),
            ));
        }
        let class_dim = self.ndim().min(2).checked_sub(1).ok_or_else(|| {
            TensorError("cross_entropy needs an input with a class dimension".into())
        })?;
        let mut shape = self.shape.clone();
        let classes = shape.remove(class_dim);
        // One unbatched element may also have a target of shape (1).
        if target.shape != shape && !(self.ndim() == 1 && target.shape == [1]) {
            return Err(TensorError(format!(
                "Expected target size {shape:?}, got {:?}",
                target.shape
            )));
        }

        let mut targets = target
            .cpu_values::<i64>()
            .ok_or_else(|| TensorError("internal error: cannot read the class indices".into()))?;
        let mut ignored = Vec::with_capacity(targets.len());
        for target in &mut targets {
            let ignore = *target == ignore_index;
            if ignore {
                *target = 0; // Any valid class: its loss is replaced below.
            } else if *target < 0 || *target as usize >= classes {
                return Err(TensorError(format!("Target {target} is out of bounds.")));
            }
            ignored.push(ignore);
        }
        let len = targets.len();
        let counted = ignored.iter().filter(|&&ignored| !ignored).count();

        let last = (0..self.ndim()).filter(|&dim| dim != class_dim);
        let order: Vec<_> = last.chain([class_dim]).map(|dim| dim as isize).collect();
        let log_probabilities = self
            .log_softmax(class_dim as isize)?
            .permute(&order)?
            .reshape(&[len as isize, classes as isize])?;
        let losses = if classes == 0 {
            // Every element is ignored, and there is nothing to index.
            log_probabilities.sum_dims(&[1], false)?
        } else {
            log_probabilities
                .index(&[
                    TensorIndex::Tensor(&Self::from_vec((0..len as i64).collect(), vec![len])?),
                    TensorIndex::Tensor(&Self::from_vec(targets, vec![len])?),
                ])?
                .neg()?
        };
        let zero = Self::zeros_dtype(vec![], self.dtype())?;
        let losses = Self::where_cond(&Self::from_vec(ignored, vec![len])?, &zero, &losses)?;
        match reduction {
            Reduction::None => {
                losses.reshape(&shape.iter().map(|&size| size as isize).collect::<Vec<_>>())
            }
            // 0 / 0 gives NaN if every element is ignored, as in PyTorch.
            Reduction::Mean => losses.sum()?.div_scalar(counted as i64),
            Reduction::Sum => losses.sum(),
        }
    }
}
