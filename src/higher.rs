//! Derivatives that can be differentiated again, for `create_graph`.
//!
//! The rules in `autograd` that use a kernel of their own have the same formula here, built from
//! recorded operations. Saved values are linked to the operations that they came from, so that
//! the next derivative also sees how these change.

use crate::autograd::{Edge, Node, Region, Rule, one, sum_to, take, take_saved, with_shape};
use crate::backend::{Activation, UnaryOp};
use crate::fused;
use crate::{Accumulation, IndexTarget, Tensor, TensorError, TensorIndex, layout};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2, LN_10};
use std::sync::Arc;

type Gradients = Vec<Option<Tensor>>;

/// A result of a kernel, which has no graph yet.
fn unlinked(storage: crate::backend::Storage, shape: &[usize]) -> Result<Tensor, TensorError> {
    Ok(Tensor {
        storage: storage.into(),
        offset: 0,
        node: None,
        shape: shape.to_vec(),
        strides: layout(shape)?.1,
    })
}

/// The elements of `gradient` at the positions `offsets` of an input, where equal ones add up.
fn put(gradient: &Tensor, offsets: &[usize], input: &Edge) -> Result<Tensor, TensorError> {
    let (len, _) = layout(&input.shape)?;
    let positions = offsets.iter().map(|&offset| offset as i64).collect();
    let positions = Tensor::from_vec(positions, vec![offsets.len()])?;
    let values = with_shape(gradient, &[offsets.len()])?;
    let sums = Tensor::zeros_dtype(vec![len], gradient.dtype())?;
    let sums = sums.accumulate(&positions, &values, Accumulation::Sum)?;
    with_shape(&sums, &input.shape)
}

/// The elements of `gradient` at the positions `offsets`.
fn pick(gradient: &Tensor, offsets: &[usize], shape: &[usize]) -> Result<Tensor, TensorError> {
    let positions = offsets.iter().map(|&offset| offset as i64).collect();
    let positions = Tensor::from_vec(positions, vec![offsets.len()])?;
    let row = with_shape(gradient, &[gradient.numel()])?;
    with_shape(&row.index(&[TensorIndex::Tensor(&positions)])?, shape)
}

/// `gradient`, whose own derivative for `input` is 0. Like in PyTorch, it can be asked for.
pub(crate) fn flat(gradient: Tensor, input: &Tensor) -> Result<Tensor, TensorError> {
    let result = gradient.detach();
    result.recorded(&[&gradient, input], |_| Ok(Rule::Flat))
}

/// `input ** 2` without the special case for 0 that a power has.
fn squared(input: &Tensor) -> Result<Tensor, TensorError> {
    input.mul(input)
}

/// The slope of a function at the saved `value`, which is its result for some functions.
pub(crate) fn slope(operation: UnaryOp, value: &Tensor) -> Result<Tensor, TensorError> {
    let one_more = |x: Tensor| x.add_scalar(1.0);
    match operation {
        UnaryOp::Abs => {
            let sign = |sign: f64, condition: crate::Comparison| {
                let holds = value.compare_scalar(0.0, condition)?.to(value.dtype())?;
                holds.mul_scalar(sign)
            };
            sign(1.0, crate::Comparison::Gt)?.add(&sign(-1.0, crate::Comparison::Lt)?)
        }
        UnaryOp::Square => value.mul_scalar(2.0),
        UnaryOp::Exp => Ok(value.alias()),
        UnaryOp::Log => value.rdiv_scalar(1.0),
        UnaryOp::Sqrt => value.mul_scalar(2.0)?.rdiv_scalar(1.0),
        UnaryOp::Sigmoid => value.rsub_scalar(1.0)?.mul(value),
        UnaryOp::Tanh => squared(value)?.rsub_scalar(1.0),
        UnaryOp::Erf => squared(value)?.neg()?.exp()?.mul_scalar(FRAC_2_SQRT_PI),
        UnaryOp::Sin => value.cos(),
        UnaryOp::Cos => value.sin()?.neg(),
        UnaryOp::Tan => one_more(squared(&value.tan()?)?),
        UnaryOp::Atan => one_more(squared(value)?)?.rdiv_scalar(1.0),
        UnaryOp::Log1p => one_more(value.alias())?.rdiv_scalar(1.0),
        UnaryOp::Expm1 => value.exp(),
        UnaryOp::Log2 => value.mul_scalar(LN_2)?.rdiv_scalar(1.0),
        UnaryOp::Log10 => value.mul_scalar(LN_10)?.rdiv_scalar(1.0),
        UnaryOp::Relu
        | UnaryOp::Floor
        | UnaryOp::Ceil
        | UnaryOp::Round
        | UnaryOp::Neg
        | UnaryOp::Conj
        | UnaryOp::Sgn
        | UnaryOp::BitNot => Err(TensorError(
            "internal error: this function has no slope".into(),
        )),
    }
}

/// The slope of an activation at `x`.
fn activation_slope(activation: Activation, x: &Tensor) -> Result<Tensor, TensorError> {
    const SCALE: f64 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
    match activation {
        Activation::Gelu { approximate: false } => {
            let below = x.mul_scalar(FRAC_1_SQRT_2)?.erf()?;
            let below = below.add_scalar(1.0)?.mul_scalar(0.5)?;
            let density = squared(x)?.mul_scalar(-0.5)?.exp()?;
            below.add(&x.mul(&density.mul_scalar(SCALE * 0.5)?)?)
        }
        Activation::Gelu { approximate: true } => {
            let square = squared(x)?;
            let inner = square.mul(x)?.mul_scalar(0.044715)?.add(x)?;
            let tanh = inner.mul_scalar(SCALE)?.tanh()?;
            let steep = square.mul_scalar(3.0 * 0.044715)?.add_scalar(1.0)?;
            let change = squared(&tanh)?.rsub_scalar(1.0)?.mul(&steep)?;
            let change = change.mul_scalar(SCALE)?.mul(x)?;
            tanh.add_scalar(1.0)?.add(&change)?.mul_scalar(0.5)
        }
        Activation::HardSwish => {
            let bent = x.mul_scalar(2.0)?.add_scalar(3.0)?.div_scalar(6.0)?;
            let below = x.compare_scalar(-3.0, crate::Comparison::Le)?;
            let above = x.compare_scalar(3.0, crate::Comparison::Ge)?;
            bent.masked_fill(&below, 0.0)?.masked_fill(&above, 1.0)
        }
        Activation::Cube => squared(x)?.mul_scalar(3.0),
        Activation::LeakyRelu(slope) => {
            let above = x.compare_scalar(0.0, crate::Comparison::Gt)?;
            Tensor::ones_dtype(x.shape.clone(), x.dtype())?
                .masked_fill(&above.bitwise_not()?, slope)
        }
    }
}

/// The product over the last dimension, one pair after the other. Unlike `result / x`, this
/// has the right derivatives next to zeros.
fn product_by_pairs(mut x: Tensor) -> Result<Tensor, TensorError> {
    loop {
        let len = x.shape.last().copied().unwrap_or(1);
        if len <= 1 {
            return Ok(x);
        }
        let part = |start: usize, stop: usize, step: usize| {
            x.index(&[
                TensorIndex::Ellipsis,
                TensorIndex::Slice {
                    start: Some(start as isize),
                    stop: Some(stop as isize),
                    step: step as isize,
                },
            ])
        };
        let even = len - len % 2;
        let pairs = part(0, even, 2)?.mul(&part(1, even, 2)?)?;
        x = match len % 2 {
            0 => pairs,
            _ => Tensor::cat(&[&pairs, &part(even, len, 1)?], -1)?,
        };
    }
}

/// The gradients of `result` for `inputs`, found by computing it again from recorded operations.
fn again(
    gradient: &Tensor,
    inputs: &[Tensor],
    compute: impl FnOnce(&[Tensor]) -> Result<Tensor, TensorError>,
) -> Result<Gradients, TensorError> {
    // New names, because one input may have been computed from another.
    let inputs: Vec<Tensor> = inputs
        .iter()
        .map(|input| input.with_gradient_of(input))
        .collect::<Result<_, _>>()?;
    let result = compute(&inputs)?;
    let tracked: Vec<&Tensor> = inputs.iter().filter(|x| x.requires_grad()).collect();
    let gradient = with_shape(gradient, &result.shape)?;
    let found = Tensor::gradients_of(&[(&result, Some(&gradient))], &tracked, true, true)?;
    let mut found = found.into_iter();
    let next = |input: &Tensor| input.requires_grad().then(|| found.next().flatten());
    Ok(inputs.iter().map(next).map(Option::flatten).collect())
}

impl Node {
    /// The gradient of every input from recorded operations. None if the general rule already
    /// uses only these.
    pub(crate) fn recorded_gradients(
        self: &Arc<Self>,
        gradient: &Tensor,
        retain_graph: bool,
    ) -> Result<Option<Gradients>, TensorError> {
        let first = || &self.inputs[0];
        let found = match &self.rule {
            Rule::Leaf(_)
            | Rule::Copy
            | Rule::Add
            | Rule::Sub
            | Rule::Mul(_)
            | Rule::Div(_)
            | Rule::Pow(_)
            | Rule::Matmul(_)
            | Rule::Neg
            | Rule::Conj
            | Rule::Size(_)
            | Rule::Sgn(_)
            | Rule::Angle(_)
            | Rule::RealPart(_)
            | Rule::AsReal
            | Rule::AsComplex
            | Rule::Fourier { .. }
            | Rule::RealFourier { .. }
            | Rule::HalfFourier { .. }
            | Rule::Parts
            | Rule::Reciprocal(_)
            | Rule::Softmax { .. }
            | Rule::Sum(_)
            | Rule::Mean(_)
            | Rule::Extremum(..)
            | Rule::Reshape
            | Rule::Permute(_)
            | Rule::Missing(_)
            | Rule::Flat
            | Rule::Select(_)
            | Rule::SumRows(_)
            | Rule::Join { .. } => return Ok(None),
            #[cfg(feature = "python")]
            Rule::Function(..) | Rule::Joint(..) | Rule::Part(_) | Rule::Bent => return Ok(None),
            Rule::Attention(sizes, saved) => {
                let [query, key] = take(&saved[0], retain_graph)?;
                let [value, _] = take(&saved[1], retain_graph)?;
                let inputs = [
                    self.linked(0, one(query)?),
                    self.linked(1, one(key)?),
                    self.linked(2, one(value)?),
                ];
                again(gradient, &inputs, |inputs| sizes.by_parts(inputs))?
            }
            Rule::Unary(operation, saved) => {
                let [value, _] = take(saved, retain_graph)?;
                let value = one(value)?;
                let zero = |x: &Tensor| Tensor::zeros_dtype(x.shape.clone(), x.dtype());
                vec![Some(match operation {
                    UnaryOp::Relu => {
                        let zeros = value.compare_scalar(0.0, crate::Comparison::Le)?;
                        flat(gradient.masked_fill(&zeros, 0.0)?, &self.linked(0, value))?
                    }
                    UnaryOp::Abs => {
                        let found = gradient.mul(&slope(*operation, &value)?)?;
                        flat(found, &self.linked(0, value))?
                    }
                    UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round => zero(gradient)?,
                    UnaryOp::Exp | UnaryOp::Sqrt | UnaryOp::Sigmoid | UnaryOp::Tanh => {
                        gradient.mul(&slope(*operation, &self.own(value))?)?
                    }
                    _ => gradient.mul(&slope(*operation, &self.linked(0, value))?)?,
                })]
            }
            Rule::LeakyRelu(slope, saved) => {
                let [input, _] = take(saved, retain_graph)?;
                let input = one(input)?;
                let slope = activation_slope(Activation::LeakyRelu(*slope), &input)?;
                vec![Some(flat(gradient.mul(&slope)?, &self.linked(0, input))?)]
            }
            Rule::Slope(activation, saved) => {
                let [_, input] = take(saved, retain_graph)?;
                let input = self.linked(0, one(input)?);
                let slope = activation_slope(*activation, &input)?;
                vec![Some(gradient.mul(&slope)?)]
            }
            Rule::Normalize(len, eps, saved) => {
                let [result, scales] = take(saved, retain_graph)?;
                let (result, scales) = (one(result)?, one(scales)?);
                // The input minus its means, which has the same result and the same slopes.
                let shape = result.shape.clone();
                let rows = [scales.numel(), *len];
                let centered =
                    with_shape(&result, &rows)?.div(&with_shape(&scales, &[rows[0], 1])?)?;
                let input = self.linked(0, with_shape(&centered, &shape)?);
                again(gradient, &[input], |inputs| {
                    let input = with_shape(&inputs[0], &rows)?;
                    let scale = input.var_dims(&[1], 0.0, true)?.add_scalar(*eps)?.sqrt()?;
                    let result = input.sub(&input.mean_dims(&[1], true)?)?.div(&scale)?;
                    with_shape(&result, &shape)
                })?
            }
            Rule::ScaledChannels((len, run), eps, saved) => {
                let ([input, weight], bias) = (take(&saved[0], retain_graph)?, &self.inputs[2]);
                // The gradients do not depend on the bias.
                let bias = Tensor::zeros_dtype(bias.shape.clone(), bias.dtype)?;
                let inputs = [
                    self.linked(0, one(input)?),
                    self.linked(1, one(weight)?),
                    self.linked(2, bias),
                ];
                again(gradient, &inputs, |inputs| {
                    fused::channels_by_parts(inputs, (*len, *run), *eps)
                })?
            }
            Rule::GruStep(saved) => {
                let [input, state] = take(&saved[0], retain_graph)?;
                let [hidden, _] = take(&saved[1], retain_graph)?;
                let inputs = [
                    self.linked(0, one(input)?),
                    self.linked(1, one(state)?),
                    self.linked(2, one(hidden)?),
                ];
                again(gradient, &inputs, fused::gru_by_parts)?
            }
            Rule::Gather(places) => {
                let places = take_saved(places, retain_graph, Arc::clone)?;
                vec![Some(put(gradient, &places.offsets(), first())?)]
            }
            Rule::Rows(rows) => {
                let rows = take_saved(rows, retain_graph, Arc::clone)?;
                let width: usize = first().shape[1..].iter().product();
                let elements = rows
                    .iter()
                    .flat_map(|&row| (0..width).map(move |column| row * width + column));
                let elements: Vec<usize> = elements.collect();
                vec![Some(put(gradient, &elements, first())?)]
            }
            Rule::Elements(offsets) => {
                let offsets = take_saved(offsets, retain_graph, Arc::clone)?;
                vec![Some(put(gradient, &offsets, first())?)]
            }
            Rule::Accumulate(offsets) => {
                let offsets = take_saved(offsets, retain_graph, Arc::clone)?;
                let values = pick(gradient, &offsets, &self.inputs[1].shape)?;
                vec![Some(gradient.alias()), Some(values)]
            }
            Rule::Cumsum(dim, back) => {
                let sums = gradient.cumsum_along(*dim, !back)?;
                let sums = sums.recorded(&[gradient], |_| Ok(Rule::Cumsum(*dim, !back)))?;
                vec![Some(sums)]
            }
            Rule::Product(kept, dim, saved) => {
                let [input, _] = take(saved, retain_graph)?;
                let input = self.linked(0, one(input)?);
                if input.numel() == 0 {
                    return Ok(Some(vec![Some(input.detach().contiguous()?)]));
                }
                again(gradient, &[input], |inputs| {
                    let rows = match dim {
                        Some(dim) => inputs[0].transpose(*dim as isize, -1)?,
                        None => with_shape(&inputs[0], &[inputs[0].numel()])?,
                    };
                    let result = product_by_pairs(rows)?;
                    match dim {
                        Some(dim) => result.transpose(*dim as isize, -1)?.contiguous(),
                        None => with_shape(&result, kept),
                    }
                })?
            }
            Rule::Slice(offset, strides) => {
                let whole = Tensor::zeros_dtype(first().shape.clone(), first().dtype)?;
                let part = whole.view_of(*offset, gradient.shape.clone(), strides.clone());
                part.validate()?;
                let gradient = gradient.to(first().dtype)?;
                crate::no_grad(|| whole.assign(&IndexTarget::View(part), &gradient))?;
                let region = Region::View {
                    offset: *offset,
                    shape: gradient.shape.clone(),
                    strides: strides.clone(),
                };
                let base = whole.detach();
                vec![Some(whole.recorded(&[&base, &gradient], |_| {
                    Ok(Rule::Assign(region))
                })?)]
            }
            Rule::Assign(region) => {
                let size = &self.inputs[1].shape;
                let others = Tensor::ones_dtype(gradient.shape.clone(), gradient.dtype())?;
                let zero = Tensor::zeros_dtype(Vec::new(), gradient.dtype())?;
                let part = match region {
                    Region::View {
                        offset,
                        shape,
                        strides,
                    } => {
                        let view = others.view_of(*offset, shape.clone(), strides.clone());
                        view.validate()?;
                        others.assign(&IndexTarget::View(view), &zero)?;
                        gradient
                            .view_of(gradient.offset + offset, shape.clone(), strides.clone())
                            .recorded(&[gradient], |_| Ok(Rule::Slice(*offset, strides.clone())))?
                    }
                    #[cfg(feature = "python")]
                    Region::Elements { offsets, shape } => {
                        let target = IndexTarget::Elements {
                            offsets: offsets.clone(),
                            shape: shape.clone(),
                            rule: crate::ValueRule::Convert,
                        };
                        others.assign(&target, &zero)?;
                        pick(gradient, offsets, shape)?
                    }
                };
                let extra = size.len().saturating_sub(part.ndim());
                let for_value = with_shape(&sum_to(part, &size[extra..])?, size)?;
                vec![Some(gradient.mul(&others)?), Some(for_value)]
            }
            Rule::Convolution(windows, groups, saved) => {
                let [weight, images] = take(saved, retain_graph)?;
                // The one that is missing does not matter for the gradient of the other.
                let input = |index: usize, value: Option<Tensor>| {
                    let edge = &self.inputs[index];
                    let value = value
                        .map_or_else(|| Tensor::zeros_dtype(edge.shape.clone(), edge.dtype), Ok);
                    Ok::<_, TensorError>(self.linked(index, value?))
                };
                again(
                    gradient,
                    &[input(0, weight)?, input(1, images)?],
                    |inputs| crate::conv::by_patches(&inputs[0], &inputs[1], *windows, *groups),
                )?
            }
            Rule::Windows(windows) => {
                let sums = unlinked(gradient.dense()?.add_windows(windows)?, &first().shape)?;
                vec![Some(
                    sums.recorded(&[gradient], |_| Ok(Rule::Patches(*windows)))?,
                )]
            }
            Rule::Patches(windows) => {
                let parts = unlinked(gradient.dense()?.take_windows(windows)?, &first().shape)?;
                vec![Some(
                    parts.recorded(&[gradient], |_| Ok(Rule::Windows(*windows)))?,
                )]
            }
            Rule::Resize(resizing, back) => {
                let values = gradient.dense()?;
                let values = match back {
                    true => values.resize(resizing)?,
                    false => values.resize_gradient(resizing)?,
                };
                let values = unlinked(values, &first().shape)?;
                let rule = Rule::Resize(Arc::clone(resizing), !back);
                vec![Some(values.recorded(&[gradient], |_| Ok(rule))?)]
            }
            Rule::Averages(regions, back) => {
                if gradient.numel() == 0 {
                    let empty = Tensor::zeros_dtype(first().shape.clone(), first().dtype)?;
                    return Ok(Some(vec![Some(empty)]));
                }
                let values = gradient.dense()?;
                let values = match back {
                    true => values.average_regions(regions)?,
                    false => values.average_regions_gradient(regions)?,
                };
                let values = unlinked(values, &first().shape)?;
                let rule = Rule::Averages(Arc::clone(regions), !back);
                vec![Some(values.recorded(&[gradient], |_| Ok(rule))?)]
            }
        };
        Ok(Some(found))
    }
}
