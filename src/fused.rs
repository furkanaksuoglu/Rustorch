//! Kernels that do several operations in one pass over the memory, and their gradients.

use crate::autograd::{self, Rule, Saved, one, take, with_shape};
use crate::backend::{
    Arith, COSTLY, CpuData, Storage, pairwise_sum, pairwise_sum_by, reserve_zeroed,
};
use crate::threads::{collect, collect_rows, for_rows, no_output};
use crate::{Tensor, TensorError, TensorIndex, layout};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

type Gradients = Vec<Option<Tensor>>;

fn unlinked(storage: Storage, shape: &[usize]) -> Result<Tensor, TensorError> {
    Ok(Tensor {
        storage: storage.into(),
        offset: 0,
        node: None,
        shape: shape.to_vec(),
        strides: layout(shape)?.1,
    })
}

/// Calls `$compute` with the slices of all storages, which must be float32 or float64, and wraps
/// the vectors that it returns.
macro_rules! floats {
    ([$($storage:expr),*], $compute:expr) => {
        match [$(&**$storage),*] {
            all if all.iter().all(|x| matches!(x, Storage::Cpu(CpuData::Float32(_)))) => {
                let all = all.map(|x| x.cpu_values::<f32>().unwrap_or_default());
                $compute(all)?.map(|x| Storage::Cpu(CpuData::Float32(x)))
            }
            all if all.iter().all(|x| matches!(x, Storage::Cpu(CpuData::Float64(_)))) => {
                let all = all.map(|x| x.cpu_values::<f64>().unwrap_or_default());
                $compute(all)?.map(|x| Storage::Cpu(CpuData::Float64(x)))
            }
            _ => return Err(TensorError("internal error: expected floats of one dtype".into())),
        }
    };
}

/// `y * weight + bias`, where `y` is the input with each `len` elements scaled to mean 0 and
/// variance 1. Each number of `weight` and `bias` belongs to a channel of `run` elements.
pub(crate) fn scaled_channels(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    (len, run): (usize, usize),
    eps: f64,
) -> Result<Tensor, TensorError> {
    let affine = ([&*weight.dense()?, &*bias.dense()?], run);
    let (output, [scales, means, rests, _]) =
        input.dense()?.normalize_rows(len, eps, Some(affine))?;
    unlinked(output, &input.shape)?.recorded(&[input, weight, bias], |_| {
        let rows = [scales.len()];
        let statistic = |storage: Storage| unlinked(storage, &rows);
        let saved = Box::new([
            autograd::save_with_result(input, weight)?,
            autograd::keep([statistic(scales)?, statistic(means)?])?,
            autograd::save(&statistic(rests)?)?,
        ]);
        Ok(Rule::ScaledChannels((len, run), eps, saved))
    })
}

/// `scaled_channels` from recorded operations.
pub(crate) fn channels_by_parts(
    inputs: &[Tensor],
    (len, run): (usize, usize),
    eps: f64,
) -> Result<Tensor, TensorError> {
    let [input, weight, bias] = inputs else {
        return Err(TensorError("internal error: expected three inputs".into()));
    };
    let rows = with_shape(input, &[input.numel() / len, len])?;
    let scale = rows.var_dims(&[1], 0.0, true)?.add_scalar(eps)?.sqrt()?;
    let rows = rows.sub(&rows.mean_dims(&[1], true)?)?.div(&scale)?;
    let channels = weight.numel();
    let images = with_shape(&rows, &[input.numel() / (channels * run), channels, run])?;
    let [weight, bias] = [weight, bias].map(|numbers| with_shape(numbers, &[channels, 1]));
    with_shape(&images.mul(&weight?)?.add(&bias?)?, &input.shape)
}

/// The gradients of the inputs of `scaled_channels`.
pub(crate) fn scaled_channels_gradients(
    gradient: &Tensor,
    saved: &[Saved; 3],
    (len, run): (usize, usize),
    retain_graph: bool,
) -> Result<Gradients, TensorError> {
    fn compute<T: Arith>(
        [gradient, input, scales, means, rests, weight]: [&[T]; 6],
        (len, run): (usize, usize),
    ) -> Result<[Vec<T>; 3], TensorError> {
        let (each, channels) = (len / run, weight.len());
        // For each channel of each image, the sums of the gradient, and of its products with `y`.
        let mut sums = reserve_zeroed(gradient.len() / run * 2)?;
        let size = (gradient.len(), len);
        let output = collect_rows(
            size,
            (&mut sums, each * 2),
            COSTLY,
            |first, output, sums| {
                for (row, sums) in sums.chunks_exact_mut(each * 2).enumerate() {
                    let row = first + row;
                    let (scale, mean, rest) = (scales[row], means[row], rests[row]);
                    let scaled = move |x: T| x.sub(mean).sub(rest).mul(scale);
                    let weights = &weight[row * each % channels..][..each];
                    let parts = gradient[row * len..][..len].chunks_exact(run);
                    let parts = parts.zip(input[row * len..][..len].chunks_exact(run));
                    let (mut moved, mut stretched) = (T::ZERO, T::ZERO);
                    let pairs = parts.clone().zip(weights).zip(sums.as_chunks_mut::<2>().0);
                    for (((gradient, input), &weight), sums) in pairs {
                        let sum = pairwise_sum(gradient);
                        let product = pairwise_sum_by(gradient, input, |g, x| g.mul(scaled(x)));
                        *sums = [sum, product];
                        moved = moved.add(weight.mul(sum));
                        stretched = stretched.add(weight.mul(product));
                    }
                    // Moving or stretching a whole row changes nothing, so remove those parts.
                    let (moved, stretched) = (moved.div_len(len), stretched.div_len(len));
                    for ((gradient, input), &weight) in parts.zip(weights) {
                        let pairs = gradient.iter().zip(input);
                        output.extend(pairs.map(move |(&g, &x)| {
                            let change = g.mul(weight).sub(moved);
                            change.sub(scaled(x).mul(stretched)).mul(scale)
                        }));
                    }
                }
            },
        )?;
        let total = |channel: usize, kind: usize| {
            let images = sums.iter().skip(channel * 2 + kind).step_by(channels * 2);
            pairwise_sum(&images.copied().collect::<Vec<_>>())
        };
        let for_weight = (0..channels).map(|channel| total(channel, 1)).collect();
        let for_bias = (0..channels).map(|channel| total(channel, 0)).collect();
        Ok([output, for_weight, for_bias])
    }
    let [input, weight] = take(&saved[0], retain_graph)?;
    let [scales, means] = take(&saved[1], retain_graph)?;
    let [rests, _] = take(&saved[2], retain_graph)?;
    let (input, weight) = (one(input)?, one(weight)?);
    let (a, b, c) = (&gradient.dense()?, &input.dense()?, &one(scales)?.dense()?);
    let (d, e, f) = (
        &one(means)?.dense()?,
        &one(rests)?.dense()?,
        &weight.dense()?,
    );
    let [output, for_weight, for_bias] =
        floats!([a, b, c, d, e, f], |all| compute(all, (len, run)));
    Ok(vec![
        Some(unlinked(output, &input.shape)?),
        Some(unlinked(for_weight, &weight.shape)?),
        Some(unlinked(for_bias, &weight.shape)?),
    ])
}

/// One step of a GRU: `input` and `state` are the products of the weights with the new input and
/// with `hidden`, and have three parts for the reset gate, the update gate and the new state. None
/// if the shapes or dtypes need the general operations.
pub fn gru_step(
    input: &Tensor,
    state: &Tensor,
    hidden: &Tensor,
) -> Result<Option<Tensor>, TensorError> {
    fn compute<T: Arith>(
        [input, state, hidden]: [&[T]; 3],
        width: usize,
    ) -> Result<[Vec<T>; 2], TensorError> {
        let mut gates = reserve_zeroed(input.len())?;
        let size = (hidden.len(), width);
        let output = collect_rows(
            size,
            (&mut gates, width * 3),
            COSTLY / 4,
            |first, output, gates| {
                for (row, gates) in gates.chunks_exact_mut(width * 3).enumerate() {
                    let row = first + row;
                    let input = &input[row * width * 3..][..width * 3];
                    let state = &state[row * width * 3..][..width * 3];
                    let hidden = &hidden[row * width..][..width];
                    let (open, new) = gates.split_at_mut(width * 2);
                    for ((gate, &x), &h) in open.iter_mut().zip(input).zip(state) {
                        *gate = T::ONE.div(T::ONE.add(x.add(h).neg().exp()));
                    }
                    let (reset, update) = open.split_at(width);
                    let parts = input[width * 2..].iter().zip(&state[width * 2..]);
                    for ((new, (&x, &h)), &reset) in new.iter_mut().zip(parts).zip(reset) {
                        *new = x.add(reset.mul(h)).tanh();
                    }
                    let parts = new.iter().zip(update).zip(hidden);
                    output
                        .extend(parts.map(|((&new, &update), &hidden)| {
                            new.sub(update.mul(new.sub(hidden)))
                        }));
                }
            },
        )?;
        Ok([output, gates])
    }
    let (Some((&width, batch)), Some((&wide, others))) =
        (hidden.shape.split_last(), input.shape.split_last())
    else {
        return Ok(None);
    };
    let dtype = hidden.dtype();
    let fits = Some(wide) == width.checked_mul(3)
        && batch == others
        && input.shape == state.shape
        && hidden.numel() > 0
        && dtype.is_float()
        && !dtype.is_half()
        && [input.dtype(), state.dtype()] == [dtype; 2];
    if !fits || [input, state, hidden].iter().any(|x| x.is_sparse()) {
        return Ok(None);
    }
    let (a, b, c) = (&input.dense()?, &state.dense()?, &hidden.dense()?);
    let [output, gates] = floats!([a, b, c], |all| compute(all, width));
    let result = unlinked(output, &hidden.shape)?.recorded(&[input, state, hidden], |_| {
        let gates = unlinked(gates, &input.shape)?;
        Ok(Rule::GruStep(Box::new([
            autograd::save_with_result(input, state)?,
            autograd::save_with_result(hidden, &gates)?,
        ])))
    })?;
    Ok(Some(result))
}

/// `gru_step` from recorded operations.
pub(crate) fn gru_by_parts(inputs: &[Tensor]) -> Result<Tensor, TensorError> {
    let [input, state, hidden] = inputs else {
        return Err(TensorError(
            "internal error: a step needs three inputs".into(),
        ));
    };
    let width = hidden.shape.last().map_or(0, |&width| width as isize);
    let part = |tensor: &Tensor, index: isize| {
        tensor.index(&[
            TensorIndex::Ellipsis,
            TensorIndex::Slice {
                start: Some(index * width),
                stop: Some((index + 1) * width),
                step: 1,
            },
        ])
    };
    let gate = |index| part(input, index)?.add(&part(state, index)?)?.sigmoid();
    let new = part(input, 2)?
        .add(&gate(0)?.mul(&part(state, 2)?)?)?
        .tanh()?;
    new.sub(&gate(1)?.mul(&new.sub(hidden)?)?)
}

/// The gradients of the inputs of `gru_step`.
pub(crate) fn gru_gradients(
    gradient: &Tensor,
    saved: &[Saved; 2],
    retain_graph: bool,
) -> Result<Gradients, TensorError> {
    fn compute<T: Arith>(
        [gradient, state, hidden, gates]: [&[T]; 4],
        width: usize,
    ) -> Result<[Vec<T>; 3], TensorError> {
        let mut for_state = reserve_zeroed(state.len())?;
        let size = (state.len(), width * 3);
        let second = (&mut for_state[..], width * 3);
        let for_input = collect_rows(size, second, COSTLY, |first, output, for_state| {
            for (row, to) in for_state.chunks_exact_mut(width * 3).enumerate() {
                let row = first + row;
                let gradient = &gradient[row * width..][..width];
                let hidden = &hidden[row * width..][..width];
                let state = &state[row * width * 3 + width * 2..][..width];
                let gates = &gates[row * width * 3..][..width * 3];
                let (reset, rest) = gates.split_at(width);
                let (update, new) = rest.split_at(width);
                let (for_reset, rest) = to.split_at_mut(width);
                let (for_update, for_new) = rest.split_at_mut(width);
                for index in 0..width {
                    let (g, c, u) = (gradient[index], new[index], update[index]);
                    for_new[index] = g.sub(g.mul(u)).mul(T::ONE.sub(c.mul(c)));
                    let change = hidden[index].sub(c);
                    for_update[index] = g.mul(change).mul(T::ONE.sub(u)).mul(u);
                }
                for index in 0..width {
                    let (r, change) = (reset[index], for_new[index].mul(state[index]));
                    for_reset[index] = change.mul(T::ONE.sub(r)).mul(r);
                }
                output.extend(to.iter().copied());
                // The part of the new state goes through the reset gate.
                for (to, &r) in to[width * 2..].iter_mut().zip(reset) {
                    *to = to.mul(r);
                }
            }
        })?;
        let for_hidden = collect(hidden.len(), COSTLY, |range| {
            range.map(|index| {
                let update = gates[index / width * width * 3 + width + index % width];
                gradient[index].mul(update)
            })
        })?;
        Ok([for_input, for_state, for_hidden])
    }
    let ([_, state], [hidden, gates]) = (
        take(&saved[0], retain_graph)?,
        take(&saved[1], retain_graph)?,
    );
    let (state, hidden, gates) = (one(state)?, one(hidden)?, one(gates)?);
    let width = hidden.shape.last().copied().unwrap_or(1);
    let (a, b) = (&gradient.dense()?, &state.dense()?);
    let (c, d) = (&hidden.dense()?, &gates.dense()?);
    let [for_input, for_state, for_hidden] = floats!([a, b, c, d], |all| compute(all, width));
    Ok(vec![
        Some(unlinked(for_input, &state.shape)?),
        Some(unlinked(for_state, &state.shape)?),
        Some(unlinked(for_hidden, &hidden.shape)?),
    ])
}

/// Which elements `gather` reads: the element in `column` of `row` of the result is at
/// `starts[row] + column * step + position * stride`.
pub(crate) struct Places {
    /// Positions in int64 below `size`, `width` for each row.
    pub(crate) positions: Arc<Storage>,
    pub(crate) starts: Vec<usize>,
    pub(crate) width: usize,
    pub(crate) step: usize,
    pub(crate) stride: usize,
    pub(crate) size: usize,
}

impl Places {
    fn positions(&self) -> &[i64] {
        self.positions.cpu_values().unwrap_or_default()
    }

    /// The elements of the row follow each other, so a position is one in a slice.
    fn in_lines(&self) -> bool {
        (self.step, self.stride) == (0, 1)
    }

    /// The first position that is out of range.
    pub(crate) fn wrong(&self) -> i64 {
        let mut positions = self.positions().iter().copied();
        let wrong = positions.find(|&position| position as u64 >= self.size as u64);
        wrong.unwrap_or(0)
    }

    /// All places in the order of the result. Only right after `read` has checked them.
    pub(crate) fn offsets(&self) -> Vec<usize> {
        let rows = self.positions().chunks_exact(self.width.max(1));
        let place = |start: usize, column: usize, position: i64| {
            start + column * self.step + position as usize * self.stride
        };
        let rows = rows.zip(&self.starts).flat_map(|(row, &start)| {
            let row = row.iter().enumerate();
            row.map(move |(column, &position)| place(start, column, position))
        });
        rows.collect()
    }

    /// The elements. None if a position is out of range.
    pub(crate) fn read<T: crate::Element>(
        &self,
        input: &[T],
    ) -> Result<Option<Vec<T>>, TensorError> {
        let (positions, width) = (self.positions(), self.width);
        let Some(&other) = input.first() else {
            return Ok(positions.is_empty().then(Vec::new));
        };
        let wrong = AtomicBool::new(false);
        let output = collect_rows(
            (positions.len(), width),
            no_output(),
            COSTLY,
            |first, output, _| {
                let mut fits = true;
                let rows = positions[first * width..][..output.len()].chunks_exact(width);
                for (row, &start) in rows.zip(&self.starts[first..]) {
                    if self.in_lines() {
                        let line = &input[start..start + self.size];
                        output.extend(row.iter().map(|&position| {
                            let found = line.get(position as usize);
                            fits &= found.is_some();
                            *found.unwrap_or(&other)
                        }));
                        continue;
                    }
                    output.extend(row.iter().enumerate().map(|(column, &position)| {
                        // Negative ones are too large as well.
                        if position as u64 >= self.size as u64 {
                            fits = false;
                            return other;
                        }
                        input[start + column * self.step + position as usize * self.stride]
                    }));
                }
                if !fits {
                    wrong.store(true, Ordering::Relaxed);
                }
            },
        )?;
        Ok((!wrong.into_inner()).then_some(output))
    }

    /// The reverse of `read`: adds `values` to `len` zeros.
    pub(crate) fn add<T: Arith>(&self, values: &[T], len: usize) -> Result<Vec<T>, TensorError> {
        let (positions, width) = (self.positions(), self.width);
        let mut output = reserve_zeroed(len)?;
        let size = self.size;
        let mut starts = self.starts.iter().enumerate();
        // Each line of the result belongs to one row, so the threads can share them.
        if self.in_lines() && size > 0 && starts.all(|(row, &start)| start == row * size) {
            // Work for each element of the output.
            let grain = COSTLY.saturating_mul(size) / width.max(1);
            let used: &mut [T] = &mut output[..self.starts.len() * size];
            for_rows(
                (used, size),
                no_output(),
                grain.max(1),
                |first, output, _| {
                    for (row, line) in output.chunks_exact_mut(size).enumerate() {
                        let row = (first + row) * width;
                        let pairs = positions[row..row + width]
                            .iter()
                            .zip(&values[row..row + width]);
                        for (&position, &value) in pairs {
                            let sum = &mut line[position as usize];
                            *sum = sum.add(value);
                        }
                    }
                },
            );
            return Ok(output);
        }
        for (row, &start) in self.starts.iter().enumerate() {
            let range = row * width..(row + 1) * width;
            let pairs = positions[range.clone()].iter().zip(&values[range]);
            for (column, (&position, &value)) in pairs.enumerate() {
                let place = start + column * self.step + position as usize * self.stride;
                output[place] = output[place].add(value);
            }
        }
        Ok(output)
    }
}
