//! Random tensors that match PyTorch's CPU generator for the same seed.

use crate::backend::reserve;
use crate::{DType, Element, Tensor, TensorError, layout};
use std::f64::consts::PI;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::{Mutex, MutexGuard, PoisonError};

const N: usize = 624;

/// The 32-bit Mersenne Twister (MT19937), which PyTorch uses on the CPU.
pub(crate) struct Generator {
    state: [u32; N],
    /// The numbers made from `state`, of which `next` is the first one not used yet.
    ready: [u32; N],
    next: usize,
    /// Only used by `pairs`.
    split_pair: [u32; 2],
    /// `normal` makes two samples at a time and keeps the second for the next call.
    spare_normal: Option<f64>,
}

impl Generator {
    /// Like PyTorch, only the lower 32 bits of the seed matter.
    pub(crate) fn new(seed: u64) -> Self {
        let mut state = [seed as u32; N];
        for i in 1..N {
            let previous = state[i - 1];
            state[i] = (previous ^ (previous >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(i as u32);
        }
        Self {
            state,
            ready: [0; N],
            next: N,
            split_pair: [0; 2],
            spare_normal: None,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.next == N {
            self.refill();
        }
        self.next += 1;
        self.ready[self.next - 1]
    }

    /// The next 1 to `len` pairs of numbers.
    fn pairs(&mut self, len: usize) -> &[[u32; 2]] {
        if self.next == N {
            self.refill();
        } else if self.next == N - 1 {
            // This pair starts with the last number of one round and ends with the next round.
            let first = self.next_u32();
            self.refill();
            self.next = 1;
            self.split_pair = [first, self.ready[0]];
            return std::slice::from_ref(&self.split_pair);
        }
        let start = self.next;
        let pairs = self.ready[start..].as_chunks::<2>().0;
        let pairs = &pairs[..pairs.len().min(len)];
        self.next += 2 * pairs.len();
        pairs
    }

    /// Calculate the next N numbers. The loops have no branches and no wrap-around, so that the
    /// compiler uses vector instructions.
    fn refill(&mut self) {
        const M: usize = 397;
        let twist = |high: u32, low: u32| {
            let bits = (high & 0x8000_0000) | (low & 0x7fff_ffff);
            (bits >> 1) ^ ((bits & 1).wrapping_neg() & 0x9908_b0df)
        };
        let state = &mut self.state;
        for i in 0..N - M {
            state[i] = state[i + M] ^ twist(state[i], state[i + 1]);
        }
        // These use numbers from the first loop, in two parts that do not read what they write.
        for i in N - M..2 * (N - M) {
            state[i] = state[i + M - N] ^ twist(state[i], state[i + 1]);
        }
        for i in 2 * (N - M)..N - 1 {
            state[i] = state[i + M - N] ^ twist(state[i], state[i + 1]);
        }
        state[N - 1] = state[M - 1] ^ twist(state[N - 1], state[0]);
        self.temper();
        self.next = 0;
    }

    /// Make the numbers that are ready from the state.
    fn temper(&mut self) {
        for (ready, &bits) in self.ready.iter_mut().zip(&self.state) {
            let bits = bits ^ (bits >> 11);
            let bits = bits ^ ((bits << 7) & 0x9d2c_5680);
            let bits = bits ^ ((bits << 15) & 0xefc6_0000);
            *ready = bits ^ (bits >> 18);
        }
    }

    /// Everything that decides the next numbers, as whole numbers.
    #[cfg(feature = "python")]
    fn state(&self) -> Vec<i64> {
        let mut state: Vec<i64> = self.state.iter().map(|&bits| i64::from(bits)).collect();
        let spare = self.spare_normal.unwrap_or_default().to_bits() as i64;
        state.extend([
            self.next as i64,
            i64::from(self.spare_normal.is_some()),
            spare,
        ]);
        state
    }

    /// The generator with this `state`; None if it is not one.
    #[cfg(feature = "python")]
    fn from_state(state: &[i64]) -> Option<Self> {
        let (bits, rest) = state.split_at_checked(N)?;
        let &[next, has_spare, spare] = rest else {
            return None;
        };
        let mut result = Self::new(0);
        for (to, &bits) in result.state.iter_mut().zip(bits) {
            *to = u32::try_from(bits).ok()?;
        }
        result.temper();
        result.next = usize::try_from(next).ok().filter(|&next| next <= N)?;
        result.spare_normal = (has_spare != 0).then_some(f64::from_bits(spare as u64));
        Some(result)
    }

    /// Uniform in [0, 1), with the 24 bits that a float32 holds exactly.
    fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() & ((1 << 24) - 1)) as f32 / (1u32 << 24) as f32
    }

    /// Uniform in [0, 1), with the 53 bits that a float64 holds exactly.
    fn uniform_f64(&mut self) -> f64 {
        let bits = u64::from(self.next_u32()) << 32 | u64::from(self.next_u32());
        (bits & ((1 << 53) - 1)) as f64 / (1u64 << 53) as f64
    }

    /// A whole number below `range`.
    fn below(&mut self, range: u64) -> u64 {
        // PyTorch uses 64 bits once 32 would make some numbers noticeably more likely.
        if range >= 1 << 28 {
            (u64::from(self.next_u32()) << 32 | u64::from(self.next_u32())) % range
        } else {
            u64::from(self.next_u32()) % range
        }
    }

    fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let angle = 2.0 * PI * self.uniform_f64();
        let radius = (-2.0 * (-self.uniform_f64()).ln_1p()).sqrt();
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }

    fn uniforms<T>(
        &mut self,
        len: usize,
        uniform: fn(&mut Self) -> T,
    ) -> Result<Vec<T>, TensorError> {
        let mut values = reserve(len)?;
        values.extend((0..len).map(|_| uniform(self)));
        Ok(values)
    }

    /// Standard normal samples, made in blocks of 16 as PyTorch does for 16 or more.
    fn normals<T: Copy>(
        &mut self,
        len: usize,
        uniform: fn(&mut Self) -> T,
        from_f64: fn(f64) -> T,
        box_muller: fn(T, T) -> (T, T),
    ) -> Result<Vec<T>, TensorError> {
        if len < 16 {
            return Ok((0..len).map(|_| from_f64(self.normal())).collect());
        }
        let transform = |block: &mut [T]| {
            for i in 0..8 {
                (block[i], block[i + 8]) = box_muller(block[i], block[i + 8]);
            }
        };
        let mut values = self.uniforms(len, uniform)?;
        let (blocks, rest) = values.as_chunks_mut::<16>();
        blocks.iter_mut().for_each(|block| transform(block));
        if !rest.is_empty() {
            // The last 16 values are made again, replacing some finished ones.
            let last = &mut values[len - 16..];
            last.iter_mut().for_each(|value| *value = uniform(self));
            transform(last);
        }
        Ok(values)
    }
}

static GENERATOR: Mutex<Option<Generator>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, Option<Generator>> {
    GENERATOR.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A generator of its own, which several threads may use.
#[cfg(feature = "python")]
pub(crate) type OwnGenerator = std::sync::Arc<Mutex<Generator>>;

#[cfg(feature = "python")]
thread_local! {
    /// Takes the place of the shared generator in this thread.
    static OWN: std::cell::RefCell<Option<OwnGenerator>> = const { std::cell::RefCell::new(None) };
}

/// Draw the random numbers of this thread from `generator`; None for the shared one again.
#[cfg(feature = "python")]
pub(crate) fn use_generator(generator: Option<OwnGenerator>) {
    OWN.set(generator);
}

/// Run `body` with the generator of this thread, or with the one that all threads share,
/// seeding that randomly on first use.
fn with_generator<R>(body: impl FnOnce(&mut Generator) -> R) -> R {
    #[cfg(feature = "python")]
    if let Some(own) = OWN.with_borrow(Clone::clone) {
        return body(&mut own.lock().unwrap_or_else(PoisonError::into_inner));
    }
    body(lock().get_or_insert_with(|| Generator::new(RandomState::new().build_hasher().finish())))
}

/// The state of the generator that this thread uses.
#[cfg(feature = "python")]
pub(crate) fn generator_state() -> Vec<i64> {
    with_generator(|generator| generator.state())
}

/// Continue with a state from `generator_state`.
#[cfg(feature = "python")]
pub(crate) fn set_generator_state(state: &[i64]) -> Result<(), TensorError> {
    let new = Generator::from_state(state)
        .ok_or_else(|| TensorError("this is not the state of a random generator".into()))?;
    with_generator(|generator| *generator = new);
    Ok(())
}

/// Restart the random numbers of `rand` and `randn` from `seed`.
pub fn manual_seed(seed: u64) {
    *lock() = Some(Generator::new(seed));
}

pub(crate) fn check_probability(p: f64) -> Result<(), TensorError> {
    if (0.0..=1.0).contains(&p) {
        return Ok(());
    }
    Err(TensorError(format!(
        "dropout probability has to be between 0 and 1, but got {p}"
    )))
}

fn float_error(name: &str) -> TensorError {
    TensorError(format!("{name} needs a float dtype"))
}

/// A seed for another generator.
#[cfg(feature = "python")]
pub(crate) fn random_seed() -> u64 {
    // PyTorch draws an int64 that is not negative.
    with_generator(|generator| generator.below(1 << 63))
}

impl Tensor {
    /// Uniform random numbers in [0, 1) of a float `dtype`.
    pub fn rand(shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        let len = layout(&shape)?.0;
        with_generator(|generator| match dtype {
            DType::Float32 => {
                Self::from_vec(generator.uniforms(len, Generator::uniform_f32)?, shape)
            }
            DType::Float64 => {
                Self::from_vec(generator.uniforms(len, Generator::uniform_f64)?, shape)
            }
            _ => Err(float_error("rand")),
        })
    }

    /// Uniform random numbers from `low` to `high`, like `torch.Tensor.uniform_`.
    pub(crate) fn uniform(
        shape: Vec<usize>,
        low: f64,
        high: f64,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let len = layout(&shape)?.0;
        // PyTorch's kernel also rounds the multiplication and addition only once.
        with_generator(|generator| match dtype {
            DType::Float32 => {
                let (low, high) = (low as f32, high as f32);
                let mut values = generator.uniforms(len, Generator::uniform_f32)?;
                for value in &mut values {
                    *value = value.mul_add(high - low, low);
                }
                Self::from_vec(values, shape)
            }
            DType::Float64 => {
                let mut values = generator.uniforms(len, Generator::uniform_f64)?;
                for value in &mut values {
                    *value = value.mul_add(high - low, low);
                }
                Self::from_vec(values, shape)
            }
            _ => Err(float_error("uniform")),
        })
    }

    /// Random int64 numbers from `low` up to but not including `high`.
    pub fn randint(low: i64, high: i64, shape: Vec<usize>) -> Result<Self, TensorError> {
        if low >= high {
            return Err(TensorError(format!(
                "random_ expects 'from' to be less than 'to', but got from={low} >= to={high}"
            )));
        }
        let len = layout(&shape)?.0;
        let range = high.abs_diff(low);
        let mut values = reserve(len)?;
        with_generator(|generator| {
            values.extend((0..len).map(|_| low.wrapping_add_unsigned(generator.below(range))));
        });
        Self::from_vec(values, shape)
    }

    /// The numbers from 0 to `len` - 1 in random order, from the given generator or
    /// from that of `manual_seed`.
    #[cfg(feature = "python")]
    pub(crate) fn randperm(len: usize) -> Result<Self, TensorError> {
        layout(&[len])?;
        let mut order = reserve(len)?;
        order.extend(0..len as i64);
        let shuffle = |generator: &mut Generator| {
            for index in 0..len.saturating_sub(1) {
                let left = (len - index) as u64;
                // PyTorch draws larger numbers only for lengths that need them.
                let other = if left <= u64::from(u32::MAX) && len < 1 << 32 {
                    u64::from(generator.next_u32()) % left
                } else {
                    generator.below(left)
                };
                order.swap(index, index + other as usize);
            }
        };
        with_generator(shuffle);
        Self::from_vec(order, vec![len])
    }

    /// Choose `num_samples` positions from each row of a 1-D or 2-D tensor, where each element
    /// is the weight of its position, like `torch.multinomial`. Without `replacement`, a row
    /// gives every position at most once.
    pub fn multinomial(&self, num_samples: usize, replacement: bool) -> Result<Self, TensorError> {
        self.validate()?;
        let (rows, choices) = match self.shape[..] {
            [choices] => (1, choices),
            [rows, choices] => (rows, choices),
            _ => return Err(TensorError("prob_dist must be 1 or 2 dim".into())),
        };
        let single = match self.dtype() {
            DType::Float32 => true,
            DType::Float64 => false,
            dtype => {
                return Err(TensorError(format!(
                    "multinomial only supports floating-point dtypes for input, got: {dtype}"
                )));
            }
        };
        if num_samples == 0 {
            return Err(TensorError("cannot sample n_sample <= 0 samples".into()));
        }
        if !replacement && num_samples > choices {
            return Err(TensorError(
                "cannot sample n_sample > prob_dist.size(-1) samples without replacement".into(),
            ));
        }
        let weights = self.to(DType::Float64)?.dense()?;
        let weights = weights
            .cpu_values::<f64>()
            .ok_or_else(|| TensorError("internal error: cannot read the weights".into()))?;
        if weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err(TensorError(
                "probability tensor contains either `inf`, `nan` or element < 0".into(),
            ));
        }
        let mut shape = self.shape.clone();
        shape[self.ndim() - 1] = num_samples;
        let len = layout(&shape)?.0;
        if rows > 0
            && (choices == 0
                || weights
                    .chunks_exact(choices)
                    .any(|row| row.iter().all(|&w| w == 0.0)))
        {
            return Err(TensorError(
                "invalid multinomial distribution (sum of probabilities <= 0)".into(),
            ));
        }
        // PyTorch calculates in the dtype of the weights.
        let round = |value: f64| {
            if single {
                f64::from(value as f32)
            } else {
                value
            }
        };
        let mut chosen = reserve(len)?;
        let mut row_values: Vec<f64> = reserve(choices)?;
        let mut order: Vec<usize> = reserve(choices)?;
        with_generator(|generator| {
            for row in weights.chunks_exact(choices.max(1)) {
                row_values.clear();
                if replacement && num_samples > 1 {
                    // Find random numbers in the running total of the weights.
                    let mut total = 0.0;
                    row_values.extend(row.iter().map(|&weight| {
                        total = round(total + weight);
                        total
                    }));
                    row_values
                        .iter_mut()
                        .for_each(|sum| *sum = round(*sum / total));
                    row_values[choices - 1] = 1.0;
                    chosen.extend((0..num_samples).map(|_| {
                        let uniform = generator.uniform_f64();
                        row_values.partition_point(|&sum| sum < uniform) as i64
                    }));
                } else {
                    // The largest weights after dividing by exponential random numbers.
                    row_values.extend(
                        row.iter().map(|&weight| {
                            round(weight / round(-(-generator.uniform_f64()).ln_1p()))
                        }),
                    );
                    order.clear();
                    order.extend(0..choices);
                    order.sort_by(|&a, &b| row_values[b].total_cmp(&row_values[a]));
                    chosen.extend(order[..num_samples].iter().map(|&position| position as i64));
                }
            }
        });
        Self::from_vec(chosen, shape)
    }

    /// A tensor of this shape that is `zero` with probability `p` and `factor` otherwise.
    fn mask<T: Element>(&self, p: f64, [zero, factor]: [T; 2]) -> Result<Self, TensorError> {
        let len = self.numel();
        let mut mask = reserve(len)?;
        with_generator(|generator| {
            while mask.len() < len {
                let pairs = generator.pairs(len - mask.len());
                // The same as comparing `uniform_f64` with 1 - p, but in whole numbers.
                let limit = ((1.0 - p) * (1u64 << 53) as f64).ceil() as u64;
                mask.extend(pairs.iter().map(|&[high, low]| {
                    let bits = (u64::from(high) << 32 | u64::from(low)) & ((1 << 53) - 1);
                    if bits < limit { factor } else { zero }
                }));
            }
        });
        Self::from_vec(mask, self.shape.clone())
    }

    /// While `training`, replace each element by 0 with probability `p` and divide the others by
    /// `1 - p`, like `torch.nn.functional.dropout`. Otherwise, or if `p` is 0, this is the same
    /// tensor again.
    pub fn dropout(&self, p: f64, training: bool) -> Result<Self, TensorError> {
        check_probability(p)?;
        self.validate()?;
        if !training || p == 0.0 || self.numel() == 0 {
            return Ok(self.alias());
        }
        self.require_float("dropout")?;
        if p == 1.0 {
            return self.mul_scalar(0.0);
        }
        let factor = 1.0 / (1.0 - p);
        let mask = match self.dtype() {
            DType::Float32 => self.mask(p, [0.0, factor as f32])?,
            _ => self.mask(p, [0.0, factor])?,
        };
        self.mul(&mask)
    }

    /// Normal random numbers with mean 0 and standard deviation 1, of a float `dtype`.
    pub fn randn(shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        let len = layout(&shape)?.0;
        with_generator(|generator| match dtype {
            DType::Float32 => Self::from_vec(
                generator.normals(
                    len,
                    Generator::uniform_f32,
                    |value| value as f32,
                    |u, v| {
                        let radius = (-2.0 * (1.0 - u).ln()).sqrt();
                        let angle = (2.0 * PI * f64::from(v)) as f32;
                        (radius * angle.cos(), radius * angle.sin())
                    },
                )?,
                shape,
            ),
            DType::Float64 => Self::from_vec(
                generator.normals(
                    len,
                    Generator::uniform_f64,
                    |value| value,
                    |u, v| {
                        let radius = (-2.0 * (1.0 - u).ln()).sqrt();
                        let angle = 2.0 * PI * v;
                        (radius * angle.cos(), radius * angle.sin())
                    },
                )?,
                shape,
            ),
            _ => Err(float_error("randn")),
        })
    }
}
