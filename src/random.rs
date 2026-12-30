//! Random tensors that match PyTorch's CPU generator for the same seed.

use crate::backend::reserve;
use crate::half::{Bf16, F16};
use crate::special::ln_gamma;
use crate::{DType, Element, Tensor, TensorError, layout};
use std::f64::consts::{FRAC_1_SQRT_2, PI};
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

    /// Uniform in [0, 1), with the 11 bits that a float16 holds exactly.
    fn uniform_f16(&mut self) -> f32 {
        (self.next_u32() & ((1 << 11) - 1)) as f32 / (1u32 << 11) as f32
    }

    /// Uniform in [0, 1), with the 8 bits that a bfloat16 holds exactly.
    fn uniform_bf16(&mut self) -> f32 {
        (self.next_u32() & ((1 << 8) - 1)) as f32 / (1u32 << 8) as f32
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

/// How to make f32 numbers in [0, 1) for a dtype that is not float64, or None for whole numbers.
fn single_uniform(dtype: DType) -> Option<fn(&mut Generator) -> f32> {
    match dtype {
        DType::Float16 => Some(Generator::uniform_f16),
        DType::BFloat16 => Some(Generator::uniform_bf16),
        DType::Float32 => Some(Generator::uniform_f32),
        _ => None,
    }
}

/// Two normal numbers from two uniform ones, where `round` follows each step.
fn normal_pair(u: f32, v: f32, round: fn(f32) -> f32) -> (f32, f32) {
    let radius = round((-2.0 * round(round(1.0 - u).ln())).sqrt());
    let angle = round((2.0 * PI * f64::from(v)) as f32);
    let part = |wave: f32| round(radius * round(wave));
    (part(angle.cos()), part(angle.sin()))
}

/// The shape of the parts of complex numbers with this shape.
fn with_parts(mut shape: Vec<usize>) -> Vec<usize> {
    shape.push(2);
    shape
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

/// A distribution whose samples need a varying number of random numbers. Each has one or two
/// parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    /// By shape, for the scale 1.
    Gamma,
    /// By rate.
    Poisson,
    /// By the number of tries and the probability.
    Binomial,
    /// By mean and spread.
    Normal,
}

/// The method of Marsaglia and Tsang.
fn gamma(generator: &mut Generator, shape: f64) -> f64 {
    if shape == 0.0 || !shape.is_finite() {
        return shape;
    }
    let mut scale = 1.0;
    let mut shape = shape;
    if shape < 1.0 {
        scale = (1.0 - generator.uniform_f64()).powf(1.0 / shape);
        shape += 1.0;
    }
    // PyTorch also rounds this third to float32.
    let d = shape - f64::from(1.0f32 / 3.0);
    let c = 1.0 / (9.0 * d).sqrt();
    // With nan, nothing would ever be accepted.
    if !(d.is_finite() && d > 0.0) {
        return f64::NAN;
    }
    loop {
        let x = generator.normal();
        let root = 1.0 + c * x;
        if root <= 0.0 {
            continue;
        }
        let cube = root * root * root;
        let uniform = 1.0 - generator.uniform_f64();
        let square = x * x;
        if uniform < 1.0 - 0.0331 * square * square
            || uniform.ln() < 0.5 * square + d * (1.0 - cube + cube.ln())
        {
            return scale * d * cube;
        }
    }
}

/// Hörmann's transformed rejection: numbers around `center`, until `accept` takes one. It gets the
/// number and the logarithm of the height there.
fn transformed_rejection(
    generator: &mut Generator,
    center: f64,
    [a, b, quick, height]: [f64; 4],
    mut accept: impl FnMut(f64, f64) -> bool,
) -> f64 {
    loop {
        let u = generator.uniform_f64() - 0.5;
        let v = generator.uniform_f64();
        let edge = 0.5 - u.abs();
        let k = ((2.0 * a / edge + b) * u + center).floor();
        if edge >= 0.07 && v <= quick {
            return k;
        }
        if k >= 0.0 && accept(k, (v * height / (a / (edge * edge) + b)).ln()) {
            return k;
        }
    }
}

fn poisson(generator: &mut Generator, rate: f64) -> f64 {
    if rate.is_nan() {
        return rate;
    }
    if rate >= 10.0 {
        let b = 0.931 + 2.53 * rate.sqrt();
        let shape = [
            -0.059 + 0.02483 * b,
            b,
            0.9277 - 3.6224 / (b - 2.0),
            1.1239 + 1.1328 / (b - 3.4),
        ];
        return transformed_rejection(generator, rate + 0.43, shape, |k, height| {
            height <= k * rate.ln() - rate - ln_gamma(k + 1.0)
        });
    }
    if rate == 0.0 {
        return 0.0;
    }
    let (limit, mut product, mut count) = ((-rate).exp(), 1.0, 0.0);
    loop {
        product *= generator.uniform_f64();
        if product <= limit {
            return count;
        }
        count += 1.0;
    }
}

/// The logarithm of `k!` without the large parts that `binomial` adds together.
fn stirling_rest(k: f64) -> f64 {
    let next = k + 1.0;
    if k < 10.0 {
        return ln_gamma(next) - (k + 0.5) * next.ln() + next - (2.0 * PI).ln() / 2.0;
    }
    let square = next * next;
    (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / 1260.0 / square) / square) / next
}

fn binomial(generator: &mut Generator, count: f64, probability: f64) -> f64 {
    if count.is_nan() || probability.is_nan() {
        return f64::NAN;
    }
    if probability > 0.5 && probability < 1.0 {
        return count - binomial(generator, count, 1.0 - probability);
    }
    if count <= 0.0 || probability <= 0.0 {
        return 0.0;
    }
    if probability >= 1.0 {
        return count;
    }
    if count * probability >= 10.0 {
        let spread = (count * probability * (1.0 - probability)).sqrt();
        let b = 1.15 + 2.53 * spread;
        let shape = [
            -0.0873 + 0.0248 * b + 0.01 * probability,
            b,
            0.92 - 4.2 / b,
            (2.83 + 5.1 / b) * spread,
        ];
        let middle = ((count + 1.0) * probability).floor();
        let odds = probability / (1.0 - probability);
        // These logarithms are small, so large counts do not lose their digits.
        let rest = |k: f64| stirling_rest(k) + stirling_rest(count - k);
        let left = |k: f64| count - k + 1.0;
        let top = (middle + 0.5) * ((middle + 1.0) / (odds * left(middle))).ln() + rest(middle);
        return transformed_rejection(generator, count * probability + 0.5, shape, |k, height| {
            k <= count
                && height
                    <= top - rest(k)
                        + (count + 1.0) * (left(middle) / left(k)).ln()
                        + (k + 0.5) * (odds * left(k) / (k + 1.0)).ln()
        });
    }
    // How many tries there are up to each success.
    let (base, mut tries, mut successes) = ((-probability).ln_1p(), 0.0, 0.0);
    loop {
        tries += (generator.uniform_f64().ln() / base).ceil();
        if tries > count {
            return successes;
        }
        successes += 1.0;
    }
}

impl Tensor {
    /// One sample for each element of the parameters, which are float64 and have the same shape.
    pub fn draw(kind: Draw, first: &Self, second: Option<&Self>) -> Result<Self, TensorError> {
        let second = second.unwrap_or(first);
        let wrong = || TensorError("the parameters must be float64 and share a shape".into());
        if first.shape != second.shape {
            return Err(wrong());
        }
        let (a, b) = (first.dense()?, second.dense()?);
        let a = a.cpu_values::<f64>().ok_or_else(wrong)?;
        let b = b.cpu_values::<f64>().ok_or_else(wrong)?;
        let mut samples = reserve(a.len())?;
        with_generator(|generator| {
            samples.extend(a.iter().zip(b).map(|(&a, &b)| match kind {
                Draw::Gamma => gamma(generator, a),
                Draw::Poisson => poisson(generator, a),
                Draw::Binomial => binomial(generator, a, b),
                Draw::Normal => generator.normal() * b + a,
            }));
        });
        Self::from_vec(samples, first.shape.clone())
    }

    /// Uniform random numbers in [0, 1) of a float `dtype`.
    /// The parts of complex numbers are such numbers.
    pub fn rand(shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        if dtype.is_complex() {
            return Self::rand(with_parts(shape), dtype.real())?.view_as_complex();
        }
        let len = layout(&shape)?.0;
        with_generator(|generator| match (dtype, single_uniform(dtype)) {
            (DType::Float64, _) => {
                Self::from_vec(generator.uniforms(len, Generator::uniform_f64)?, shape)
            }
            (_, Some(uniform)) => {
                Self::from_vec(generator.uniforms(len, uniform)?, shape)?.to(dtype)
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
        if dtype.is_complex() {
            let parts = [&shape[..], &[2]].concat();
            return Self::uniform(parts, low, high, dtype.real())?.view_as_complex();
        }
        let len = layout(&shape)?.0;
        // PyTorch's kernel also rounds the multiplication and addition only once.
        with_generator(|generator| match (dtype, single_uniform(dtype)) {
            (_, Some(uniform)) => {
                let round: fn(f32) -> f32 = match dtype {
                    DType::Float16 => |x| F16::from_f32(x).to_f32(),
                    DType::BFloat16 => |x| Bf16::from_f32(x).to_f32(),
                    _ => |x| x,
                };
                let (low, high) = (round(low as f32), round(high as f32));
                let width = round(high - low);
                let mut values = generator.uniforms(len, uniform)?;
                for value in &mut values {
                    *value = value.mul_add(width, low);
                }
                Self::from_vec(values, shape)?.to(dtype)
            }
            (DType::Float64, _) => {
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

    /// Random int64 numbers from 0 to the largest one of int32, or of int64 if `long`. PyTorch
    /// takes them directly from the bits of the generator.
    #[cfg(feature = "python")]
    pub(crate) fn random_bits(long: bool, shape: Vec<usize>) -> Result<Self, TensorError> {
        let len = layout(&shape)?.0;
        let mut values = reserve(len)?;
        with_generator(|generator| {
            values.extend((0..len).map(|_| {
                let first = i64::from(generator.next_u32() & 0x7fff_ffff);
                match long {
                    true => first << 32 | i64::from(generator.next_u32()),
                    false => first,
                }
            }));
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
            DType::Float64 => false,
            dtype if dtype.is_float() => true,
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

    /// The dimensions from the slowest to the fastest one in memory, and how to turn them back, if
    /// that is another order. PyTorch draws random numbers for a tensor in this order.
    pub(crate) fn memory_order(&self) -> Option<(Vec<isize>, Vec<isize>)> {
        let mut order: Vec<usize> = (0..self.ndim()).rev().collect();
        let slower = |one: usize, other: usize| {
            let (a, b) = (self.strides[one], self.strides[other]);
            let sizes = self.shape[one].cmp(&self.shape[other]);
            // A repeated dimension has no place of its own.
            if a == 0 || b == 0 {
                std::cmp::Ordering::Equal
            } else if a == b {
                sizes.max(std::cmp::Ordering::Equal)
            } else {
                a.cmp(&b)
            }
        };
        // The same steps as in PyTorch, because repeated dimensions make the result depend on them.
        for start in 1..order.len() {
            let mut place = start;
            for other in (0..start).rev() {
                match slower(order[other], order[place]) {
                    std::cmp::Ordering::Greater => {
                        order.swap(other, place);
                        place = other;
                    }
                    std::cmp::Ordering::Less => break,
                    std::cmp::Ordering::Equal => {}
                }
            }
        }
        order.reverse();
        let mut back = vec![0; order.len()];
        for (place, &dim) in order.iter().enumerate() {
            back[dim] = place as isize;
        }
        let same = order.is_sorted();
        (!same).then(|| (order.iter().map(|&dim| dim as isize).collect(), back))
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
        if let Some((order, back)) = self.memory_order() {
            return self.permute(&order)?.dropout(p, training)?.permute(&back);
        }
        let factor = 1.0 / (1.0 - p);
        let mask = match self.dtype() {
            DType::Float64 => self.mask(p, [0.0, factor])?,
            dtype => self.mask(p, [0.0, factor as f32])?.to(dtype)?,
        };
        self.mul(&mask)
    }

    /// Normal random numbers with mean 0 and standard deviation 1, of a float `dtype`.
    /// The parts of complex numbers have the variance 1/2.
    pub fn randn(shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        if dtype.is_complex() {
            let parts = Self::randn(with_parts(shape), dtype.real())?;
            return parts.mul_scalar(FRAC_1_SQRT_2)?.view_as_complex();
        }
        let len = layout(&shape)?.0;
        let pair: fn(f32, f32) -> (f32, f32) = match dtype {
            DType::Float16 => |u, v| normal_pair(u, v, |x| F16::from_f32(x).to_f32()),
            DType::BFloat16 => |u, v| normal_pair(u, v, |x| Bf16::from_f32(x).to_f32()),
            _ => |u, v| normal_pair(u, v, |x| x),
        };
        with_generator(|generator| match (dtype, single_uniform(dtype)) {
            (_, Some(uniform)) => Self::from_vec(
                generator.normals(len, uniform, |value| value as f32, pair)?,
                shape,
            )?
            .to(dtype),
            (DType::Float64, _) => Self::from_vec(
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
