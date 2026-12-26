//! Exact updates after an edit, for a small GPT whose letters look back only a few letters.
//!
//! ```sh
//! cargo run --release --example edits
//! ```
//!
//! In every block, a letter sees itself and the `WINDOW - 1` letters before it. It knows how far
//! away they are, but not where they are in the text. So an edit can change only the letters up
//! to `BLOCKS * (WINDOW - 1)` after it; all others keep their numbers and just move. `Text` keeps
//! the numbers of every letter and computes only the changed ones again. The result is bit for
//! bit what a computation from scratch gives.
//!
//! The weights are random, because neither the exactness nor the time depends on training.

use rustorch::{DType, Tensor, TensorError, TensorIndex, embedding, layer_norm, linear};
use std::hint::black_box;
use std::iter::repeat_n;
use std::time::Instant;

const LETTERS: usize = 65;
const WIDTH: usize = 64;
const HEADS: usize = 4;
const HEAD: usize = WIDTH / HEADS;
const BLOCKS: usize = 3;
const WINDOW: usize = 16;

type Result<T> = std::result::Result<T, TensorError>;

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.cpu_values().expect("a float32 tensor")
}

/// Random numbers around `middle`.
fn random(shape: &[usize], middle: f32, spread: f32) -> Result<Tensor> {
    let numbers = values(&Tensor::randn(shape.to_vec(), DType::Float32)?);
    let numbers = numbers.iter().map(|x| middle + spread * x).collect();
    Tensor::from_vec::<f32>(numbers, shape.to_vec())
}

/// A layer as tensors, and as plain numbers for one letter at a time.
struct Layer {
    weight: Tensor,
    bias: Tensor,
    /// For `Linear`: the weights of each input together.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

impl Layer {
    fn linear(inputs: usize, outputs: usize) -> Result<Self> {
        let weight = random(&[outputs, inputs], 0.0, (inputs as f32).sqrt().recip())?;
        let bias = random(&[outputs], 0.0, 0.1)?;
        Ok(Self {
            weights: values(&weight.t()?.contiguous()?),
            biases: values(&bias),
            weight,
            bias,
        })
    }

    fn norm() -> Result<Self> {
        let (weight, bias) = (random(&[WIDTH], 1.0, 0.1)?, random(&[WIDTH], 0.0, 0.1)?);
        Ok(Self {
            weights: values(&weight),
            biases: values(&bias),
            weight,
            bias,
        })
    }

    /// `Linear` for one letter. The order of the additions never depends on the rest of the
    /// text, unlike in a matrix product; without this, the last bits would differ.
    fn apply_linear(&self, input: &[f32], output: &mut [f32]) {
        output.copy_from_slice(&self.biases);
        for (x, weights) in input.iter().zip(self.weights.chunks_exact(output.len())) {
            add_scaled(output, weights, *x);
        }
    }

    /// `LayerNorm` for one letter.
    fn apply_norm(&self, input: &[f32]) -> [f32; WIDTH] {
        let mean = input.iter().sum::<f32>() / WIDTH as f32;
        let squares = input.iter().map(|x| (x - mean) * (x - mean));
        let deviation = (squares.sum::<f32>() / WIDTH as f32 + 1e-5).sqrt();
        std::array::from_fn(|i| (input[i] - mean) / deviation * self.weights[i] + self.biases[i])
    }

    fn linear_tensor(&self, input: &Tensor) -> Result<Tensor> {
        linear(input, &self.weight, Some(&self.bias))
    }

    fn norm_tensor(&self, input: &Tensor) -> Result<Tensor> {
        layer_norm(input, &[WIDTH], Some(&self.weight), Some(&self.bias), 1e-5)
    }
}

fn add_scaled(sums: &mut [f32], values: &[f32], factor: f32) {
    for (sum, value) in sums.iter_mut().zip(values) {
        *sum += value * factor;
    }
}

struct Block {
    norm1: Layer,
    query_key_value: Layer,
    /// `HEADS` numbers for each distance, added to the scores of the attention.
    distances: Vec<f32>,
    output: Layer,
    norm2: Layer,
    up: Layer,
    down: Layer,
}

impl Block {
    fn new() -> Result<Self> {
        Ok(Self {
            norm1: Layer::norm()?,
            query_key_value: Layer::linear(WIDTH, 3 * WIDTH)?,
            distances: values(&random(&[WINDOW, HEADS], 0.0, 0.5)?),
            output: Layer::linear(WIDTH, WIDTH)?,
            norm2: Layer::norm()?,
            up: Layer::linear(WIDTH, 4 * WIDTH)?,
            down: Layer::linear(4 * WIDTH, WIDTH)?,
        })
    }

    /// What the last letter of `seen` collects from all of them. Each has a query, a key and a
    /// value.
    fn attend(&self, seen: &[f32]) -> [f32; WIDTH] {
        let mut result = [0.0; WIDTH];
        let letters = seen.as_chunks::<{ 3 * WIDTH }>().0;
        let count = letters.len();
        for (head, result) in result.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
            let part = |letter: &'_ [f32], kind: usize| -> [f32; HEAD] {
                std::array::from_fn(|i| letter[kind * WIDTH + head * HEAD + i])
            };
            let query = part(&letters[count - 1], 0);
            let mut shares = [0.0_f32; WINDOW];
            for (index, (share, letter)) in shares.iter_mut().zip(letters).enumerate() {
                let products = query.iter().zip(part(letter, 1)).map(|(q, k)| q * k);
                let distance = self.distances[(count - 1 - index) * HEADS + head];
                *share = products.sum::<f32>() / (HEAD as f32).sqrt() + distance;
            }
            let shares = &mut shares[..count];
            let largest = shares.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            shares.iter_mut().for_each(|x| *x = (*x - largest).exp());
            let sum: f32 = shares.iter().sum();
            for (share, letter) in shares.iter().zip(letters) {
                add_scaled(result, &part(letter, 2), share / sum);
            }
        }
        result
    }
}

/// `GELU` with `approximate="tanh"`.
fn gelu(x: f32) -> f32 {
    let factor = std::f32::consts::FRAC_2_PI.sqrt();
    0.5 * x * (1.0 + (factor * (x + 0.044_715 * x * x * x)).tanh())
}

struct Model {
    letters: Tensor,
    letter_values: Vec<f32>,
    blocks: Vec<Block>,
    norm: Layer,
    output: Layer,
}

impl Model {
    fn new() -> Result<Self> {
        let letters = random(&[LETTERS, WIDTH], 0.0, 1.0)?;
        Ok(Self {
            letter_values: values(&letters),
            letters,
            blocks: (0..BLOCKS).map(|_| Block::new()).collect::<Result<_>>()?,
            norm: Layer::norm()?,
            output: Layer::linear(WIDTH, LETTERS)?,
        })
    }

    /// The same model written with Rustorch's tensors, the usual way: the whole text at once.
    fn scores_with_tensors(&self, letters: &[usize]) -> Result<Vec<f32>> {
        let len = letters.len();
        let numbers = letters.iter().map(|&letter| letter as i64).collect();
        let mut x = embedding(&Tensor::from_vec::<i64>(numbers, vec![len])?, &self.letters)?;
        for block in &self.blocks {
            // The numbers of the distances, and -inf where a letter cannot look.
            let distances = (0..HEADS * len * len).map(|i| {
                let (head, at, seen) = (i / (len * len), i / len % len, i % len);
                match at.checked_sub(seen) {
                    Some(distance @ 0..WINDOW) => block.distances[distance * HEADS + head],
                    _ => f32::NEG_INFINITY,
                }
            });
            let distances = Tensor::from_vec::<f32>(distances.collect(), vec![HEADS, len, len])?;
            let parts = block
                .query_key_value
                .linear_tensor(&block.norm1.norm_tensor(&x)?)?;
            let parts = parts.reshape(&[len as isize, 3, HEADS as isize, HEAD as isize])?;
            let parts = parts.permute(&[1, 2, 0, 3])?;
            let part = |kind| parts.index(&[TensorIndex::Select(kind)]);
            let scores = part(0)?.matmul(&part(1)?.transpose(-2, -1)?)?;
            let scores = scores.div_scalar((HEAD as f64).sqrt())?.add(&distances)?;
            let collected = scores.softmax(-1)?.matmul(&part(2)?)?;
            let collected = collected
                .permute(&[1, 0, 2])?
                .reshape(&[len as isize, -1])?;
            x = x.add(&block.output.linear_tensor(&collected)?)?;
            let hidden = block
                .up
                .linear_tensor(&block.norm2.norm_tensor(&x)?)?
                .gelu(true)?;
            x = x.add(&block.down.linear_tensor(&hidden)?)?;
        }
        Ok(values(
            &self.output.linear_tensor(&self.norm.norm_tensor(&x)?)?,
        ))
    }
}

/// `size` numbers for each letter of a text.
#[derive(Clone)]
struct Table {
    size: usize,
    numbers: Vec<f32>,
}

impl Table {
    fn new(size: usize) -> Self {
        let numbers = Vec::new();
        Self { size, numbers }
    }

    fn rows(&self, from: usize, to: usize) -> &[f32] {
        &self.numbers[from * self.size..to * self.size]
    }

    fn row_mut(&mut self, at: usize) -> &mut [f32] {
        &mut self.numbers[at * self.size..][..self.size]
    }

    /// Replace the rows of `removed` letters by `inserted` empty ones.
    fn splice(&mut self, at: usize, removed: usize, inserted: usize) {
        let range = at * self.size..(at + removed) * self.size;
        self.numbers
            .splice(range, repeat_n(0.0, inserted * self.size));
    }
}

/// A text with everything the model has computed for it.
struct Text<'a> {
    model: &'a Model,
    letters: Vec<usize>,
    /// The input of each block, and the output of the last one.
    states: Vec<Table>,
    /// The queries, keys and values of each block.
    parts: Vec<Table>,
    /// How likely each letter comes next.
    scores: Table,
}

impl<'a> Text<'a> {
    fn new(model: &'a Model, letters: &[usize]) -> Self {
        let mut text = Self {
            model,
            letters: Vec::new(),
            states: vec![Table::new(WIDTH); BLOCKS + 1],
            parts: vec![Table::new(3 * WIDTH); BLOCKS],
            scores: Table::new(LETTERS),
        };
        text.edit(0, 0, letters);
        text
    }

    fn tables(&mut self) -> impl Iterator<Item = &mut Table> {
        let tables = self.states.iter_mut().chain(&mut self.parts);
        tables.chain([&mut self.scores])
    }

    /// Replace `removed` letters by `inserted`, and compute only what this can change.
    fn edit(&mut self, at: usize, removed: usize, inserted: &[usize]) {
        self.letters
            .splice(at..at + removed, inserted.iter().copied());
        self.tables()
            .for_each(|table| table.splice(at, removed, inserted.len()));
        self.compute(at, at + inserted.len());
    }

    /// Compute what depends on the letters `from..to`, or on letters removed before `from`.
    fn compute(&mut self, from: usize, mut to: usize) {
        let model = self.model;
        for at in from..to {
            let letter = &model.letter_values[self.letters[at] * WIDTH..][..WIDTH];
            self.states[0].row_mut(at).copy_from_slice(letter);
        }
        let mut hidden = [0.0; 4 * WIDTH];
        let mut change = [0.0; WIDTH];
        for (index, block) in model.blocks.iter().enumerate() {
            let [input, output] = &mut self.states[index..index + 2] else {
                unreachable!("every block has an input and an output")
            };
            let parts = &mut self.parts[index];
            for at in from..to {
                let normed = block.norm1.apply_norm(input.rows(at, at + 1));
                block
                    .query_key_value
                    .apply_linear(&normed, parts.row_mut(at));
            }
            // In each block, the change reaches the letters that still see a changed one.
            to = (to + WINDOW - 1).min(self.letters.len());
            for at in from..to {
                let seen = parts.rows((at + 1).saturating_sub(WINDOW), at + 1);
                block.output.apply_linear(&block.attend(seen), &mut change);
                let state = output.row_mut(at);
                state.copy_from_slice(input.rows(at, at + 1));
                add_scaled(state, &change, 1.0);
                block
                    .up
                    .apply_linear(&block.norm2.apply_norm(state), &mut hidden);
                hidden.iter_mut().for_each(|x| *x = gelu(*x));
                block.down.apply_linear(&hidden, &mut change);
                add_scaled(state, &change, 1.0);
            }
        }
        for at in from..to {
            let normed = model.norm.apply_norm(self.states[BLOCKS].rows(at, at + 1));
            model.output.apply_linear(&normed, self.scores.row_mut(at));
        }
    }

    /// Fails unless every number has the same bits as in a computation from scratch.
    fn check(&mut self) {
        let mut scratch = Text::new(self.model, &self.letters.clone());
        for (table, expected) in self.tables().zip(scratch.tables()) {
            let bits =
                |table: &Table| -> Vec<u32> { table.numbers.iter().map(|x| x.to_bits()).collect() };
            assert!(bits(table) == bits(expected), "the update is not exact");
        }
    }
}

/// Random whole numbers for the letters and the places of the edits (xorshift).
struct Dice(u64);

impl Dice {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 33) as usize % end
    }

    fn letters(&mut self, count: usize) -> Vec<usize> {
        (0..count).map(|_| self.below(LETTERS)).collect()
    }
}

/// The shortest of several runs, in milliseconds.
fn time(runs: usize, mut run: impl FnMut()) -> f64 {
    let times = (0..runs).map(|_| {
        let start = Instant::now();
        run();
        start.elapsed().as_secs_f64() * 1e3
    });
    times.fold(f64::INFINITY, f64::min)
}

fn main() -> Result<()> {
    rustorch::manual_seed(0);
    // One thread everywhere, so that only the amount of work counts.
    rustorch::set_num_threads(1)?;
    let model = Model::new()?;
    let mut dice = Dice(1);
    println!(
        "An edit reaches {} letters. Milliseconds after inserting",
        BLOCKS * (WINDOW - 1)
    );
    println!("a letter in the middle of the text, on one thread:\n");
    println!("letters   whole text   all after the edit   only what changed");
    for len in [100, 1_000, 10_000] {
        let letters = dice.letters(len);
        let mut text = Text::new(&model, &letters);
        let whole = time(5, || drop(black_box(Text::new(&model, &letters))));
        // What a model without a window has to do, even if it remembers all earlier letters.
        let after = time(5, || text.compute(len / 2, len));
        let mut shortest = f64::INFINITY;
        for _ in 0..50 {
            let letter = dice.letters(1);
            shortest = shortest.min(time(1, || text.edit(len / 2, 0, &letter)));
            text.edit(len / 2, 1, &[]);
        }
        text.check();
        println!("{len:7} {whole:12.2} {after:20.2} {shortest:19.2}");
    }
    let letters = dice.letters(1_000);
    let tensors = time(3, || drop(black_box(model.scores_with_tensors(&letters))));
    println!("\nThe whole text of 1000 letters with Rustorch's tensors: {tensors:.2}");
    Ok(())
}

#[test]
fn edits_are_exact() {
    let model = Model::new().unwrap();
    let mut dice = Dice(2);
    let mut text = Text::new(&model, &dice.letters(60));
    for _ in 0..60 {
        let len = text.letters.len();
        // Often at the very start or end.
        let at = [0, len, dice.below(len + 1), dice.below(len + 1)][dice.below(4)];
        let removed = dice.below(4).min(len - at);
        let count = dice.below(4);
        text.edit(at, removed, &dice.letters(count));
        text.check();
    }
    text.edit(0, text.letters.len(), &[]);
    text.check();
    text.edit(0, 0, &[1, 2, 3]);
    text.check();
}

#[test]
fn equals_the_model_made_of_tensors() {
    let model = Model::new().unwrap();
    let letters = Dice(3).letters(80);
    let expected = model.scores_with_tensors(&letters).unwrap();
    let scores = Text::new(&model, &letters).scores.numbers;
    assert_eq!(scores.len(), expected.len());
    assert!(
        scores
            .iter()
            .zip(&expected)
            .all(|(a, b)| (a - b).abs() < 1e-4)
    );
}

#[test]
fn an_edit_reaches_no_farther_than_the_window_allows() {
    let model = Model::new().unwrap();
    let letters = Dice(4).letters(200);
    let before = Text::new(&model, &letters).scores;
    let mut changed = letters.clone();
    changed[50] = (changed[50] + 1) % LETTERS;
    let after = Text::new(&model, &changed).scores;
    let differs = |&at: &usize| before.rows(at, at + 1) != after.rows(at, at + 1);
    let last = (0..200).filter(differs).max().unwrap();
    assert_eq!(last, 50 + BLOCKS * (WINDOW - 1));
}
