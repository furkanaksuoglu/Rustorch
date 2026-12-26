//! The kernels that handle many numbers at once, at sizes that reach every loop in them, against
//! plain loops over the same numbers.

use rustorch::{Comparison, DType, Tensor, TensorIndex, embedding, layer_norm, manual_seed};

const SIZES: [usize; 9] = [1, 8, 31, 32, 33, 100, 512, 513, 1500];

fn numbers(len: usize) -> Vec<f64> {
    let number = |index: usize| ((index * 7919) % 1009) as f64 / 100.0 - 4.0;
    (0..len).map(number).collect()
}

fn tensor(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape.to_vec()).unwrap()
}

/// A tensor that collects gradients.
fn leaf(values: &[f64], shape: &[usize]) -> Tensor {
    let mut tensor = tensor(values, shape);
    tensor.set_requires_grad(true).unwrap();
    tensor
}

fn assert_close(got: &Tensor, expected: &[f64]) {
    let got = got.contiguous().unwrap().cpu_values::<f64>().unwrap();
    assert_eq!(got.len(), expected.len());
    for (got, expected) in got.iter().zip(expected) {
        assert!(
            (got - expected).abs() <= 1e-9 * expected.abs().max(1.0),
            "{got} {expected}"
        );
    }
}

#[test]
fn sums_and_extrema_of_every_length() {
    for len in SIZES {
        let values = numbers(len);
        let x = tensor(&values, &[len]);
        assert_close(&x.sum().unwrap(), &[values.iter().sum()]);
        assert_close(
            &x.amax().unwrap(),
            &[values.iter().copied().fold(f64::MIN, f64::max)],
        );
        assert_close(
            &x.amin().unwrap(),
            &[values.iter().copied().fold(f64::MAX, f64::min)],
        );
        // NaN wins at every position, and a largest number of 0 is found.
        for position in [0, len / 2, len - 1] {
            let mut values = values.clone();
            values[position] = f64::NAN;
            let x = tensor(&values, &[len]);
            assert!(x.amax().unwrap().cpu_values::<f64>().unwrap()[0].is_nan());
            assert!(x.amin().unwrap().cpu_values::<f64>().unwrap()[0].is_nan());
            let mut values = vec![-1.0; len];
            values[position] = 0.0;
            assert_close(&tensor(&values, &[len]).amax().unwrap(), &[0.0]);
        }
    }
}

#[test]
fn softmax_and_layer_norm_with_their_gradients() {
    for len in SIZES {
        let (values, weights) = (numbers(2 * len), numbers(2 * len + 3)[3..].to_vec());
        let (mut soft, mut soft_grad, mut log_grad) = (vec![], vec![], vec![]);
        let (mut norm, mut norm_grad) = (vec![], vec![]);
        for (row, w) in values.chunks(len).zip(weights.chunks(len)) {
            let total: f64 = row.iter().map(|x| x.exp()).sum();
            let y: Vec<f64> = row.iter().map(|x| x.exp() / total).collect();
            let dot: f64 = y.iter().zip(w).map(|(y, w)| y * w).sum();
            let sum: f64 = w.iter().sum();
            soft_grad.extend(y.iter().zip(w).map(|(y, w)| (w - dot) * y));
            log_grad.extend(y.iter().zip(w).map(|(y, w)| w - y * sum));
            soft.extend(y);

            let count = len as f64;
            let mean = row.iter().sum::<f64>() / count;
            let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count;
            let scale = 1.0 / (variance + 1e-3).sqrt();
            let y: Vec<f64> = row.iter().map(|x| (x - mean) * scale).collect();
            let dot = y.iter().zip(w).map(|(y, w)| y * w).sum::<f64>() / count;
            norm_grad.extend(
                y.iter()
                    .zip(w)
                    .map(|(y, w)| (w - sum / count - y * dot) * scale),
            );
            norm.extend(y);
        }
        let check = |function: &dyn Fn(&Tensor) -> Tensor, result: &[f64], gradient: &[f64]| {
            let x = leaf(&values, &[2, len]);
            let y = function(&x);
            assert_close(&y, result);
            y.mul(&tensor(&weights, &[2, len]))
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .unwrap();
            assert_close(&x.grad().unwrap(), gradient);
        };
        let log: Vec<f64> = soft.iter().map(|y| y.ln()).collect();
        check(&|x| x.softmax(-1).unwrap(), &soft, &soft_grad);
        check(&|x| x.log_softmax(-1).unwrap(), &log, &log_grad);
        let normalize = |x: &Tensor| layer_norm(x, &[len], None, None, 1e-3).unwrap();
        check(&normalize, &norm, &norm_grad);
    }
}

#[test]
fn where_with_one_number_on_either_side() {
    let values = numbers(100);
    let x = tensor(&values, &[100]);
    let positive = x.compare_scalar(0.0, Comparison::Gt).unwrap();
    let number = tensor(&[7.0], &[]);
    let pick = |yes: &dyn Fn(f64) -> f64, no: &dyn Fn(f64) -> f64| -> Vec<f64> {
        values
            .iter()
            .map(|&x| if x > 0.0 { yes(x) } else { no(x) })
            .collect()
    };
    let result = Tensor::where_cond(&positive, &x, &number).unwrap();
    assert_close(&result, &pick(&|x| x, &|_| 7.0));
    let result = Tensor::where_cond(&positive, &number, &x).unwrap();
    assert_close(&result, &pick(&|_| 7.0, &|x| x));
}

#[test]
fn copies_into_and_out_of_views_with_steps() {
    let values = numbers(35);
    let x = tensor(&values, &[5, 7]);
    let turned: Vec<f64> = (0..35)
        .map(|index| values[index % 5 * 7 + index / 5])
        .collect();
    assert_close(&x.t().unwrap(), &turned);

    let target = Tensor::zeros_dtype(vec![7, 5], DType::Float64).unwrap();
    let every = TensorIndex::Slice {
        start: None,
        stop: None,
        step: 1,
    };
    target.t().unwrap().set_index(&[every], &x).unwrap();
    assert_close(&target, &turned);
}

#[test]
fn embedding_of_views_and_repeated_rows() {
    let values = numbers(12);
    let ids = Tensor::from_vec(vec![2i64, 0, 2], vec![3]).unwrap();
    let table = leaf(&values, &[3, 4]);
    let found = embedding(&ids, &table).unwrap();
    assert_close(
        &found,
        &[&values[8..12], &values[0..4], &values[8..12]].concat(),
    );
    found.sum().unwrap().backward().unwrap();
    let ones_and_twos = [[1.0; 4], [0.0; 4], [2.0; 4]].concat();
    assert_close(&table.grad().unwrap(), &ones_and_twos);

    let table = leaf(&values, &[4, 3]);
    let found = embedding(&ids, &table.t().unwrap()).unwrap();
    let expected: Vec<f64> = (0..12)
        .map(|i| values[i % 4 * 3 + [2, 0, 2][i / 4]])
        .collect();
    assert_close(&found, &expected);
    found.sum().unwrap().backward().unwrap();
    assert_close(&table.grad().unwrap(), &[1.0, 0.0, 2.0].repeat(4));
}

#[test]
fn indexing_whole_rows() {
    let values = numbers(24);
    let x = leaf(&values, &[4, 3, 2]);
    let rows = Tensor::from_vec(vec![-1i64, 0, 3, -4], vec![2, 2]).unwrap();
    let found = x.index(&[TensorIndex::Tensor(&rows)]).unwrap();
    assert_eq!(found.shape, [2, 2, 3, 2]);
    let row = |row: usize| &values[row * 6..(row + 1) * 6];
    assert_close(&found, &[row(3), row(0), row(3), row(0)].concat());
    found.sum().unwrap().backward().unwrap();
    let expected = [[2.0; 6], [0.0; 6], [0.0; 6], [2.0; 6]].concat();
    assert_close(&x.grad().unwrap(), &expected);
    for outside in [4i64, -5] {
        let rows = Tensor::from_vec(vec![outside], vec![1]).unwrap();
        assert!(x.index(&[TensorIndex::Tensor(&rows)]).is_err());
    }
}

#[test]
fn gradients_that_add_up_in_place() {
    let x = leaf(&numbers(12), &[3, 4]);
    let weights = tensor(&numbers(12), &[4, 3]);
    for round in 1..=3 {
        // One gradient is flipped, one repeats a number, and one is passed in by the caller.
        x.t()
            .unwrap()
            .mul(&weights)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        x.sum().unwrap().backward().unwrap();
        x.add_scalar(1.0)
            .unwrap()
            .backward_with(Some(&weights.reshape(&[3, 4]).unwrap()), false)
            .unwrap();
        let values = numbers(12);
        let once = |i: usize| values[i % 4 * 3 + i / 4] + 1.0 + values[i];
        let expected: Vec<f64> = (0..12).map(|i| round as f64 * once(i)).collect();
        assert_close(&x.grad().unwrap(), &expected);
        // The caller's own tensor must not change.
        assert_close(&weights, &values);
    }
}

#[test]
fn products_of_flipped_matrices() {
    let (m, k, n) = (5, 7, 3);
    let (a, b) = (numbers(m * k), numbers(k * n + 5)[5..].to_vec());
    let turn = |x: &[f64], rows: usize, columns: usize| -> Vec<f64> {
        (0..rows * columns)
            .map(|i| x[i % rows * columns + i / rows])
            .collect()
    };
    let cell = |i: usize| (0..k).map(|j| a[i / n * k + j] * b[j * n + i % n]).sum();
    let expected: Vec<f64> = (0..m * n).map(cell).collect();
    let (left, right) = (tensor(&a, &[m, k]), tensor(&b, &[k, n]));
    let left_flipped = tensor(&turn(&a, m, k), &[k, m]).t().unwrap();
    let right_flipped = tensor(&turn(&b, k, n), &[n, k]).t().unwrap();
    for left in [&left, &left_flipped] {
        for right in [&right, &right_flipped] {
            assert_close(&left.matmul(right).unwrap(), &expected);
        }
    }
}

#[test]
fn dropout_uses_the_same_random_numbers_as_rand() {
    // 1300 float64 numbers need more than four rounds of the generator. An odd number of
    // float32 numbers first makes one pair begin in one round and end in the next.
    for skipped in [0, 1, 623] {
        let skip = || {
            manual_seed(7);
            Tensor::rand(vec![skipped], DType::Float32).unwrap();
        };
        skip();
        let uniform = Tensor::rand(vec![1300], DType::Float64).unwrap();
        skip();
        let ones = Tensor::ones_dtype(vec![1300], DType::Float64).unwrap();
        let kept = ones.dropout(0.2, true).unwrap();
        let uniform = uniform.cpu_values::<f64>().unwrap();
        let expected: Vec<f64> = uniform
            .iter()
            .map(|&u| if u < 0.8 { 1.25 } else { 0.0 })
            .collect();
        assert_close(&kept, &expected);
    }
}

#[test]
fn backward_with_the_gradient_of_another_tensor() {
    let (a, b) = (leaf(&[1.0, 2.0], &[2]), leaf(&[3.0, 4.0], &[2]));
    for x in [&a, &b] {
        x.square().unwrap().sum().unwrap().backward().unwrap();
    }
    // `b.grad` is read for both tensors, and changed in between.
    let gradient = b.grad().unwrap();
    a.sub(&b)
        .unwrap()
        .backward_with(Some(&gradient), false)
        .unwrap();
    assert_close(&a.grad().unwrap(), &[8.0, 12.0]);
    assert_close(&b.grad().unwrap(), &[0.0, 0.0]);
}
