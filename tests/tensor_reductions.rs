use rustorch::Tensor;

fn value(tensor: Tensor) -> f32 {
    assert!(tensor.shape.is_empty() && tensor.strides.is_empty());
    tensor.cpu_data().unwrap()[0]
}

#[test]
fn reductions_of_a_matrix() {
    let input = Tensor::new(vec![1.0, -2.0, 3.0, 4.0, 0.5, -6.0], vec![2, 3]).unwrap();

    assert_eq!(value(input.sum().unwrap()), 0.5);
    assert_eq!(value(input.mean().unwrap()), 0.5 / 6.0);
    assert_eq!(value(input.prod().unwrap()), 72.0);
    assert_eq!(value(input.amax().unwrap()), 4.0);
    assert_eq!(value(input.amin().unwrap()), -6.0);
    assert_eq!(input.shape, vec![2, 3]);
    assert_eq!(input.cpu_data().unwrap(), &[1.0, -2.0, 3.0, 4.0, 0.5, -6.0]);
}

#[test]
fn reductions_of_empty_tensors() {
    let empty = Tensor::zeros(vec![2, 0, 3]).unwrap();

    assert_eq!(value(empty.sum().unwrap()).to_bits(), 0.0f32.to_bits());
    assert!(value(empty.mean().unwrap()).is_nan());
    assert_eq!(value(empty.prod().unwrap()), 1.0);
    assert!(empty.amax().is_err());
    assert!(empty.amin().is_err());
}

#[test]
fn pairwise_sum_is_accurate_for_many_terms() {
    // Sequential float32 summation of 0.1 a million times drifts far from 100000.
    let input = Tensor::new(vec![0.1; 1_000_000], vec![1_000_000]).unwrap();
    let total = value(input.sum().unwrap());

    assert!((total - 100_000.0).abs() < 1.0, "{total}");
}

#[test]
fn reductions_follow_ieee_rules() {
    let with_nan = Tensor::new(vec![1.0, f32::NAN, 3.0], vec![3]).unwrap();
    for reduced in [
        with_nan.sum(),
        with_nan.mean(),
        with_nan.prod(),
        with_nan.amax(),
        with_nan.amin(),
    ] {
        assert!(value(reduced.unwrap()).is_nan());
    }

    let negative_zeros = Tensor::new(vec![-0.0, -0.0], vec![2]).unwrap();
    assert_eq!(
        value(negative_zeros.sum().unwrap()).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        value(negative_zeros.amax().unwrap()).to_bits(),
        (-0.0f32).to_bits()
    );

    let overflow = Tensor::new(vec![f32::MAX, f32::MAX], vec![2]).unwrap();
    assert_eq!(value(overflow.sum().unwrap()), f32::INFINITY);
}
