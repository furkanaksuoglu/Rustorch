use rustorch::{Device, Tensor};

#[test]
fn neg_scalar() {
    let input = Tensor::new(vec![2.5], vec![]).unwrap();
    let output = input.neg().unwrap();

    assert_eq!(output.cpu_data().unwrap(), &[-2.5]);
    assert!(output.shape.is_empty());
    assert!(output.strides.is_empty());
    assert_eq!(output.numel(), 1);
    assert_eq!(output.ndim(), 0);
    assert_eq!(output.device(), Device::Cpu);
    assert_eq!(input.cpu_data().unwrap(), &[2.5]);
}

#[test]
fn neg_empty_tensors() {
    for (shape, strides) in [
        (vec![0], vec![1]),
        (vec![0, 2], vec![2, 1]),
        (vec![2, 0, 3], vec![3, 3, 1]),
        (vec![2, 3, 0], vec![3, 1, 1]),
    ] {
        let input = Tensor::zeros(shape.clone()).unwrap();
        let output = input.neg().unwrap();

        assert_eq!(output.shape, shape);
        assert_eq!(output.strides, strides);
        assert_eq!(output.ndim(), shape.len());
        assert_eq!(output.numel(), 0);
        assert_eq!(output.device(), Device::Cpu);
        assert!(output.cpu_data().unwrap().is_empty());
    }
}

#[test]
fn neg_multidimensional_preserves_input_and_layout() {
    let values = vec![2.0, -3.5, 7.25, -1.0, 0.5, -8.0];
    let input = Tensor::new(values.clone(), vec![2, 1, 3]).unwrap();
    let output = input.neg().unwrap();

    assert_eq!(
        output.cpu_data().unwrap(),
        &[-2.0, 3.5, -7.25, 1.0, -0.5, 8.0]
    );
    assert_eq!(output.shape, vec![2, 1, 3]);
    assert_eq!(output.strides, vec![3, 3, 1]);
    assert_eq!(output.numel(), 6);
    assert_eq!(output.ndim(), 3);
    assert_eq!(output.device(), input.device());
    assert_eq!(input.cpu_data().unwrap(), values.as_slice());
    assert_eq!(input.shape, vec![2, 1, 3]);
    assert_eq!(input.strides, vec![3, 3, 1]);
    assert_ne!(
        input.cpu_data().unwrap().as_ptr(),
        output.cpu_data().unwrap().as_ptr()
    );
    assert_eq!(output.neg().unwrap().cpu_data().unwrap(), values.as_slice());
}

#[test]
fn neg_ieee_values() {
    let subnormal = f32::from_bits(1);
    let values = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        subnormal,
        -subnormal,
    ];
    let input = Tensor::new(values.clone(), vec![values.len()]).unwrap();
    let output = input.neg().unwrap();
    let actual = output.cpu_data().unwrap();
    let expected = [
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        f32::MIN,
        f32::MAX,
        -f32::MIN_POSITIVE,
        f32::MIN_POSITIVE,
        -subnormal,
        subnormal,
    ];

    assert!(actual[0].is_nan());
    assert_eq!(actual.len(), values.len());
    for (&actual, expected) in actual[1..].iter().zip(expected) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    for (&actual, expected) in input.cpu_data().unwrap().iter().zip(values) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn neg_rejects_invalid_metadata() {
    let mut wrong_shape = Tensor::ones(vec![2, 3]).unwrap();
    wrong_shape.shape[0] = 3;
    assert!(wrong_shape.neg().is_err());

    let mut wrong_strides = Tensor::ones(vec![2, 3]).unwrap();
    wrong_strides.strides[0] = 1;
    assert!(wrong_strides.neg().is_err());

    let mut overflow = Tensor::ones(vec![1]).unwrap();
    overflow.shape = vec![usize::MAX, 2];
    assert!(overflow.neg().is_err());

    let mut empty = Tensor::zeros(vec![2, 0, 3]).unwrap();
    empty.strides[1] = 0;
    assert!(empty.neg().is_err());
}
