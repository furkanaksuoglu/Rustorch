use rustorch::{Device, Tensor};

#[test]
fn square_scalar() {
    let input = Tensor::new(vec![-2.5], vec![]).unwrap();
    let output = input.square().unwrap();

    assert_eq!(output.cpu_data().unwrap(), &[6.25]);
    assert!(output.shape.is_empty());
    assert!(output.strides.is_empty());
    assert_eq!(output.device(), Device::Cpu);
    assert_eq!(input.cpu_data().unwrap(), &[-2.5]);
}

#[test]
fn square_empty_tensors() {
    for (shape, strides) in [
        (vec![0], vec![1]),
        (vec![0, 2], vec![2, 1]),
        (vec![2, 0, 3], vec![3, 3, 1]),
    ] {
        let output = Tensor::zeros(shape.clone()).unwrap().square().unwrap();

        assert_eq!(output.shape, shape);
        assert_eq!(output.strides, strides);
        assert_eq!(output.numel(), 0);
        assert!(output.cpu_data().unwrap().is_empty());
    }
}

#[test]
fn square_multidimensional_preserves_input_and_layout() {
    let values = vec![2.0, -3.0, 0.5, -1.0, 4.0, -8.0];
    let input = Tensor::new(values.clone(), vec![2, 1, 3]).unwrap();
    let output = input.square().unwrap();

    assert_eq!(
        output.cpu_data().unwrap(),
        &[4.0, 9.0, 0.25, 1.0, 16.0, 64.0]
    );
    assert_eq!(output.shape, vec![2, 1, 3]);
    assert_eq!(output.strides, vec![3, 3, 1]);
    assert_eq!(input.cpu_data().unwrap(), values.as_slice());
    assert_ne!(
        input.cpu_data().unwrap().as_ptr(),
        output.cpu_data().unwrap().as_ptr()
    );
}

#[test]
fn square_ieee_overflow_and_underflow() {
    let input = Tensor::new(
        vec![
            -0.0,
            2e19,
            -2e19,
            1e-23,
            f32::from_bits(1),
            f32::NEG_INFINITY,
            f32::NAN,
        ],
        vec![7],
    )
    .unwrap();
    let output = input.square().unwrap();
    let data = output.cpu_data().unwrap();

    // Bitwise: squares of -0.0 and of underflowing values are +0.0.
    assert_eq!(data[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(data[1], f32::INFINITY);
    assert_eq!(data[2], f32::INFINITY);
    assert_eq!(data[3].to_bits(), 0.0f32.to_bits());
    assert_eq!(data[4].to_bits(), 0.0f32.to_bits());
    assert_eq!(data[5], f32::INFINITY);
    assert!(data[6].is_nan());
}
