use rustorch::{Device, Tensor};

#[test]
fn abs_scalar() {
    let input = Tensor::new(vec![-2.5], vec![]).unwrap();
    let output = input.abs().unwrap();

    assert_eq!(output.cpu_data().unwrap(), &[2.5]);
    assert!(output.shape.is_empty());
    assert!(output.strides.is_empty());
    assert_eq!(output.numel(), 1);
    assert_eq!(output.device(), Device::Cpu);
    assert_eq!(input.cpu_data().unwrap(), &[-2.5]);
}

#[test]
fn abs_empty_tensors() {
    for (shape, strides) in [
        (vec![0], vec![1]),
        (vec![0, 2], vec![2, 1]),
        (vec![2, 0, 3], vec![3, 3, 1]),
    ] {
        let output = Tensor::zeros(shape.clone()).unwrap().abs().unwrap();

        assert_eq!(output.shape, shape);
        assert_eq!(output.strides, strides);
        assert_eq!(output.numel(), 0);
        assert!(output.cpu_data().unwrap().is_empty());
    }
}

#[test]
fn abs_multidimensional_preserves_input_and_layout() {
    let values = vec![2.0, -3.5, 7.25, -1.0, 0.5, -8.0];
    let input = Tensor::new(values.clone(), vec![2, 1, 3]).unwrap();
    let output = input.abs().unwrap();

    assert_eq!(output.cpu_data().unwrap(), &[2.0, 3.5, 7.25, 1.0, 0.5, 8.0]);
    assert_eq!(output.shape, vec![2, 1, 3]);
    assert_eq!(output.strides, vec![3, 3, 1]);
    assert_eq!(input.cpu_data().unwrap(), values.as_slice());
    assert_ne!(
        input.cpu_data().unwrap().as_ptr(),
        output.cpu_data().unwrap().as_ptr()
    );
}

#[test]
fn abs_ieee_values() {
    let input = Tensor::new(
        vec![
            -0.0,
            0.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            -f32::MAX,
        ],
        vec![6],
    )
    .unwrap();
    let output = input.abs().unwrap();
    let data = output.cpu_data().unwrap();

    // Bitwise: -0.0 must become +0.0.
    assert_eq!(data[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(data[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(data[2], f32::INFINITY);
    assert_eq!(data[3], f32::INFINITY);
    assert!(data[4].is_nan());
    assert_eq!(data[5], f32::MAX);
}
