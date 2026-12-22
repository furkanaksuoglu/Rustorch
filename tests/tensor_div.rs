use rustorch::{Device, Tensor};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn div_same_shape_preserves_inputs_and_layout() {
    let left = Tensor::new(vec![1.0, -9.0, 7.5, 0.0, 3.0, -1.0], vec![2, 3]).unwrap();
    let right = Tensor::new(vec![2.0, 3.0, -2.5, 4.0, 0.5, -8.0], vec![2, 3]).unwrap();
    let output = left.div(&right).unwrap();

    assert_eq!(
        output.cpu_data().unwrap(),
        &[0.5, -3.0, -3.0, 0.0, 6.0, 0.125]
    );
    assert_eq!(output.shape, vec![2, 3]);
    assert_eq!(output.strides, vec![3, 1]);
    assert_eq!(output.device(), Device::Cpu);
    assert_eq!(left.cpu_data().unwrap(), &[1.0, -9.0, 7.5, 0.0, 3.0, -1.0]);
    assert_eq!(right.cpu_data().unwrap(), &[2.0, 3.0, -2.5, 4.0, 0.5, -8.0]);
    assert_eq!(
        output.cpu_data().unwrap(),
        left.__truediv__(&right).unwrap().cpu_data().unwrap()
    );
}

#[test]
fn div_scalar_and_broadcast() {
    let scalar = Tensor::new(vec![12.0], vec![]).unwrap();
    let output = scalar
        .div(&Tensor::new(vec![4.0], vec![]).unwrap())
        .unwrap();
    assert_eq!(output.cpu_data().unwrap(), &[3.0]);
    assert!(output.shape.is_empty());

    let column = Tensor::new(vec![2.0, 6.0], vec![2, 1]).unwrap();
    let row = Tensor::new(vec![1.0, 2.0, 4.0], vec![3]).unwrap();
    let output = column.div(&row).unwrap();
    assert_eq!(output.shape, vec![2, 3]);
    assert_eq!(output.strides, vec![3, 1]);
    assert_eq!(output.cpu_data().unwrap(), &[2.0, 1.0, 0.5, 6.0, 3.0, 1.5]);
}

#[test]
fn div_ieee_special_values() {
    let left = Tensor::new(
        vec![1.0, -1.0, 0.0, -0.0, f32::INFINITY, 1.0, f32::NAN, 0.0],
        vec![8],
    )
    .unwrap();
    let right = Tensor::new(
        vec![
            0.0,
            0.0,
            -1.0,
            2.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            0.0,
        ],
        vec![8],
    )
    .unwrap();
    let output = left.div(&right).unwrap();
    let data = output.cpu_data().unwrap();

    // Bitwise comparison distinguishes signed zeros.
    assert_eq!(
        bits(&[data[0], data[1], data[2], data[3], data[5]]),
        bits(&[f32::INFINITY, f32::NEG_INFINITY, -0.0, -0.0, -0.0])
    );
    assert!(data[4].is_nan(), "inf / inf is NaN");
    assert!(data[6].is_nan(), "NaN propagates");
    assert!(data[7].is_nan(), "0 / 0 is NaN");
}

#[test]
fn div_empty_and_incompatible_shapes() {
    let empty = Tensor::zeros(vec![2, 0, 3]).unwrap();
    let output = empty.div(&Tensor::ones(vec![1, 3]).unwrap()).unwrap();
    assert_eq!(output.shape, vec![2, 0, 3]);
    assert_eq!(output.numel(), 0);

    let left = Tensor::ones(vec![2, 2]).unwrap();
    let right = Tensor::ones(vec![2, 3]).unwrap();
    assert!(left.div(&right).is_err());
    assert!(left.__truediv__(&right).is_err());
}
