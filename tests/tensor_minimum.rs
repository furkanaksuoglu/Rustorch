use rustorch::Tensor;

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .cpu_data()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn minimum_same_shape_and_broadcast() {
    let left = Tensor::new(vec![1.0, -2.0, 3.0, -4.0], vec![2, 2]).unwrap();
    let right = Tensor::new(vec![0.0, 5.0], vec![2]).unwrap();
    let output = left.minimum(&right).unwrap();

    assert_eq!(output.cpu_data().unwrap(), &[0.0, -2.0, 0.0, -4.0]);
    assert_eq!(output.shape, vec![2, 2]);
    assert_eq!(output.strides, vec![2, 1]);
    assert_eq!(left.cpu_data().unwrap(), &[1.0, -2.0, 3.0, -4.0]);
}

#[test]
fn minimum_propagates_nan_and_orders_signed_zeros() {
    let left = Tensor::new(vec![f32::NAN, 1.0, -0.0, 0.0, -0.0], vec![5]).unwrap();
    let right = Tensor::new(vec![1.0, f32::NAN, 0.0, -0.0, -1.0], vec![5]).unwrap();
    let output = left.minimum(&right).unwrap();
    let data = output.cpu_data().unwrap();

    assert!(data[0].is_nan() && data[1].is_nan());
    assert_eq!(
        bits(&output)[2..],
        [
            (-0.0f32).to_bits(),
            (-0.0f32).to_bits(),
            (-1.0f32).to_bits()
        ]
    );
}

#[test]
fn minimum_empty_and_incompatible_shapes() {
    let empty = Tensor::zeros(vec![2, 0, 3]).unwrap();
    let output = empty.minimum(&Tensor::ones(vec![1, 3]).unwrap()).unwrap();
    assert_eq!(output.shape, vec![2, 0, 3]);
    assert_eq!(output.numel(), 0);

    let left = Tensor::ones(vec![2, 2]).unwrap();
    assert!(left.minimum(&Tensor::ones(vec![2, 3]).unwrap()).is_err());
}
