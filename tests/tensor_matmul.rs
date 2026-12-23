use rustorch::Tensor;

#[test]
fn matmul_matrix_matrix() {
    let left = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let right = Tensor::new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
    let output = left.matmul(&right).unwrap();

    assert_eq!(output.cpu_data().unwrap(), &[58.0, 64.0, 139.0, 154.0]);
    assert_eq!(output.shape, vec![2, 2]);
    assert_eq!(output.strides, vec![2, 1]);
    assert_eq!(left.cpu_data().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(
        left.__matmul__(&right).unwrap().cpu_data().unwrap(),
        output.cpu_data().unwrap()
    );
}

#[test]
fn matmul_vector_forms_drop_vector_dimensions() {
    let matrix = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let vector3 = Tensor::new(vec![1.0, 0.0, -1.0], vec![3]).unwrap();
    let vector2 = Tensor::new(vec![1.0, -1.0], vec![2]).unwrap();

    let dot = vector3.matmul(&vector3).unwrap();
    assert!(dot.shape.is_empty());
    assert_eq!(dot.cpu_data().unwrap(), &[2.0]);

    let matrix_vector = matrix.matmul(&vector3).unwrap();
    assert_eq!(matrix_vector.shape, vec![2]);
    assert_eq!(matrix_vector.cpu_data().unwrap(), &[-2.0, -2.0]);

    let vector_matrix = vector2.matmul(&matrix).unwrap();
    assert_eq!(vector_matrix.shape, vec![3]);
    assert_eq!(vector_matrix.cpu_data().unwrap(), &[-3.0, -3.0, -3.0]);
}

#[test]
fn matmul_zero_sizes() {
    let output = Tensor::zeros(vec![2, 0])
        .unwrap()
        .matmul(&Tensor::zeros(vec![0, 3]).unwrap())
        .unwrap();
    assert_eq!(output.shape, vec![2, 3]);
    assert!(output
        .cpu_data()
        .unwrap()
        .iter()
        .all(|value| value.to_bits() == 0));

    let output = Tensor::ones(vec![2, 3])
        .unwrap()
        .matmul(&Tensor::ones(vec![3, 0]).unwrap())
        .unwrap();
    assert_eq!(output.shape, vec![2, 0]);
    assert_eq!(output.numel(), 0);
}

#[test]
fn matmul_rejects_invalid_and_unsupported_shapes() {
    let ones = |shape: Vec<usize>| Tensor::ones(shape).unwrap();

    assert!(ones(vec![2, 3]).matmul(&ones(vec![4, 5])).is_err());
    assert!(ones(vec![3]).matmul(&ones(vec![4])).is_err());
    assert!(ones(vec![]).matmul(&ones(vec![3])).is_err());
    let batched = ones(vec![2, 2, 3]).matmul(&ones(vec![3, 4]));
    assert!(batched
        .unwrap_err()
        .to_string()
        .contains("only 1-D and 2-D"));
}

#[test]
fn matmul_propagates_ieee_values() {
    let left = Tensor::new(vec![f32::INFINITY, 1.0], vec![1, 2]).unwrap();
    let right = Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap();
    assert!(left.matmul(&right).unwrap().cpu_data().unwrap()[0].is_nan());
}
