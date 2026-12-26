use rustorch::{DType, Scalar, Tensor};

#[test]
fn wrapped_numbers_follow_torch_promotion() {
    let ints = Tensor::from_vec(vec![3i64, -2], vec![2]).unwrap();
    let floats = Tensor::from_vec(vec![0.0f64], vec![1]).unwrap();
    let flags = Tensor::from_vec(vec![true, false], vec![2]).unwrap();

    // A float outranks int64, but gives the default float32, not float64.
    let promoted = ints.add_scalar(2.5).unwrap();
    assert_eq!(promoted.dtype(), DType::Float32);
    assert_eq!(promoted.cpu_data().unwrap(), &[5.5, 0.5]);
    // It never widens a tensor of its own category, and keeps float64 precision.
    let exact = floats.add_scalar(0.1).unwrap();
    assert_eq!(exact.cpu_values::<f64>().unwrap(), &[0.1]);
    // An int outranks bool and gives int64; a bool never promotes.
    assert_eq!(flags.mul_scalar(2i64).unwrap().dtype(), DType::Int64);
    assert_eq!(ints.add_scalar(true).unwrap().dtype(), DType::Int64);
    // Integer true division gives float32.
    assert_eq!(
        ints.div_scalar(2i64).unwrap().cpu_data().unwrap(),
        &[1.5, -1.0]
    );
}

#[test]
fn reflected_and_zero_dimensional_operands() {
    let ints = Tensor::from_vec(vec![3i64, -2], vec![2]).unwrap();
    assert_eq!(
        ints.rsub_scalar(2i64).unwrap().cpu_values::<i64>().unwrap(),
        &[-1, 4]
    );
    let reciprocal = Tensor::new(vec![2.0, -0.0], vec![2])
        .unwrap()
        .rdiv_scalar(1.0)
        .unwrap();
    assert_eq!(reciprocal.cpu_data().unwrap(), &[0.5, f32::NEG_INFINITY]);

    // A zero-dimensional float32 tensor is not widened by a Python float either.
    let scalar_tensor = Tensor::new(vec![1.5], vec![]).unwrap();
    assert_eq!(
        scalar_tensor
            .add_scalar(Scalar::Float(0.25))
            .unwrap()
            .dtype(),
        DType::Float32
    );
}

#[test]
fn bool_scalars_keep_bool_subtraction_errors() {
    let ints = Tensor::from_vec(vec![1i64], vec![1]).unwrap();
    let flags = Tensor::from_vec(vec![true], vec![1]).unwrap();
    assert!(
        ints.sub_scalar(true)
            .unwrap_err()
            .to_string()
            .contains("with a bool tensor")
    );
    assert!(
        flags
            .rsub_scalar(true)
            .unwrap_err()
            .to_string()
            .contains("with two bool tensors")
    );
}
