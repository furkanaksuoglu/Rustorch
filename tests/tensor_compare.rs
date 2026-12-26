use rustorch::{Comparison, DType, Tensor};

fn bools(tensor: Tensor) -> Vec<bool> {
    assert_eq!(tensor.dtype(), DType::Bool);
    tensor.cpu_values::<bool>().unwrap().to_vec()
}

#[test]
fn comparisons_follow_ieee_and_promotion() {
    let left = Tensor::new(vec![1.0, f32::NAN, -0.0, 2.0], vec![4]).unwrap();
    let right = Tensor::new(vec![1.0, f32::NAN, 0.0, 3.0], vec![4]).unwrap();
    assert_eq!(
        bools(left.compare(&right, Comparison::Eq).unwrap()),
        [true, false, true, false]
    );
    assert_eq!(
        bools(left.compare(&right, Comparison::Ne).unwrap()),
        [false, true, false, true]
    );
    assert_eq!(
        bools(left.compare(&right, Comparison::Le).unwrap()),
        [true, false, true, true]
    );

    // int64 compared with a float is compared after promotion to float32, like PyTorch.
    let ints = Tensor::from_vec(vec![(1i64 << 24) + 1], vec![1]).unwrap();
    assert_eq!(
        bools(ints.compare_scalar(16_777_216.0, Comparison::Eq).unwrap()),
        [true]
    );

    let column = Tensor::from_vec(vec![1i64, 2], vec![2, 1]).unwrap();
    let row = Tensor::from_vec(vec![1i64, 2, 3], vec![3]).unwrap();
    let grid = column.compare(&row, Comparison::Ge).unwrap();
    assert_eq!(grid.shape, vec![2, 3]);
    assert_eq!(bools(grid), [true, false, false, true, true, false]);
}

#[test]
fn bitwise_is_logical_for_bool_and_bitwise_for_int64() {
    let a = Tensor::from_vec(vec![12i64, -3, 0], vec![3]).unwrap();
    let b = Tensor::from_vec(vec![10i64, 5, -1], vec![3]).unwrap();
    assert_eq!(
        a.bitwise_and(&b).unwrap().cpu_values::<i64>().unwrap(),
        &[8, 5, 0]
    );
    assert_eq!(
        a.bitwise_or(&b).unwrap().cpu_values::<i64>().unwrap(),
        &[14, -3, -1]
    );
    assert_eq!(
        a.bitwise_xor(&b).unwrap().cpu_values::<i64>().unwrap(),
        &[6, -8, -1]
    );
    assert_eq!(
        a.bitwise_not().unwrap().cpu_values::<i64>().unwrap(),
        &[-13, 2, -1]
    );

    let mask = Tensor::from_vec(vec![true, false], vec![2]).unwrap();
    assert_eq!(bools(mask.bitwise_not().unwrap()), [false, true]);
    assert_eq!(mask.bitwise_and_scalar(1i64).unwrap().dtype(), DType::Int64);
    assert_eq!(bools(mask.bitwise_xor_scalar(true).unwrap()), [false, true]);

    let floats = Tensor::new(vec![1.0], vec![1]).unwrap();
    assert_eq!(
        floats.bitwise_or(&floats).unwrap_err().to_string(),
        "\"bitwise_or_cpu\" not implemented for 'Float'"
    );
    assert!(a.bitwise_and_scalar(2.5).is_err());
    assert!(floats.bitwise_not().is_err());
}

#[test]
fn truth_value_needs_exactly_one_element() {
    assert!(
        Tensor::new(vec![3.0], vec![1])
            .unwrap()
            .is_truthy()
            .unwrap()
    );
    assert!(
        !Tensor::new(vec![-0.0], vec![])
            .unwrap()
            .is_truthy()
            .unwrap()
    );
    assert!(
        Tensor::new(vec![f32::NAN], vec![1])
            .unwrap()
            .is_truthy()
            .unwrap()
    );
    assert!(Tensor::zeros(vec![2]).unwrap().is_truthy().is_err());
    assert!(Tensor::zeros(vec![0]).unwrap().is_truthy().is_err());
}
