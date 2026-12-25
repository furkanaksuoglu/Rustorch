use rustorch::{Comparison, DType, Scalar, Tensor};

#[test]
fn arange_follows_the_argument_types() {
    let ints = Tensor::arange(5i64, -2i64, -3i64, None).unwrap();
    assert_eq!(ints.cpu_values::<i64>().unwrap(), &[5, 2, -1]);
    let floats = Tensor::arange(0i64, 1.0, 0.25, None).unwrap();
    assert_eq!(floats.cpu_data().unwrap(), &[0.0, 0.25, 0.5, 0.75]);
    let doubles = Tensor::arange(0i64, 2i64, 1i64, Some(DType::Float64)).unwrap();
    assert_eq!(doubles.cpu_values::<f64>().unwrap(), &[0.0, 1.0]);
    assert!(Tensor::arange(0i64, 1i64, 0i64, None).is_err());
    assert!(Tensor::arange(1i64, 0i64, 1i64, None).is_err());
    assert!(Tensor::arange(i64::MIN, i64::MAX, 1i64, None).is_err());
}

#[test]
fn masks_hide_later_positions() {
    let ones = Tensor::ones(vec![2, 2]).unwrap();
    let hidden = ones
        .tril(0)
        .unwrap()
        .compare_scalar(0.0, Comparison::Eq)
        .unwrap();
    let filled = ones.masked_fill(&hidden, Scalar::Float(-1.0)).unwrap();
    assert_eq!(filled.cpu_data().unwrap(), &[1.0, -1.0, 1.0, 1.0]);
    assert_eq!(
        ones.triu(1).unwrap().cpu_data().unwrap(),
        &[0.0, 1.0, 0.0, 0.0]
    );
    assert!(ones.masked_fill(&ones, 1i64).is_err());
    assert!(Tensor::ones(vec![3]).unwrap().tril(0).is_err());
}
