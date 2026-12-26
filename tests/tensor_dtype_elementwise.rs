use rustorch::{DType, Tensor};

fn ints(values: Vec<i64>, shape: Vec<usize>) -> Tensor {
    Tensor::from_vec(values, shape).unwrap()
}

#[test]
fn type_promotion_matches_torch_result_type() {
    let int_vector = ints(vec![1, 2], vec![2]);
    let f32_vector = Tensor::new(vec![0.5, 0.5], vec![2]).unwrap();
    let f64_scalar = Tensor::from_vec(vec![0.25f64], vec![]).unwrap();
    let int_scalar = ints(vec![3], vec![]);

    assert_eq!(int_vector.add(&f32_vector).unwrap().dtype(), DType::Float32);
    // A zero-dimensional float64 does not widen a dimensioned float32...
    assert_eq!(f32_vector.add(&f64_scalar).unwrap().dtype(), DType::Float32);
    // ...but does decide the dtype when its category is higher.
    assert_eq!(int_vector.add(&f64_scalar).unwrap().dtype(), DType::Float64);
    assert_eq!(f64_scalar.add(&int_scalar).unwrap().dtype(), DType::Float64);
    assert_eq!(
        int_vector
            .add(&int_scalar)
            .unwrap()
            .cpu_values::<i64>()
            .unwrap(),
        &[4, 5]
    );
}

#[test]
fn int64_wraps_and_divides_in_float32() {
    let extremes = ints(vec![i64::MAX, i64::MIN], vec![2]);
    let one = ints(vec![1], vec![1]);
    assert_eq!(
        extremes.add(&one).unwrap().cpu_values::<i64>().unwrap(),
        &[i64::MIN, i64::MIN + 1]
    );
    assert_eq!(
        extremes.neg().unwrap().cpu_values::<i64>().unwrap(),
        &[-i64::MAX, i64::MIN]
    );
    assert_eq!(
        extremes.abs().unwrap().cpu_values::<i64>().unwrap(),
        &[i64::MAX, i64::MIN]
    );

    let quotient = ints(vec![1, -1, 0, 7], vec![4])
        .div(&ints(vec![0, 0, 0, 2], vec![4]))
        .unwrap();
    assert_eq!(quotient.dtype(), DType::Float32);
    let quotient = quotient.cpu_data().unwrap();
    assert_eq!(quotient[..2], [f32::INFINITY, f32::NEG_INFINITY]);
    assert!(quotient[2].is_nan());
    assert_eq!(quotient[3], 3.5);
}

#[test]
fn bool_arithmetic_is_logical_with_torch_errors() {
    let left = Tensor::from_vec(vec![true, true, false, false], vec![4]).unwrap();
    let right = Tensor::from_vec(vec![true, false, true, false], vec![4]).unwrap();
    let values = |t: Tensor| t.cpu_values::<bool>().unwrap().to_vec();

    assert_eq!(values(left.add(&right).unwrap()), [true, true, true, false]);
    assert_eq!(
        values(left.mul(&right).unwrap()),
        [true, false, false, false]
    );
    assert_eq!(
        values(left.maximum(&right).unwrap()),
        [true, true, true, false]
    );
    assert_eq!(
        values(left.minimum(&right).unwrap()),
        [true, false, false, false]
    );

    let squared = left.square().unwrap();
    assert_eq!(squared.dtype(), DType::Int64);
    assert_eq!(squared.cpu_values::<i64>().unwrap(), &[1, 1, 0, 0]);

    assert!(
        left.sub(&right)
            .unwrap_err()
            .to_string()
            .contains("with two bool tensors")
    );
    assert!(
        left.sub(&ints(vec![1], vec![1]))
            .unwrap_err()
            .to_string()
            .contains("with a bool tensor")
    );
    assert!(left.neg().unwrap_err().to_string().starts_with("Negation"));
    assert!(left.abs().unwrap_err().to_string().contains("'Bool'"));
}

#[test]
fn float64_keeps_ieee_semantics() {
    let left = Tensor::from_vec(vec![-0.0f64, f64::NAN, 1e300], vec![3]).unwrap();
    let right = Tensor::from_vec(vec![0.0f64, 1.0, 1e300], vec![3]).unwrap();
    let maximum = left.maximum(&right).unwrap();
    let maximum = maximum.cpu_values::<f64>().unwrap();
    assert_eq!(maximum[0].to_bits(), 0.0f64.to_bits());
    assert!(maximum[1].is_nan());
    assert_eq!(
        left.mul(&right).unwrap().cpu_values::<f64>().unwrap()[2],
        f64::INFINITY
    );
}
