use rustorch::{DType, Scalar, Tensor};

#[test]
fn where_promotes_and_broadcasts() {
    let condition = Tensor::from_vec(vec![true, false], vec![2, 1]).unwrap();
    let ints = Tensor::from_vec(vec![1i64, 2, 3], vec![3]).unwrap();
    let floats = Tensor::new(vec![0.5], vec![]).unwrap();
    let chosen = Tensor::where_cond(&condition, &ints, &floats).unwrap();
    assert_eq!(
        (chosen.shape.clone(), chosen.dtype()),
        (vec![2, 3], DType::Float32)
    );
    assert_eq!(chosen.cpu_data().unwrap(), &[1.0, 2.0, 3.0, 0.5, 0.5, 0.5]);

    let not_bool = Tensor::from_vec(vec![1i64, 0], vec![2]).unwrap();
    assert!(
        Tensor::where_cond(&not_bool, &ints, &ints)
            .unwrap_err()
            .to_string()
            .contains("dtype Long")
    );

    // An empty result must not allocate anything for its large leading dimension.
    let empty = Tensor::new(Vec::new(), vec![1 << 40, 0]).unwrap();
    let flag = Tensor::from_vec(vec![true], vec![1]).unwrap();
    let chosen = Tensor::where_cond(&flag, &empty, &empty).unwrap();
    assert_eq!(chosen.shape, vec![1 << 40, 0]);
}

#[test]
fn clamp_follows_torch_nan_and_tie_rules() {
    let x = Tensor::new(vec![-2.0, -0.0, 0.5, 3.0, f32::NAN], vec![5]).unwrap();
    let clamped = x
        .clamp_scalar(Some(Scalar::Float(0.0)), Some(Scalar::Int(1)))
        .unwrap();
    let values = clamped.cpu_data().unwrap();
    assert_eq!(values[..4], [0.0, -0.0, 0.5, 1.0]);
    assert!(values[1].is_sign_negative(), "a tie keeps the input");
    assert!(values[4].is_nan());

    // A NaN number bound is ignored; a NaN tensor bound propagates.
    let ignored = x
        .clamp_scalar(Some(Scalar::Float(f32::NAN as f64)), None)
        .unwrap();
    assert_eq!(ignored.cpu_data().unwrap()[..4], [-2.0, -0.0, 0.5, 3.0]);
    let nan_bound = Tensor::new(vec![f32::NAN; 5], vec![5]).unwrap();
    let propagated = x.clamp(Some(&nan_bound), None).unwrap();
    assert!(propagated.cpu_data().unwrap().iter().all(|v| v.is_nan()));

    // min > max gives max everywhere (except NaN input).
    let inverted = x
        .clamp_scalar(Some(Scalar::Int(2)), Some(Scalar::Int(1)))
        .unwrap();
    assert_eq!(inverted.cpu_data().unwrap()[..4], [1.0; 4]);

    let ints = Tensor::from_vec(vec![-1i64, 1, 5], vec![3]).unwrap();
    assert_eq!(
        ints.clamp_scalar(Some(Scalar::Float(0.5)), None)
            .unwrap()
            .dtype(),
        DType::Float32
    );
    assert!(x.clamp_scalar(None, None).is_err());
    let flags = Tensor::from_vec(vec![true, false], vec![2]).unwrap();
    assert!(flags.clamp_scalar(Some(Scalar::Bool(true)), None).is_err());
    assert!(flags.clamp(Some(&flags), Some(&flags)).is_err());
    assert!(
        Tensor::new(vec![1.0], vec![1])
            .unwrap()
            .clamp_scalar(Some(Scalar::Float(1e300)), None)
            .is_err()
    );
}

#[test]
fn exp_log_sqrt_promote_integers_to_float32() {
    let ints = Tensor::from_vec(vec![0i64, 1, 4], vec![3]).unwrap();
    let roots = ints.sqrt().unwrap();
    assert_eq!(
        (roots.dtype(), roots.cpu_data().unwrap().as_slice()),
        (DType::Float32, &[0.0, 1.0, 2.0][..])
    );
    let specials = Tensor::new(vec![-0.0, -1.0, 0.0], vec![3]).unwrap();
    let logs = specials.log().unwrap();
    assert_eq!(logs.cpu_data().unwrap()[0], f32::NEG_INFINITY);
    assert!(logs.cpu_data().unwrap()[1].is_nan());
    assert!(specials.sqrt().unwrap().cpu_data().unwrap()[0].is_sign_negative());
    assert_eq!(
        Tensor::new(vec![0.0], vec![1])
            .unwrap()
            .exp()
            .unwrap()
            .cpu_data()
            .unwrap(),
        &[1.0]
    );
}
