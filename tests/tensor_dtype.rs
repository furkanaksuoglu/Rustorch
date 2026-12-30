use rustorch::{DType, F16, Tensor};

#[test]
fn constructors_record_their_dtype() {
    let floats = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
    assert_eq!(floats.dtype(), DType::Float32);
    assert_eq!(floats.cpu_data().unwrap(), &[1.0, 2.0]);

    let ints = Tensor::from_vec(vec![1i64, -2, i64::MAX], vec![3]).unwrap();
    assert_eq!(ints.dtype(), DType::Int64);
    assert_eq!(ints.cpu_values::<i64>().unwrap(), &[1, -2, i64::MAX]);
    assert!(ints.cpu_data().is_none());
    assert!(ints.cpu_values::<f64>().is_none());

    let flags = Tensor::from_vec(vec![true, false], vec![2, 1]).unwrap();
    assert_eq!(flags.dtype(), DType::Bool);
    assert_eq!(flags.strides, vec![1, 1]);

    assert!(Tensor::from_vec(vec![1.0f64], vec![2]).is_err());
}

#[test]
fn zeros_and_ones_for_every_dtype() {
    for dtype in DType::ALL {
        let zeros = Tensor::zeros_dtype(vec![2, 3], dtype).unwrap();
        let ones = Tensor::ones_dtype(vec![2, 3], dtype).unwrap();
        assert_eq!((zeros.dtype(), ones.dtype()), (dtype, dtype));
        assert_eq!((zeros.numel(), ones.numel()), (6, 6));
        // Converting to float64 is exact for 0 and 1 in every dtype.
        let as_f64 = |t: &Tensor| {
            let t = if dtype.is_complex() {
                assert!(t.to(DType::Float64).is_err(), "the imaginary part is lost");
                t.real().unwrap()
            } else {
                t.clone()
            };
            t.to(DType::Float64)
                .unwrap()
                .cpu_values::<f64>()
                .unwrap()
                .to_vec()
        };
        assert!(as_f64(&zeros).iter().all(|v| v.to_bits() == 0));
        assert_eq!(as_f64(&ones), vec![1.0; 6]);
    }
    assert!(Tensor::zeros_dtype(vec![usize::MAX, 2], DType::Float64).is_err());
    assert_eq!(
        Tensor::ones_dtype(vec![], DType::Bool)
            .unwrap()
            .cpu_values::<bool>()
            .unwrap(),
        &[true]
    );
}

#[test]
fn casting_follows_pytorch_cpu_rules() {
    let floats =
        Tensor::from_vec(vec![-2.7f64, -0.5, -0.0, 2.5, f64::NAN, 1e300], vec![6]).unwrap();

    let ints = floats.to(DType::Int64).unwrap();
    // NaN and out-of-range values are undefined in PyTorch; Rustorch saturates.
    assert_eq!(
        ints.cpu_values::<i64>().unwrap(),
        &[-2, 0, 0, 2, 0, i64::MAX]
    );

    let flags = floats.to(DType::Bool).unwrap();
    assert_eq!(
        flags.cpu_values::<bool>().unwrap(),
        &[true, true, false, true, true, true]
    );

    let narrow = floats.to(DType::Float32).unwrap();
    let narrow = narrow.cpu_data().unwrap();
    assert_eq!(narrow[2].to_bits(), (-0.0f32).to_bits());
    assert!(narrow[4].is_nan());
    assert_eq!(narrow[5], f32::INFINITY);

    let big = Tensor::from_vec(vec![i64::MAX, (1 << 24) + 1], vec![2]).unwrap();
    assert_eq!(
        big.to(DType::Float32).unwrap().cpu_data().unwrap(),
        &[9.223372e18, 16777216.0]
    );

    let flags = Tensor::from_vec(vec![true, false], vec![2]).unwrap();
    assert_eq!(
        flags.to(DType::Int64).unwrap().cpu_values::<i64>().unwrap(),
        &[1, 0]
    );
    assert_eq!(
        flags.to(DType::Float32).unwrap().cpu_data().unwrap(),
        &[1.0, 0.0]
    );
    assert_eq!(floats.dtype(), DType::Float64, "the source is unchanged");
}

#[test]
fn matmul_requires_matching_dtypes() {
    let ints = Tensor::ones_dtype(vec![2], DType::Int64).unwrap();
    let floats = Tensor::ones(vec![2]).unwrap();
    for result in [ints.matmul(&floats), floats.matmul(&ints)] {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("to have the same dtype")
        );
    }
}

#[test]
fn small_dtypes_go_around_and_round_once() {
    let bytes = Tensor::from_vec(vec![250u8, 3], vec![2]).unwrap();
    let sum = bytes.add_scalar(10i64).unwrap();
    assert_eq!(sum.cpu_values::<u8>().unwrap(), &[4, 13]);
    let total = bytes.sum().unwrap();
    assert_eq!(total.cpu_values::<i64>().unwrap(), &[253]);
    let signed = Tensor::from_vec(vec![-1i8, 3], vec![2]).unwrap();
    let mixed = bytes.add(&signed).unwrap();
    assert_eq!(mixed.cpu_values::<i16>().unwrap(), &[249, 6]);

    let halves = Tensor::new(vec![0.1, 70000.0], vec![2]).unwrap();
    let halves = halves.to(DType::Float16).unwrap();
    let values = halves.cpu_values::<F16>().unwrap();
    let bits: Vec<u16> = values.iter().map(|half| half.to_bits()).collect();
    assert_eq!(bits, [0x2e66, 0x7c00]);
    let brain = Tensor::ones_dtype(vec![2], DType::BFloat16).unwrap();
    assert_eq!(halves.add(&brain).unwrap().dtype(), DType::Float32);
}

#[test]
fn dtype_names_and_repr() {
    for dtype in DType::ALL {
        assert_eq!(dtype.name().parse::<DType>().unwrap(), dtype);
        assert_eq!(dtype.to_string(), dtype.name());
    }
    assert!("complex256".parse::<DType>().is_err());

    let floats = Tensor::new(vec![1.5], vec![1]).unwrap();
    assert_eq!(
        floats.__repr__(),
        "rustorch.Tensor(data=[1.5], shape=[1], strides=[1])"
    );
    let flags = Tensor::from_vec(vec![false; 9], vec![9]).unwrap();
    assert_eq!(
        flags.__repr__(),
        "rustorch.Tensor(data=[false, false, false, false, ... (9 elem)], shape=[9], strides=[1], dtype=bool)"
    );
}
