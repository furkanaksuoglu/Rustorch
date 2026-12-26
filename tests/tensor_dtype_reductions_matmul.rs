use rustorch::{DType, Tensor};

fn scalar<T: rustorch::Element>(tensor: Tensor) -> T {
    assert!(tensor.shape.is_empty());
    tensor.cpu_values::<T>().unwrap()[0]
}

#[test]
fn bool_and_int64_reductions_follow_torch() {
    let flags = Tensor::from_vec(vec![true, false, true], vec![3]).unwrap();
    let sum = flags.sum().unwrap();
    assert_eq!(sum.dtype(), DType::Int64);
    assert_eq!(scalar::<i64>(sum), 2);
    assert_eq!(scalar::<i64>(flags.prod().unwrap()), 0);
    assert!(scalar::<bool>(flags.amax().unwrap()));
    assert!(!scalar::<bool>(flags.amin().unwrap()));
    assert!(flags.mean().unwrap_err().to_string().ends_with("Got: Bool"));

    let ints = Tensor::from_vec(vec![i64::MAX, 1, -3], vec![3]).unwrap();
    // Wrapping, like PyTorch's int64 accumulation.
    assert_eq!(
        scalar::<i64>(ints.sum().unwrap()),
        i64::MAX.wrapping_add(1).wrapping_sub(3)
    );
    assert_eq!(
        scalar::<i64>(ints.prod().unwrap()),
        i64::MAX.wrapping_mul(-3)
    );
    assert_eq!(scalar::<i64>(ints.amax().unwrap()), i64::MAX);
    assert!(ints.mean().unwrap_err().to_string().ends_with("Got: Long"));

    let empty = Tensor::zeros_dtype(vec![0], DType::Int64).unwrap();
    assert_eq!(scalar::<i64>(empty.sum().unwrap()), 0);
    assert_eq!(scalar::<i64>(empty.prod().unwrap()), 1);
    assert!(empty.amax().is_err());
}

#[test]
fn float64_reductions_are_accurate() {
    let tenths = Tensor::from_vec(vec![0.1f64; 1_000_000], vec![1_000_000]).unwrap();
    let total = scalar::<f64>(tenths.sum().unwrap());
    assert!((total - 100_000.0).abs() < 1e-9, "{total}");
    let mean = Tensor::from_vec(vec![1.0f64, 2.0, 4.0], vec![3])
        .unwrap()
        .mean()
        .unwrap();
    assert_eq!(scalar::<f64>(mean), 7.0 / 3.0);
}

#[test]
fn matmul_for_every_dtype() {
    let ints = Tensor::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]).unwrap();
    let product = ints.matmul(&ints).unwrap();
    assert_eq!(product.dtype(), DType::Int64);
    assert_eq!(product.cpu_values::<i64>().unwrap(), &[7, 10, 15, 22]);

    let wrap = Tensor::from_vec(vec![1i64 << 62, 1 << 62], vec![2])
        .unwrap()
        .matmul(&Tensor::from_vec(vec![4i64, 4], vec![2]).unwrap())
        .unwrap();
    assert_eq!(scalar::<i64>(wrap), 0);

    let doubles = Tensor::from_vec(vec![0.5f64, 0.25], vec![1, 2]).unwrap();
    let column = Tensor::from_vec(vec![2.0f64, 4.0], vec![2, 1]).unwrap();
    assert_eq!(
        doubles
            .matmul(&column)
            .unwrap()
            .cpu_values::<f64>()
            .unwrap(),
        &[2.0]
    );

    let flags = |shape: Vec<usize>| Tensor::zeros_dtype(shape, DType::Bool).unwrap();
    assert!(
        flags(vec![2])
            .matmul(&flags(vec![2]))
            .unwrap_err()
            .to_string()
            .contains("\"dot\"")
    );
    assert!(flags(vec![1, 1]).matmul(&flags(vec![1, 1])).is_err());
    // An empty inner dimension gives all-false, as in PyTorch.
    let empty = flags(vec![2, 0]).matmul(&flags(vec![0, 3])).unwrap();
    assert_eq!(empty.cpu_values::<bool>().unwrap(), &[false; 6]);
}
