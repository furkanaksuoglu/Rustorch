use rustorch::{manual_seed, DType, Tensor};

// One test, because all threads share the generator.
#[test]
fn random_numbers_match_pytorch_for_the_same_seed() {
    let rand = |len| Tensor::rand(vec![len], DType::Float32).unwrap().cpu_data();
    manual_seed(0);
    let first = rand(3).unwrap();
    assert_eq!(first, [0.496_256_6, 0.768_221_8, 0.088_477_43]);
    assert_ne!(rand(3).unwrap(), first);
    manual_seed(0);
    assert_eq!(rand(3).unwrap(), first);

    manual_seed(0);
    let normal = Tensor::randn(vec![100, 100], DType::Float64).unwrap();
    let mean = normal.mean().unwrap().cpu_values::<f64>().unwrap()[0];
    let square = normal.square().unwrap().mean().unwrap();
    assert!(mean.abs() < 0.05);
    assert!((square.cpu_values::<f64>().unwrap()[0] - 1.0).abs() < 0.05);

    assert_eq!(Tensor::rand(vec![0, 3], DType::Float32).unwrap().numel(), 0);
    assert!(Tensor::rand(vec![2], DType::Int64).is_err());
    assert!(Tensor::randn(vec![2], DType::Bool).is_err());
    assert!(Tensor::randn(vec![usize::MAX, 2], DType::Float32).is_err());
}
