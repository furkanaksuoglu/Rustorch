use rustorch::{DType, LayerNorm, Tensor};

#[test]
fn layer_norm_centers_and_scales() {
    let layer = LayerNorm::new(vec![2], 0.0, true, true, DType::Float64).unwrap();
    let input = Tensor::from_vec(vec![1.0, 3.0, 10.0, 30.0], vec![2, 2]).unwrap();
    let output = layer.forward(&input).unwrap();
    assert_eq!(output.cpu_values::<f64>().unwrap(), &[-1.0, 1.0, -1.0, 1.0]);
    assert_eq!(layer.parameters().len(), 2);
    assert!(layer.forward(&Tensor::ones(vec![2, 2]).unwrap()).is_err());
}

#[test]
fn gelu_formulas_are_close() {
    let x = Tensor::from_vec(vec![-1.0, 0.0, 2.0], vec![3]).unwrap();
    let exact = x.gelu(false).unwrap().cpu_values::<f64>().unwrap();
    let fast = x.gelu(true).unwrap().cpu_values::<f64>().unwrap();
    assert!((exact[0] + 0.15865525393145707).abs() < 1e-15 && exact[1] == 0.0);
    assert!(exact.iter().zip(&fast).all(|(a, b)| (a - b).abs() < 1e-3));
}
