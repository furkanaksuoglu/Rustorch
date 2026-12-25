use rustorch::{DType, Embedding, Tensor};

#[test]
fn embedding_collects_gradients_for_used_rows() {
    let layer = Embedding::new(3, 2, DType::Float64).unwrap();
    let input = Tensor::from_vec(vec![2i64, 0, 2], vec![3]).unwrap();
    let output = layer.forward(&input).unwrap();
    assert_eq!(output.shape, vec![3, 2]);
    output.sum().unwrap().backward().unwrap();
    let gradient = layer.parameters()[0].grad().unwrap();
    assert_eq!(
        gradient.cpu_values::<f64>().unwrap(),
        &[1.0, 1.0, 0.0, 0.0, 2.0, 2.0]
    );
    let outside = Tensor::from_vec(vec![-1i64], vec![1]).unwrap();
    assert!(layer.forward(&outside).is_err());
}
