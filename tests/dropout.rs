use rustorch::Tensor;

#[test]
fn dropout_keeps_or_scales() {
    let x = Tensor::ones(vec![1000]).unwrap();
    let values = x.dropout(0.5, true).unwrap().cpu_data().unwrap();
    assert!(values.iter().all(|&value| value == 0.0 || value == 2.0));
    let dropped = values.iter().filter(|&&value| value == 0.0).count();
    assert!((350..650).contains(&dropped));
    assert_eq!(x.dropout(0.5, false).unwrap().cpu_data(), x.cpu_data());
    assert!(x.dropout(f64::NAN, true).is_err());
}
