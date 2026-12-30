use rustorch::{Layout, Optimizer, Sgd, SgdOptions, Tensor, TensorError, no_grad};

fn data(tensor: &Tensor) -> Vec<f32> {
    tensor.to_dense().unwrap().cpu_data().unwrap()
}

#[test]
fn a_sparse_parameter_learns() -> Result<(), TensorError> {
    // The first and the last value are at the same position, so they are one element.
    let indices = Tensor::from_vec(vec![1_i64, 0, 1], vec![1, 3])?;
    let mut parameter = Tensor::sparse_coo(
        &indices,
        &Tensor::new(vec![1.0, 2.0, 3.0], vec![3])?,
        vec![4],
    )?;
    parameter.set_requires_grad(true)?;
    let weights = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![4])?;
    parameter.to_dense()?.mul(&weights)?.sum()?.backward()?;
    let gradient = parameter.grad().unwrap();
    assert_eq!(gradient.layout(), Layout::Coo);
    assert_eq!(data(&gradient), [1.0, 2.0, 0.0, 0.0]);
    let options = SgdOptions {
        lr: 0.5,
        ..SgdOptions::default()
    };
    no_grad(|| Sgd::new(options)?.step(&[&parameter]))?;
    assert!(parameter.requires_grad());
    assert_eq!(data(&parameter), [1.5, 3.0, 0.0, 0.0]);
    Ok(())
}

#[test]
fn wrong_positions_and_dense_functions_fail() -> Result<(), TensorError> {
    let values = Tensor::new(vec![1.0, 2.0], vec![2])?;
    let outside = Tensor::from_vec(vec![0_i64, 4], vec![1, 2])?;
    assert!(Tensor::sparse_coo(&outside, &values, vec![4]).is_err());
    let inside = Tensor::from_vec(vec![0_i64, 3], vec![1, 2])?;
    let sparse = Tensor::sparse_coo(&inside, &values, vec![4])?;
    assert!(sparse.exp().is_err() && sparse.sum().is_err() && sparse.add(&sparse).is_err());
    assert!(sparse.cpu_data().is_none());
    Ok(())
}
