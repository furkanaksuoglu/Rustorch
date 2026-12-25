use rustorch::{DType, Tensor};

fn arange(shape: Vec<usize>) -> Tensor {
    let count = shape.iter().product::<usize>();
    Tensor::new((0..count).map(|v| v as f32).collect(), shape).unwrap()
}

fn error(result: Result<Tensor, rustorch::TensorError>) -> String {
    result.unwrap_err().to_string()
}

#[test]
fn reshape_infers_one_dimension_like_torch() {
    let x = arange(vec![2, 3]);
    let y = x.reshape(&[3, -1]).unwrap();
    assert_eq!(
        (y.shape.clone(), y.strides.clone()),
        (vec![3, 2], vec![2, 1])
    );
    assert_eq!(y.cpu_data().unwrap(), x.cpu_data().unwrap());
    assert_eq!(x.view(&[-1]).unwrap().shape, vec![6]);
    assert_eq!(
        error(x.reshape(&[4, 4])),
        "shape '[4, 4]' is invalid for input of size 6"
    );
    assert_eq!(
        error(x.reshape(&[-1, -1])),
        "only one dimension can be inferred"
    );
    assert_eq!(
        error(x.reshape(&[-2, 3])),
        "invalid shape dimension -2 at index 0 of shape [-2, 3]"
    );
    let empty = Tensor::zeros(vec![0, 3]).unwrap();
    assert!(error(empty.reshape(&[0, -1])).contains("ambiguous"));
    assert_eq!(empty.reshape(&[-1, 3]).unwrap().shape, vec![0, 3]);
}

#[test]
fn flatten_squeeze_and_unsqueeze() {
    let x = arange(vec![2, 3, 4]);
    assert_eq!(x.flatten(0, -1).unwrap().shape, vec![24]);
    assert_eq!(x.flatten(-2, -1).unwrap().shape, vec![2, 12]);
    assert!(error(x.flatten(1, 0)).contains("start_dim cannot come after end_dim"));
    let scalar = Tensor::new(vec![5.0], vec![]).unwrap();
    assert_eq!(scalar.flatten(0, -1).unwrap().shape, vec![1]);

    let ones = Tensor::zeros(vec![1, 3, 1, 2]).unwrap();
    assert_eq!(ones.squeeze().unwrap().shape, vec![3, 2]);
    assert_eq!(ones.squeeze_dims(&[0, 1]).unwrap().shape, vec![3, 1, 2]);
    assert!(error(ones.squeeze_dims(&[0, -4])).contains("appears multiple times"));

    assert_eq!(
        arange(vec![2, 3]).unsqueeze(-1).unwrap().shape,
        vec![2, 3, 1]
    );
    assert_eq!(
        error(arange(vec![2, 3]).unsqueeze(3)),
        "Dimension out of range (expected to be in range of [-3, 2], but got 3)"
    );
}

#[test]
fn permute_and_transpose_reorder_values_as_views() {
    let x = arange(vec![2, 3]);
    let t = x.t().unwrap();
    assert_eq!(
        (t.shape.clone(), t.strides.clone()),
        (vec![3, 2], vec![1, 3])
    );
    assert!(t.shares_storage(&x));
    assert_eq!(t.cpu_data().unwrap(), &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert_eq!(x.transpose(-1, 0).unwrap().cpu_data(), t.cpu_data());

    let cube = arange(vec![2, 3, 4]);
    let moved = cube.permute(&[2, 0, 1]).unwrap();
    assert_eq!(moved.shape, vec![4, 2, 3]);
    assert_eq!(moved.cpu_data().unwrap()[..4], [0.0, 4.0, 8.0, 12.0]);
    assert_eq!(cube.reversed_dims().unwrap().shape, vec![4, 3, 2]);
    assert_eq!(
        error(x.permute(&[0, 0])),
        "permute(): duplicate dims are not allowed."
    );
    assert!(error(x.permute(&[0])).contains("input.dim() = 2 is not equal to len(dims) = 1"));
    assert!(error(cube.t()).contains("but self is 3D"));

    let flags = Tensor::from_vec(vec![true, false, false, true], vec![2, 2]).unwrap();
    let flipped = flags.t().unwrap();
    assert_eq!(flipped.dtype(), DType::Bool);
    assert_eq!(
        flipped.cpu_values::<bool>().unwrap(),
        &[true, false, false, true]
    );
}
