use rustorch::{DType, Tensor};

#[test]
fn cat_joins_along_any_dim_and_promotes() {
    let a = Tensor::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]).unwrap();
    let b = Tensor::new(vec![5.5, 6.5], vec![2, 1]).unwrap();
    let joined = Tensor::cat(&[&a, &b], -1).unwrap();
    assert_eq!(
        (joined.shape.clone(), joined.dtype()),
        (vec![2, 3], DType::Float32)
    );
    assert_eq!(joined.cpu_data().unwrap(), &[1.0, 2.0, 5.5, 3.0, 4.0, 6.5]);

    // A `[0]` tensor is skipped but still sets the dtype.
    let skipped = Tensor::from_vec(Vec::<f64>::new(), vec![0]).unwrap();
    let joined = Tensor::cat(&[&skipped, &a], 1).unwrap();
    assert_eq!(
        (joined.shape.clone(), joined.dtype()),
        (vec![2, 2], DType::Float64)
    );
}

#[test]
fn stack_adds_a_dim() {
    let a = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
    let b = Tensor::new(vec![3.0, 4.0], vec![2]).unwrap();
    let rows = Tensor::stack(&[&a, &b], 0).unwrap();
    let columns = Tensor::stack(&[&a, &b], -1).unwrap();
    assert_eq!(rows.cpu_data().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(columns.cpu_data().unwrap(), &[1.0, 3.0, 2.0, 4.0]);
    assert_eq!(columns.shape, vec![2, 2]);
}

#[test]
fn errors_match_torch_messages() {
    let message = |result: Result<Tensor, rustorch::TensorError>| result.unwrap_err().to_string();
    let scalar = Tensor::new(vec![1.0], vec![]).unwrap();
    let skipped = Tensor::new(vec![], vec![0]).unwrap();
    let wide = Tensor::new(vec![0.0; 6], vec![2, 3]).unwrap();
    let tall = Tensor::new(vec![0.0; 8], vec![2, 4]).unwrap();
    let flat = Tensor::new(vec![0.0; 3], vec![3]).unwrap();
    assert!(message(Tensor::cat(&[], 0)).contains("non-empty list"));
    assert!(message(Tensor::stack(&[], 0)).contains("non-empty TensorList"));
    assert!(message(Tensor::cat(&[&flat, &scalar], 0)).contains("(at position 1)"));
    assert!(
        message(Tensor::cat(&[&skipped, &wide, &tall], 0))
            .contains("Expected size 3 but got size 4 for tensor number 2 in the list.")
    );
    assert!(message(Tensor::cat(&[&wide, &flat], 0)).contains("got 2 and 1"));
    assert!(message(Tensor::cat(&[&wide], 2)).contains("range of [-2, 1], but got 2"));
    assert!(message(Tensor::stack(&[&wide], 3)).contains("range of [-3, 2], but got 3"));
    assert!(message(Tensor::stack(&[&wide, &tall], 0)).contains("[2, 4] at entry 1"));
}

#[test]
fn huge_empty_shapes_finish_at_once() {
    let empty = Tensor::new(vec![], vec![1 << 40, 0]).unwrap();
    let joined = Tensor::cat(&[&empty, &empty], 1).unwrap();
    assert_eq!(joined.shape, vec![1 << 40, 0]);
    assert_eq!(
        Tensor::stack(&[&empty], 1).unwrap().shape,
        vec![1 << 40, 1, 0]
    );
    let largest = Tensor::new(vec![], vec![usize::MAX, 0]);
    if let Ok(largest) = largest {
        assert!(Tensor::cat(&[&largest, &largest], 0).is_err());
    }
}
