use rustorch::{DType, Tensor, TensorIndex};

fn cube() -> Tensor {
    Tensor::new((0..24).map(|v| v as f32).collect(), vec![2, 3, 4]).unwrap()
}

fn all() -> TensorIndex<'static> {
    TensorIndex::Slice {
        start: None,
        stop: None,
        step: 1,
    }
}

fn error(result: Result<Tensor, rustorch::TensorError>) -> String {
    result.unwrap_err().to_string()
}

#[test]
fn integers_slices_and_new_axes() {
    let x = cube();
    let row = x.index(&[TensorIndex::Select(-1)]).unwrap();
    assert_eq!(row.shape, vec![3, 4]);
    assert_eq!(row.cpu_data().unwrap()[0], 12.0);

    let column = x.index(&[all(), TensorIndex::Select(1)]).unwrap();
    assert_eq!(
        (column.shape.clone(), column.strides.clone()),
        (vec![2, 4], vec![12, 1])
    );
    assert_eq!(
        column.cpu_data().unwrap(),
        &[4.0, 5.0, 6.0, 7.0, 16.0, 17.0, 18.0, 19.0]
    );

    let stepped = x
        .index(&[
            TensorIndex::Ellipsis,
            TensorIndex::Slice {
                start: Some(1),
                stop: None,
                step: 2,
            },
        ])
        .unwrap();
    assert_eq!(stepped.shape, vec![2, 3, 2]);
    assert_eq!(stepped.cpu_data().unwrap()[..2], [1.0, 3.0]);

    let clamped = x
        .index(&[
            all(),
            TensorIndex::Slice {
                start: Some(-10),
                stop: Some(10),
                step: 1,
            },
        ])
        .unwrap();
    assert_eq!(clamped.shape, vec![2, 3, 4]);

    let expanded = x
        .index(&[TensorIndex::NewAxis, TensorIndex::Bool(false)])
        .unwrap();
    assert_eq!(expanded.shape, vec![1, 0, 2, 3, 4]);
    assert_eq!(x.index(&[]).unwrap().shape, vec![2, 3, 4]);
}

#[test]
fn indexing_errors_match_torch() {
    let x = cube();
    assert_eq!(
        error(x.index(&[TensorIndex::Select(2)])),
        "index 2 is out of bounds for dimension 0 with size 2"
    );
    assert_eq!(
        error(x.index(&[TensorIndex::Select(0); 4])),
        "too many indices for tensor of dimension 3"
    );
    assert!(
        error(x.index(&[TensorIndex::Ellipsis, TensorIndex::Ellipsis])).contains("single ellipsis")
    );
    let scalar = Tensor::new(vec![5.0], vec![]).unwrap();
    assert!(
        error(scalar.index(&[TensorIndex::Select(0)]))
            .starts_with("invalid index of a 0-dim tensor")
    );
    assert_eq!(
        scalar.index(&[TensorIndex::NewAxis]).unwrap().shape,
        vec![1]
    );
}

#[test]
fn boolean_masks_select_leading_positions() {
    let x = cube();
    let mask = x.compare_scalar(10.0, rustorch::Comparison::Gt).unwrap();
    let selected = x.index_mask(&mask).unwrap();
    assert_eq!(selected.shape, vec![13]);
    assert_eq!(selected.cpu_data().unwrap()[0], 11.0);

    let rows = Tensor::from_vec(vec![false, true], vec![2]).unwrap();
    let picked = x.index_mask(&rows).unwrap();
    assert_eq!(picked.shape, vec![1, 3, 4]);
    assert_eq!(picked.cpu_data().unwrap()[0], 12.0);

    let wrong = Tensor::from_vec(vec![true, false, true], vec![3]).unwrap();
    assert!(error(x.index_mask(&wrong)).contains("does not match the shape of the indexed tensor"));
    let ints = Tensor::zeros_dtype(vec![2], DType::Int64).unwrap();
    assert!(x.index_mask(&ints).is_err());
}

#[test]
fn huge_steps_and_late_empty_dims_are_safe() {
    let x = cube();
    // stride 12 * isize::MAX would overflow; only one position is selected, so no step is used.
    let first = x
        .index(&[TensorIndex::Slice {
            start: None,
            stop: None,
            step: isize::MAX,
        }])
        .unwrap();
    assert_eq!(first.shape, vec![1, 3, 4]);
    assert_eq!(first.cpu_data().unwrap()[..4], [0.0, 1.0, 2.0, 3.0]);

    let empty = x
        .index(&[TensorIndex::Ellipsis, TensorIndex::Bool(false)])
        .unwrap();
    assert_eq!((empty.shape.clone(), empty.numel()), (vec![2, 3, 4, 0], 0));
}
