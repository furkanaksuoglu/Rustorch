use rustorch::{DType, Tensor};

fn arange(shape: Vec<usize>) -> Tensor {
    let count = shape.iter().product::<usize>();
    Tensor::new((0..count).map(|v| v as f32).collect(), shape).unwrap()
}

#[test]
fn reductions_over_selected_dims() {
    let x = arange(vec![2, 3, 4]);
    let rows = x.sum_dims(&[1], false).unwrap();
    assert_eq!(rows.shape, vec![2, 4]);
    assert_eq!(rows.strides, vec![4, 1]);
    assert_eq!(
        rows.cpu_data().unwrap(),
        &[12.0, 15.0, 18.0, 21.0, 48.0, 51.0, 54.0, 57.0]
    );

    let kept = x.sum_dims(&[2, 0], true).unwrap();
    assert_eq!(kept.shape, vec![1, 3, 1]);
    assert_eq!(kept.cpu_data().unwrap(), &[60.0, 92.0, 124.0]);

    assert_eq!(
        x.amax_dims(&[-1], false).unwrap().cpu_data().unwrap()[..2],
        [3.0, 7.0]
    );
    assert_eq!(
        x.mean_dims(&[0, 1], false).unwrap().cpu_data().unwrap()[0],
        10.0
    );
    assert_eq!(
        x.prod_dim(1, false).unwrap().cpu_data().unwrap()[1],
        1.0 * 5.0 * 9.0
    );
    // An empty dim list reduces everything, keeping every dim as size 1 on request.
    let all = x.sum_dims(&[], true).unwrap();
    assert_eq!(all.shape, vec![1, 1, 1]);
    assert_eq!(all.cpu_data().unwrap(), &[276.0]);
}

#[test]
fn dim_validation_matches_torch() {
    let x = arange(vec![2, 3]);
    let message = |result: Result<Tensor, rustorch::TensorError>| result.unwrap_err().to_string();
    assert_eq!(
        message(x.sum_dims(&[2], false)),
        "Dimension out of range (expected to be in range of [-2, 1], but got 2)"
    );
    assert_eq!(
        message(x.sum_dims(&[0, -2], false)),
        "dim 0 appears multiple times in the list of dims"
    );
    let empty = Tensor::zeros(vec![0, 3]).unwrap();
    assert_eq!(
        message(empty.amax_dims(&[0], false)),
        "amax(): Expected reduction dim 0 to have non-zero size."
    );
    assert_eq!(empty.amax_dims(&[1], false).unwrap().shape, vec![0]);
    assert!(empty.mean_dims(&[0], false).unwrap().cpu_data().unwrap()[0].is_nan());

    // A zero-dimensional tensor accepts dim 0 or -1 and reduces nothing.
    let scalar = Tensor::new(vec![-0.0], vec![]).unwrap();
    assert_eq!(
        scalar.prod_dim(-1, true).unwrap().shape,
        Vec::<usize>::new()
    );
    assert!(scalar.sum_dims(&[1], false).is_err());
}

#[test]
fn per_dtype_rules_apply_along_dims() {
    let flags = Tensor::from_vec(vec![true, false, true, true], vec![2, 2]).unwrap();
    let counts = flags.sum_dims(&[1], false).unwrap();
    assert_eq!(counts.dtype(), DType::Int64);
    assert_eq!(counts.cpu_values::<i64>().unwrap(), &[1, 2]);
    assert_eq!(
        flags
            .amin_dims(&[0], false)
            .unwrap()
            .cpu_values::<bool>()
            .unwrap(),
        &[true, false]
    );
    let ints = Tensor::from_vec(vec![1i64, 2, 3, 4], vec![2, 2]).unwrap();
    assert!(ints.mean_dims(&[0], false).is_err());
}

#[test]
fn sums_over_a_middle_dimension() {
    // Nothing to add: every sum is 0, also in the second block.
    let empty = Tensor::zeros(vec![2, 0, 3]).unwrap();
    let sums = empty.sum_dims(&[1], false).unwrap();
    assert_eq!(
        (sums.shape.clone(), sums.cpu_data().unwrap()),
        (vec![2, 3], vec![0.0; 6])
    );
    let means = empty.mean_dims(&[1], false).unwrap().cpu_data().unwrap();
    assert!(means.len() == 6 && means.iter().all(|mean| mean.is_nan()));

    // 20 rows, more than are added in one go, in each of two blocks.
    let data: Vec<f32> = (0..2 * 20 * 3).map(|index| index as f32).collect();
    let sums = Tensor::new(data, vec![2, 20, 3]).unwrap();
    let sums = sums.sum_dims(&[1], false).unwrap().cpu_data().unwrap();
    assert_eq!(sums, [570.0, 590.0, 610.0, 1770.0, 1790.0, 1810.0]);
}
