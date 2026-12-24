use rustorch::{DType, Scalar, Tensor, TensorIndex};

const ALL: TensorIndex<'static> = TensorIndex::Slice {
    start: None,
    stop: None,
    step: 1,
};

fn ints(values: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape.to_vec()).unwrap()
}

fn grid() -> Tensor {
    ints(&[0, 1, 2, 3, 4, 5], &[2, 3])
}

#[test]
fn index_tensors_select_and_broadcast() {
    let (columns, rows) = (ints(&[2, 0], &[2]), ints(&[1, 0], &[2]));
    let picked = grid().index(&[ALL, TensorIndex::Tensor(&columns)]).unwrap();
    assert_eq!(picked.shape, vec![2, 2]);
    assert_eq!(picked.cpu_values::<i64>().unwrap(), &[2, 0, 5, 3]);
    let pairs = grid()
        .index(&[TensorIndex::Tensor(&rows), TensorIndex::Tensor(&columns)])
        .unwrap();
    assert_eq!(pairs.cpu_values::<i64>().unwrap(), &[5, 0]);

    let far = ints(&[0, 3], &[2]);
    let error = grid().index(&[ALL, TensorIndex::Tensor(&far)]).unwrap_err();
    assert!(error
        .to_string()
        .contains("index 3 is out of bounds for dimension 1 with size 3"));
}

#[test]
fn two_bools_share_one_new_dimension() {
    let both = [TensorIndex::Bool(true), TensorIndex::Bool(true)];
    assert_eq!(grid().index(&both).unwrap().shape, vec![1, 2, 3]);
}

#[test]
fn assignment_broadcasts_and_converts() {
    let mut x = grid();
    x.set_index(&[ALL, TensorIndex::Select(0)], &ints(&[7, 8], &[2]))
        .unwrap();
    assert_eq!(x.cpu_values::<i64>().unwrap(), &[7, 1, 2, 8, 4, 5]);
    x.set_index_scalar(&[TensorIndex::Select(1)], 2.9).unwrap();
    assert_eq!(x.cpu_values::<i64>().unwrap(), &[7, 1, 2, 2, 2, 2]);

    // The last value wins for a repeated position.
    let repeated = ints(&[0, 0], &[2]);
    let index = [TensorIndex::Select(0), TensorIndex::Tensor(&repeated)];
    x.set_index(&index, &ints(&[5, 6], &[2])).unwrap();
    assert_eq!(x.cpu_values::<i64>().unwrap()[0], 6);
}

#[test]
fn failed_assignment_changes_nothing() {
    let mut x = grid();
    let far = ints(&[0, 9], &[2]);
    assert!(x
        .set_index_scalar(&[TensorIndex::Tensor(&far)], 1i64)
        .is_err());
    assert!(x
        .set_index_scalar(&[TensorIndex::Select(0)], Scalar::Float(f64::NAN))
        .is_err());
    assert!(x
        .set_index(&[TensorIndex::Select(0)], &ints(&[1, 2], &[2]))
        .is_err());
    let floats = Tensor::new(vec![1.0; 3], vec![3]).unwrap();
    let first = ints(&[0], &[1]);
    assert!(x
        .set_index(&[TensorIndex::Tensor(&first)], &floats)
        .is_err());
    assert_eq!(x.cpu_values::<i64>(), grid().cpu_values::<i64>());
    assert_eq!(x.dtype(), DType::Int64);
}

#[test]
fn empty_selections_of_huge_shapes_finish_at_once() {
    let mut empty = Tensor::new(vec![], vec![1 << 40, 0]).unwrap();
    empty.set_index_scalar(&[ALL], 1.0).unwrap();
    assert_eq!(empty.index(&[ALL]).unwrap().shape, vec![1 << 40, 0]);
}

#[test]
fn oversized_results_are_errors() {
    // Asks for 2^60 positions, which no allocator grants, so nothing is really allocated.
    let zeros = ints(&[0; 1 << 10], &[1 << 10]);
    let shaped: Vec<Tensor> = (0..6)
        .map(|axis| {
            let mut shape = [1; 6];
            shape[axis] = 1 << 10;
            zeros.reshape(&shape.iter().map(|&size| size as isize).collect::<Vec<_>>())
        })
        .collect::<Result<_, _>>()
        .unwrap();
    let indices: Vec<_> = shaped.iter().map(TensorIndex::Tensor).collect();
    assert!(ints(&[0], &[1; 6]).index(&indices).is_err());
}

#[test]
fn clones_are_independent() {
    let original = grid();
    let mut copy = original.clone();
    copy.set_index_scalar(&[ALL], 9i64).unwrap();
    assert_eq!(original.cpu_values::<i64>(), grid().cpu_values::<i64>());
}
