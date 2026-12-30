use rustorch::{Complex32, Complex64, Complex128, DType, Scalar, Tensor, TensorIndex};

#[test]
fn views_share_the_memory() {
    let memory = Tensor::new((0..7).map(|x| x as f32).collect(), vec![7]).unwrap();
    let six = TensorIndex::Slice {
        start: None,
        stop: Some(6),
        step: 1,
    };
    let pairs = memory.index(&[six]).unwrap().reshape(&[3, 2]).unwrap();
    let mut z = pairs.view_as_complex().unwrap();
    let first = [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)].map(|(re, im)| Complex64 { re, im });
    let row = z.reshape(&[3]).unwrap();
    assert_eq!(
        row.add_scalar(0.0)
            .unwrap()
            .cpu_values::<Complex64>()
            .unwrap(),
        first
    );
    z.set_index_scalar(&[TensorIndex::Ellipsis], 1.5).unwrap();
    // The last number belongs to no pair, and must stay as it was.
    let expected = [1.5, 0.0, 1.5, 0.0, 1.5, 0.0, 6.0];
    assert_eq!(
        memory.add_scalar(0.0).unwrap().cpu_data().unwrap(),
        expected
    );
    assert_eq!(
        z.real().unwrap().sum().unwrap().item().unwrap(),
        Scalar::Float(4.5)
    );
    assert!(memory.view_as_complex().is_err());
    assert!(pairs.view_as_real().is_err());
    assert_eq!(std::mem::size_of::<Complex32>(), 4);
}

#[test]
fn transforms_undo_each_other() {
    for len in [1usize, 2, 5, 8, 12, 97, 360] {
        let values: Vec<f64> = (0..len).map(|x| ((x * x) as f64).sin()).collect();
        let x = Tensor::from_vec(values.clone(), vec![len]).unwrap();
        let half = x.rfft(0, 1.0).unwrap();
        assert_eq!(
            (half.dtype(), &half.shape[..]),
            (DType::Complex128, &[len / 2 + 1][..])
        );
        let back = half.irfft(0, len, 1.0 / len as f64).unwrap();
        for (x, y) in values.iter().zip(back.cpu_values::<f64>().unwrap()) {
            assert!((x - y).abs() < 1e-13, "{len}: {x} and {y}");
        }
        let whole = x.to(DType::Complex128).unwrap().fft(0, false, 1.0).unwrap();
        let again = whole.fft(0, true, 1.0 / len as f64).unwrap();
        for (x, y) in values.iter().zip(again.cpu_values::<Complex128>().unwrap()) {
            assert!(
                (x - y.re).abs() < 1e-13 && y.im.abs() < 1e-13,
                "{len}: {x} and {y:?}"
            );
        }
        assert!(half.irfft(0, len + 2, 1.0).is_err());
    }
}
