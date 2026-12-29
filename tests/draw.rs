//! Samples of distributions. `tests/test_distributions_parity.py` compares single ones with PyTorch.

use rustorch::{DType, Draw, Tensor, manual_seed};

#[test]
fn samples_have_the_mean_of_their_distribution() {
    manual_seed(3);
    let of = |value: f64| Tensor::from_vec(vec![value; 40_000], vec![40_000]).unwrap();
    for (kind, first, second, mean) in [
        (Draw::Gamma, 0.4, None, 0.4),
        (Draw::Gamma, 2.5, None, 2.5),
        (Draw::Poisson, 4.0, None, 4.0),
        (Draw::Poisson, 60.0, None, 60.0),
        (Draw::Binomial, 9.0, Some(0.3), 2.7),
        (Draw::Binomial, 200.0, Some(0.7), 140.0),
        (Draw::Normal, 5.0, Some(0.5), 5.0),
    ] {
        let samples = Tensor::draw(kind, &of(first), second.map(of).as_ref()).unwrap();
        let found = samples.mean().unwrap();
        let wrong = (found.to(DType::Float32).unwrap().cpu_data().unwrap()[0] - mean).abs();
        assert!(wrong < 0.02 * mean, "{first} {second:?}: {found:?}");
    }
    // Not an endless loop.
    for kind in [Draw::Gamma, Draw::Poisson, Draw::Binomial] {
        let samples = Tensor::draw(kind, &of(f64::NAN), None).unwrap();
        let samples = samples.to(DType::Float32).unwrap().cpu_data().unwrap();
        assert!(samples[0].is_nan());
    }
    let single = of(1.0).to(DType::Float32).unwrap();
    assert!(Tensor::draw(Draw::Gamma, &single, None).is_err());
}
