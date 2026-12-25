use rustorch::Tensor;

#[test]
fn argmax_takes_the_first_of_equal_elements() {
    let x = Tensor::from_vec(vec![1i64, 7, 7, 2, 0, 9], vec![2, 3]).unwrap();
    let positions = |tensor: Tensor| tensor.cpu_values::<i64>().unwrap();
    assert_eq!(positions(x.argmax(Some(1), false).unwrap()), &[1, 2]);
    assert_eq!(positions(x.argmin(None, false).unwrap()), &[4]);
    assert!(x.argmax(Some(2), false).is_err());
}

#[test]
fn samples_stay_in_range() {
    let numbers = Tensor::randint(-3, 3, vec![500]).unwrap();
    let numbers = numbers.cpu_values::<i64>().unwrap();
    assert!((-3..3).all(|wanted| numbers.contains(&wanted)));
    assert!(numbers.iter().all(|number| (-3..3).contains(number)));
    assert!(Tensor::randint(1, 1, vec![1]).is_err());
    let weights = Tensor::new(vec![0.0, 2.0, 1.0], vec![3]).unwrap();
    let chosen = weights.multinomial(100, true).unwrap();
    assert!(!chosen.cpu_values::<i64>().unwrap().contains(&0));
}
