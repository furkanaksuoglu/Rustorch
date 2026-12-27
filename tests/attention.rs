use rustorch::{Tensor, scaled_dot_product_attention as attention};

fn values(shape: &[usize], seed: i64) -> Tensor {
    let len = shape.iter().product::<usize>() as i64;
    let data = (0..len).map(|i| ((i * 37 + seed) % 23 - 11) as f64 / 7.0);
    Tensor::from_vec(data.collect(), shape.to_vec()).unwrap()
}

/// Each gradient against the change of the result when one input element moves a little.
#[test]
fn gradients_fit_the_slope_of_the_result() {
    for causal in [false, true] {
        let shapes = [[2, 3, 4], [2, 5, 4], [2, 5, 2]];
        let factors = values(&[2, 3, 2], 5);
        let result = |inputs: &[Tensor; 3]| {
            let [query, key, value] = inputs;
            let mixed = attention(query, key, value, causal, None).unwrap();
            mixed.mul(&factors).unwrap().sum().unwrap()
        };
        let mut inputs = [0, 1, 2].map(|index| values(&shapes[index], index as i64));
        inputs
            .iter_mut()
            .for_each(|input| input.set_requires_grad(true).unwrap());
        result(&inputs).backward().unwrap();
        for index in 0..3 {
            let slopes = inputs[index]
                .grad()
                .unwrap()
                .cpu_values::<f64>()
                .unwrap()
                .to_vec();
            let start = inputs[index].cpu_values::<f64>().unwrap().to_vec();
            for (element, slope) in slopes.iter().enumerate() {
                let moved = |step: f64| {
                    let mut data = start.clone();
                    data[element] += step;
                    let mut inputs = inputs.each_ref().map(Tensor::detach);
                    inputs[index] = Tensor::from_vec(data, shapes[index].to_vec()).unwrap();
                    result(&inputs).cpu_values::<f64>().unwrap()[0]
                };
                let expected = (moved(1e-5) - moved(-1e-5)) / 2e-5;
                assert!(
                    (slope - expected).abs() < 1e-8,
                    "{index} {element} {slope} {expected}"
                );
            }
        }
    }
}

#[test]
fn sizes_that_do_not_fit_are_errors() {
    let run = |q: &[usize], k: &[usize], v: &[usize]| {
        attention(&values(q, 0), &values(k, 0), &values(v, 0), false, None)
    };
    assert_eq!(run(&[3, 4], &[5, 4], &[5, 2]).unwrap().shape, [3, 2]);
    assert!(run(&[3, 4], &[5, 3], &[5, 2]).is_err());
    assert!(run(&[3, 4], &[5, 4], &[4, 2]).is_err());
    assert!(run(&[2, 3, 4], &[5, 4], &[5, 2]).is_err());
    assert!(run(&[0, 4], &[5, 4], &[5, 2]).is_err());
    assert!(run(&[4], &[5, 4], &[5, 2]).is_err());
}
