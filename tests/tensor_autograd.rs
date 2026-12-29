use rustorch::{
    Adam, AdamOptions, DType, Linear, Optimizer, Reduction, Sgd, SgdOptions, Tensor, TensorIndex,
    no_grad,
};

fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    let mut tensor = Tensor::new(values.to_vec(), shape.to_vec()).unwrap();
    tensor.set_requires_grad(true).unwrap();
    tensor
}

fn grad(tensor: &Tensor) -> Vec<f32> {
    tensor.grad().unwrap().cpu_data().unwrap()
}

#[test]
fn gradients_flow_through_matmul_mul_and_broadcasting() {
    let w = leaf(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = leaf(&[0.5], &[1]);
    let x = Tensor::new(vec![1.0, -1.0], vec![2]).unwrap();
    let error = w.matmul(&x).unwrap().sub(&b).unwrap();
    error
        .mul(&error)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    // error = [-1.5, -1.5]
    assert_eq!(grad(&w), [-3.0, 3.0, -3.0, 3.0]);
    assert_eq!(grad(&b), [6.0]);
    assert!(x.grad().is_none());
}

#[test]
fn gradients_accumulate_until_cleared() {
    let x = leaf(&[1.0, 2.0], &[2]);
    let y = x.mul(&x).unwrap();
    let weights = Tensor::new(vec![1.0, 10.0], vec![2]).unwrap();
    y.backward_with(Some(&weights), true).unwrap();
    y.backward_with(Some(&weights), false).unwrap();
    assert_eq!(grad(&x), [4.0, 80.0]);
    let error = y.backward_with(Some(&weights), false).unwrap_err();
    assert!(error.to_string().contains("second time"));
    x.clear_grad();
    assert!(x.grad().is_none());
}

#[test]
fn recording_can_be_stopped() {
    let mut x = leaf(&[1.0], &[1]);
    assert!(!no_grad(|| x.add(&x)).unwrap().requires_grad());
    assert!(!x.detach().requires_grad() && x.detach().shares_storage(&x));
    let index = [TensorIndex::Select(0)];
    assert!(x.set_index_scalar(&index, 2.0).is_err());
    no_grad(|| x.set_index_scalar(&index, 2.0)).unwrap();
    assert_eq!(x.cpu_data().unwrap(), [2.0]);
    assert!(std::panic::catch_unwind(|| no_grad(|| panic!("restores recording"))).is_err());
    assert!(x.add(&x).unwrap().requires_grad());
}

#[test]
fn clones_and_conversions_are_differentiable() {
    let x = leaf(&[3.0], &[]);
    let copy = x.clone();
    assert!(copy.requires_grad() && !copy.is_leaf() && !copy.shares_storage(&x));
    let double = copy.to(DType::Float64).unwrap();
    double.mul(&double).unwrap().backward().unwrap();
    assert_eq!(grad(&x), [6.0]);
    assert!(
        Tensor::zeros_dtype(vec![1], DType::Int64)
            .unwrap()
            .set_requires_grad(true)
            .is_err()
    );
}

#[test]
fn a_mean_squared_error_has_gradients() {
    let x = leaf(&[1.0, 4.0], &[2]);
    let target = Tensor::new(vec![2.0, 2.0], vec![2]).unwrap();
    let loss = x.sub(&target).unwrap().square().unwrap().mean().unwrap();
    loss.backward().unwrap();
    assert_eq!(grad(&x), [-1.0, 2.0]);
    x.clear_grad();
    // The gradient of 8 / sqrt(x) is -4 / x^1.5.
    let y = x.sqrt().unwrap().rdiv_scalar(8.0).unwrap();
    y.sum().unwrap().backward().unwrap();
    assert_eq!(grad(&x), [-4.0, -0.5]);
}

#[test]
fn views_and_indexing_have_gradients() {
    let x = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let rows = Tensor::from_vec(vec![1i64, 1, 0], vec![3]).unwrap();
    let column = [TensorIndex::Select(2)];
    let picked = x.t().unwrap().index(&column).unwrap();
    assert!(picked.shares_storage(&x));
    let picked = picked.index(&[TensorIndex::Tensor(&rows)]).unwrap();
    picked.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(grad(&x), [0.0, 0.0, 6.0, 0.0, 0.0, 24.0]);
}

#[test]
fn selections_and_joins_send_gradients_to_the_chosen_input() {
    let x = leaf(&[-1.0, 0.0, 2.0], &[3]);
    let y = leaf(&[1.0, 0.0, 1.0], &[3]);
    let relu = x.clamp_scalar(Some(0.0.into()), None).unwrap();
    let largest = x.maximum(&y).unwrap();
    let joined = Tensor::cat(&[&relu, &largest], 0).unwrap();
    let weights = Tensor::new(vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0], vec![6]).unwrap();
    joined.backward_with(Some(&weights), false).unwrap();
    assert_eq!(grad(&x), [0.0, 12.0, 33.0]);
    assert_eq!(grad(&y), [10.0, 10.0, 0.0]);
}

#[test]
fn sgd_updates_parameters_with_momentum() {
    let x = leaf(&[1.0, 2.0], &[2]);
    let without_gradient = leaf(&[5.0], &[1]);
    let options = SgdOptions {
        lr: 0.5,
        momentum: 0.5,
        ..Default::default()
    };
    let mut sgd = Sgd::new(options).unwrap();
    for _ in 0..2 {
        x.sum().unwrap().backward().unwrap();
        sgd.step(&[&x, &without_gradient]).unwrap();
        x.clear_grad();
    }
    // The changes are 0.5 * 1 and 0.5 * (0.5 * 1 + 1).
    assert_eq!(x.cpu_data().unwrap(), [-0.25, 0.75]);
    assert_eq!(without_gradient.cpu_data().unwrap(), [5.0]);
    assert!(x.requires_grad() && x.is_leaf());
    assert!(sgd.step(&[&x]).is_err());
    without_gradient.sum().unwrap().backward().unwrap();
    assert!(sgd.step(&[&without_gradient, &x]).is_err());
    assert_eq!(without_gradient.cpu_data().unwrap(), [5.0]);
    let nesterov = SgdOptions {
        nesterov: true,
        ..Default::default()
    };
    assert!(Sgd::new(nesterov).is_err());
}

#[test]
fn adam_moves_each_element_by_the_learning_rate_first() {
    for options in [AdamOptions::default(), AdamOptions::adamw()] {
        let x = leaf(&[1.0, -2.0], &[2]);
        let mut adam = Adam::new(AdamOptions { lr: 0.5, ..options }).unwrap();
        x.square().unwrap().sum().unwrap().backward().unwrap();
        adam.step(&[&x]).unwrap();
        // AdamW also multiplies by 1 - 0.5 * 0.01 first.
        let kept = 1.0 - 0.5 * options.weight_decay as f32;
        let values = x.cpu_data().unwrap();
        assert!((values[0] - (kept - 0.5)).abs() < 1e-6);
        assert!((values[1] - (0.5 - 2.0 * kept)).abs() < 1e-6);
        let other = leaf(&[1.0], &[1]);
        other.sum().unwrap().backward().unwrap();
        assert!(adam.step(&[&other]).is_err());
    }
    for betas in [[1.0, 0.9], [0.9, -0.1], [f64::NAN, 0.9]] {
        let options = AdamOptions::default();
        assert!(Adam::new(AdamOptions { betas, ..options }).is_err());
    }
}

#[test]
fn a_linear_layer_learns() {
    let layer = Linear::new(2, 1, true, DType::Float32).unwrap();
    assert_eq!(layer.weight.shape, [1, 2]);
    let x = Tensor::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![3, 2]).unwrap();
    let y = Tensor::new(vec![3.0, 4.0, 6.0], vec![3, 1]).unwrap();
    let mut sgd = Sgd::new(SgdOptions {
        lr: 0.3,
        ..Default::default()
    })
    .unwrap();
    for _ in 0..1000 {
        let loss = layer.forward(&x).unwrap().mse_loss(&y, Reduction::Mean);
        loss.unwrap().backward().unwrap();
        sgd.step(&layer.parameters()).unwrap();
        layer.parameters().iter().for_each(|p| p.clear_grad());
    }
    let weight = layer.weight.cpu_data().unwrap();
    assert!((weight[0] - 2.0).abs() < 1e-3 && (weight[1] - 3.0).abs() < 1e-3);
    let without_bias = Linear::new(2, 1, false, DType::Float64).unwrap();
    assert!(without_bias.bias.is_none() && without_bias.parameters().len() == 1);
    assert!(Linear::new(2, 1, true, DType::Int64).is_err());
}

#[test]
fn losses_have_values_and_gradients() {
    let x = leaf(&[0.0, 0.0, 5.0, 1.0], &[2, 2]);
    let target = Tensor::from_vec(vec![1_i64, -100], vec![2]).unwrap();
    let loss = x.cross_entropy(&target, -100, Reduction::Mean).unwrap();
    assert!((loss.cpu_data().unwrap()[0] - 2.0_f32.ln()).abs() < 1e-6);
    loss.backward().unwrap();
    assert_eq!(grad(&x), [0.5, -0.5, 0.0, 0.0]);
    let outside = Tensor::from_vec(vec![1_i64, 2], vec![2]).unwrap();
    assert!(x.cross_entropy(&outside, -100, Reduction::Sum).is_err());
    x.clear_grad();
    let target = Tensor::zeros(vec![2, 2]).unwrap();
    let loss = x.mse_loss(&target, Reduction::Mean).unwrap();
    assert_eq!(loss.cpu_data().unwrap(), [6.5]);
    loss.backward().unwrap();
    assert_eq!(grad(&x), [0.0, 0.0, 2.5, 0.5]);
}

#[test]
fn activations_have_values_and_gradients() {
    let x = leaf(&[-1.0, 0.0, 2.0], &[3]);
    let y = x.relu().unwrap();
    assert_eq!(y.cpu_data().unwrap(), [0.0, 0.0, 2.0]);
    y.sum().unwrap().backward().unwrap();
    assert_eq!(grad(&x), [0.0, 0.0, 1.0]);
    let zero = leaf(&[0.0, 0.0], &[2]);
    zero.sigmoid().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(grad(&zero), [0.25, 0.25]);
    zero.clear_grad();
    zero.tanh().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(grad(&zero), [1.0, 1.0]);
    zero.clear_grad();
    let weights = Tensor::new(vec![1.0, 0.0], vec![2]).unwrap();
    let y = zero.softmax(0).unwrap();
    assert_eq!(y.cpu_data().unwrap(), [0.5, 0.5]);
    y.mul(&weights).unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(grad(&zero), [0.25, -0.25]);
    zero.clear_grad();
    let y = zero.log_softmax(-1).unwrap();
    y.mul(&weights).unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(grad(&zero), [0.5, -0.5]);
    assert!(x.softmax(1).is_err());
}

#[test]
fn products_and_extremes_have_gradients() {
    let x = leaf(&[2.0, 0.0, 5.0, 3.0, 4.0, 4.0], &[2, 3]);
    x.prod_dim(1, false)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(grad(&x), [0.0, 10.0, 0.0, 16.0, 12.0, 12.0]);
    x.clear_grad();
    x.amax_dims(&[1], false)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(grad(&x), [0.0, 0.0, 1.0, 0.0, 0.5, 0.5]);
}

#[test]
fn operations_without_a_rule_are_errors() {
    let x = leaf(&[1.0, 2.0], &[2, 1]);
    let mut target = Tensor::zeros(vec![2, 1]).unwrap();
    let result = target.set_index(&[TensorIndex::Ellipsis], &x);
    assert!(result.unwrap_err().to_string().contains("gradients yet"));
}

#[test]
fn an_impossible_accumulation_changes_no_gradient() {
    let mut b = leaf(&[1.0, 2.0], &[2]);
    let a = leaf(&[3.0, 4.0], &[2]);
    a.sum().unwrap().backward().unwrap();
    b.shape = vec![1];
    b.sum().unwrap().backward().unwrap();
    b.shape = vec![2];
    assert!(a.add(&b).unwrap().sum().unwrap().backward().is_err());
    assert_eq!((grad(&a), grad(&b)), (vec![1.0, 1.0], vec![1.0]));
}

#[test]
fn a_changed_view_shape_is_an_error_in_backward() {
    let first = [TensorIndex::Slice {
        start: Some(0),
        stop: Some(1),
        step: 1,
    }];
    let x = leaf(&[1.0; 6], &[6]);
    let mut view = x.index(&first).unwrap().index(&first).unwrap();
    view.shape = vec![5];
    assert!(view.sum().unwrap().backward().is_err());
    assert!(x.grad().is_none());
}

#[test]
fn a_changed_result_rank_is_an_error_in_backward() {
    let x = leaf(&[1.0, 2.0], &[1, 2]);
    let mut double = x.add(&x).unwrap();
    double.shape = vec![2];
    double.strides = vec![1];
    assert!(double.sum().unwrap().backward().is_err());
    assert!(x.grad().is_none());
}

#[test]
fn item_reads_one_element() {
    let values = Tensor::from_vec(vec![1.5f32, 2.5], vec![2]).unwrap();
    assert!(values.item().is_err());
    let total = values.sum().unwrap().item().unwrap();
    assert!(matches!(total, rustorch::Scalar::Float(value) if value == 4.0));
}

#[test]
fn safetensors_files_keep_names_and_values() {
    let path = std::env::temp_dir().join(format!("rustorch-{}.safetensors", std::process::id()));
    let weight = Tensor::from_vec(vec![1.5f64, -2.0], vec![2, 1]).unwrap();
    rustorch::save_safetensors(&path, &[("weight", &weight)]).unwrap();
    let loaded = rustorch::load_safetensors(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].0, "weight");
    assert_eq!(loaded[0].1.shape, [2, 1]);
    assert_eq!(
        loaded[0].1.sum().unwrap().item().unwrap(),
        rustorch::Scalar::Float(-0.5)
    );
}

#[test]
fn gradients_of_parts_do_not_change_shared_gradients() {
    let mut leaves = [1.0, 2.0].map(|value| Tensor::from_vec(vec![value; 4], vec![4]).unwrap());
    leaves
        .iter_mut()
        .for_each(|leaf| leaf.set_requires_grad(true).unwrap());
    let [a, b] = leaves.each_ref().map(|leaf| leaf.mul_scalar(1.0).unwrap());
    let part = |start| {
        let range = TensorIndex::Slice {
            start: Some(start),
            stop: Some(start + 2),
            step: 1,
        };
        a.index(&[range]).unwrap()
    };
    // The parts are older than the sum, which gives `a` and `b` the same gradient first.
    let parts = part(0)
        .mul_scalar(3.0)
        .unwrap()
        .add(&part(1).mul_scalar(5.0).unwrap())
        .unwrap();
    let total = a
        .add(&b)
        .unwrap()
        .sum()
        .unwrap()
        .add(&parts.sum().unwrap())
        .unwrap();
    total.backward().unwrap();
    let gradient = |leaf: &Tensor| leaf.grad().unwrap().cpu_values::<f64>().unwrap().to_vec();
    assert_eq!(gradient(&leaves[0]), [4.0, 9.0, 6.0, 1.0]);
    assert_eq!(gradient(&leaves[1]), [1.0; 4]);
}

#[test]
fn gradients_have_gradients() {
    let x = leaf(&[1.0, 2.0, -3.0], &[3]);
    let total = x.mul(&x).unwrap().mul(&x).unwrap().sum().unwrap();
    let next = |total: &Tensor| {
        let mut found = total.gradients_with_graph(&[&x], None).unwrap();
        found.pop().unwrap().unwrap()
    };
    let first = next(&total);
    let second = next(&first.sum().unwrap());
    let third = next(&second.sum().unwrap());
    assert_eq!(first.cpu_data().unwrap(), [3.0, 12.0, 27.0]);
    assert_eq!(second.cpu_data().unwrap(), [6.0, 12.0, -18.0]);
    assert_eq!(third.cpu_data().unwrap(), [6.0; 3]);
    // Without a graph, there is nothing to ask again.
    let plain = total.gradients(&[&x], None, true).unwrap();
    assert!(!plain[0].as_ref().unwrap().requires_grad());
    // The leaf itself has collected nothing.
    assert!(x.grad().is_none());
}

#[test]
fn a_missing_derivative_is_an_error_for_every_input() {
    let (a, b) = (leaf(&[1.0], &[1]), leaf(&[2.0], &[1]));
    let result = a.detach().without_derivative(&[&a, &b], "mystery").unwrap();
    for input in [&a, &b] {
        let error = result.gradients(&[input], None, true).unwrap_err();
        assert!(error.to_string().contains("mystery"));
    }
}
