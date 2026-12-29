use rustorch::{Conv2d, ConvOptions, DType, Padding, Tensor, conv2d, conv2d_with, max_pool2d};

fn numbers(shape: Vec<usize>, start: usize) -> Tensor {
    let data: Vec<f64> = (0..shape.iter().product())
        .map(|index| ((index * 7 + start) % 11) as f64 - 4.0)
        .collect();
    Tensor::from_vec(data, shape).unwrap()
}

#[test]
fn one_filter_adds_each_patch() {
    let image = Tensor::from_vec((1..=9).map(f64::from).collect(), vec![1, 3, 3]).unwrap();
    let ones = Tensor::ones_dtype(vec![1, 1, 2, 2], DType::Float64).unwrap();
    let sums = conv2d(&image, &ones, None, [1, 1], [0, 0]).unwrap();
    assert_eq!(sums.shape, [1, 2, 2]);
    assert_eq!(sums.cpu_values::<f64>().unwrap(), [12.0, 16.0, 24.0, 28.0]);
    let padded = conv2d(&image, &ones, None, [2, 2], [1, 1]).unwrap();
    assert_eq!(padded.cpu_values::<f64>().unwrap(), [1.0, 5.0, 11.0, 28.0]);
}

/// Compares every result with the definition of a convolution.
#[test]
fn equals_the_definition() {
    let sizes = [1, 2, 3];
    for (kernel_height, kernel_width) in sizes.iter().flat_map(|&a| sizes.map(|b| (a, b))) {
        for (stride, padding) in [([1, 1], [0, 0]), ([2, 1], [0, 2]), ([1, 3], [4, 1])] {
            let (image, weight) = (
                numbers(vec![2, 2, 4, 5], 1),
                numbers(vec![3, 2, kernel_height, kernel_width], 6),
            );
            let result = conv2d(&image, &weight, None, stride, padding).unwrap();
            let [_, _, height, width] = result.shape[..] else {
                panic!("a result of shape {:?}", result.shape)
            };
            assert_eq!(height, (4 + 2 * padding[0] - kernel_height) / stride[0] + 1);
            assert_eq!(width, (5 + 2 * padding[1] - kernel_width) / stride[1] + 1);
            let (pixels, filters) = (
                image.cpu_values::<f64>().unwrap(),
                weight.cpu_values::<f64>().unwrap(),
            );
            let mut expected = Vec::new();
            for index in 0..2 * 3 * height * width {
                let (batch, filter) = (index / (3 * height * width), index / (height * width) % 3);
                let (top, left) = (
                    index / width % height * stride[0],
                    index % width * stride[1],
                );
                let mut sum = 0.0;
                for (position, value) in filters
                    .chunks_exact(2 * kernel_height * kernel_width)
                    .nth(filter)
                    .unwrap()
                    .iter()
                    .enumerate()
                {
                    let channel = position / (kernel_height * kernel_width);
                    let y = top + position / kernel_width % kernel_height;
                    let x = left + position % kernel_width;
                    let inside = (padding[0]..padding[0] + 4).contains(&y)
                        && (padding[1]..padding[1] + 5).contains(&x);
                    if inside {
                        let row = (batch * 2 + channel) * 4 + y - padding[0];
                        sum += value * pixels[row * 5 + x - padding[1]];
                    }
                }
                expected.push(sum);
            }
            assert_eq!(result.cpu_values::<f64>().unwrap(), expected);
        }
    }
}

#[test]
fn wrong_sizes_are_errors_and_not_panics() {
    let (image, weight) = (numbers(vec![1, 4, 4], 0), numbers(vec![1, 1, 3, 3], 0));
    let run = |stride, padding| conv2d(&image, &weight, None, stride, padding);
    assert!(run([0, 1], [0, 0]).is_err());
    assert!(run([1, 1], [usize::MAX, 0]).is_err());
    assert!(run([1, 1], [usize::MAX / 2, 0]).is_err());
    assert!(run([1, 1], [1 << 31, 1 << 31]).is_err());
    assert_eq!(run([usize::MAX, 9], [0, 0]).unwrap().shape, [1, 1, 1]);
    let none = Tensor::zeros_dtype(vec![0, 1, 4, 4], DType::Float64).unwrap();
    assert!(conv2d(&none, &weight, None, [1, 1], [1 << 31, 1 << 31]).is_err());
}

#[test]
fn the_layer_trains() {
    let layer = Conv2d::new(2, 3, [3, 3], [1, 1], [1, 1], true, DType::Float64).unwrap();
    let output = layer.forward(&numbers(vec![2, 2, 4, 4], 3)).unwrap();
    assert_eq!(output.shape, [2, 3, 4, 4]);
    output.sum().unwrap().backward().unwrap();
    let [weight, bias] = layer.parameters()[..] else {
        panic!("expected a weight and a bias")
    };
    assert_eq!(weight.grad().unwrap().shape, [3, 2, 3, 3]);
    // Every one of the 2 x 4 x 4 positions adds the bias once.
    let bias = bias.grad().unwrap().cpu_values::<f64>().unwrap();
    assert_eq!(bias, [32.0; 3]);
}

#[test]
fn pooling_with_wrong_or_extreme_sizes() {
    let image = numbers(vec![1, 4, 4], 0);
    let pool = |kernel, stride, padding| max_pool2d(&image, kernel, stride, padding);
    const HUGE: usize = usize::MAX;
    assert!(pool([2, 0], [1, 1], [0, 0]).is_err());
    assert!(pool([2, 2], [1, 0], [0, 0]).is_err());
    assert!(pool([2, 2], [1, 1], [0, 2]).is_err());
    assert!(pool([HUGE, 1], [1, 1], [0, 0]).is_err());
    assert!(pool([HUGE, 1], [1, 1], [HUGE / 2, 0]).is_err());
    assert_eq!(pool([2, 2], [HUGE, HUGE], [1, 1]).unwrap().shape, [1, 1, 1]);
    // Half of a window of 2^31 x 2 may be padding, but its elements cannot be counted.
    assert!(pool([1 << 31, 2], [1, 1], [1 << 30, 0]).is_err());
    // Only the elements that touch the image cost time.
    assert_eq!(
        pool([20_001, 20_001], [1, 1], [10_000, 10_000])
            .unwrap()
            .shape,
        [1, 4, 4]
    );
}

#[test]
fn conv_transpose2d_adds_a_copy_of_the_filter_for_every_pixel() {
    let image = Tensor::from_vec(vec![1.0_f32, 2.0], vec![1, 1, 2]).unwrap();
    let filter = Tensor::from_vec(vec![1.0_f32, 10.0], vec![1, 1, 1, 2]).unwrap();
    let options = rustorch::ConvTransposeOptions::default();
    let result = rustorch::conv_transpose2d(&image, &filter, None, options).unwrap();
    assert_eq!(result.shape, [1, 1, 3]);
    assert_eq!(result.cpu_values::<f32>().unwrap(), [1.0, 12.0, 20.0]);
    // Sizes that overflow are errors.
    for (stride, dilation) in [(usize::MAX, 1), (1, usize::MAX), (usize::MAX / 2, 1)] {
        let options = rustorch::ConvTransposeOptions {
            stride: [1, stride],
            dilation: [1, dilation],
            ..options
        };
        assert!(rustorch::conv_transpose2d(&image, &filter, None, options).is_err());
    }
}

#[test]
fn interpolate2d_mixes_neighbours() {
    let image = Tensor::from_vec(vec![0.0_f32, 4.0], vec![1, 2]).unwrap();
    let resized = |mode| {
        let result = rustorch::interpolate2d(&image, [1, 4], [None; 2], mode).unwrap();
        result.cpu_values::<f32>().unwrap().to_vec()
    };
    let linear = |align_corners| rustorch::Interpolation::Linear { align_corners };
    assert_eq!(resized(linear(false)), [0.0, 1.0, 3.0, 4.0]);
    assert_eq!(
        resized(rustorch::Interpolation::Nearest),
        [0.0, 0.0, 4.0, 4.0]
    );
    for size in [[0, 4], [usize::MAX, 4], [1, usize::MAX]] {
        assert!(rustorch::interpolate2d(&image, size, [None; 2], linear(true)).is_err());
    }
}

/// Small groups of channels are computed without patches.
#[test]
fn groups_give_the_same_with_and_without_gradients() {
    // Eighths, so that every sum is exact in any order.
    let eighths = |shape: Vec<usize>, start: usize| {
        let data = (0..shape.iter().product())
            .map(|index| ((index * 7 + start) % 23) as f32 / 8.0 - 1.5)
            .collect();
        Tensor::from_vec(data, shape).unwrap()
    };
    // (groups, filters of each, channels of each, stride, padding, dilation)
    let cases = [
        (6, 1, 1, [1, 1], [1, 1], [1, 1]),
        (6, 2, 1, [2, 1], [2, 0], [1, 2]),
        (3, 2, 2, [1, 1], [0, 3], [2, 1]),
        (2, 9, 3, [1, 1], [1, 1], [1, 1]),
        (6, 1, 1, [1, 2], [1, 1], [1, 1]),
        (6, 1, 1, [1, 1], [0, 0], [3, 5]),
        (1, 2, 6, [1, 1], [1, 1], [1, 1]),
    ];
    for (groups, filters, channels, stride, padding, dilation) in cases {
        let options = ConvOptions {
            stride,
            padding: Padding::Zeros(padding),
            dilation,
            groups,
        };
        for [height, width] in [[7, 11], [40, 45]] {
            let input = eighths(vec![3, groups * channels, height, width], 1);
            let mut weight = eighths(vec![groups * filters, channels, 3, 3], 4);
            let without = conv2d_with(&input, &weight, None, options).unwrap();
            weight.set_requires_grad(true).unwrap();
            let with = conv2d_with(&input, &weight, None, options).unwrap();
            assert_eq!(without.shape, with.shape);
            assert_eq!(
                without.cpu_values::<f32>().unwrap(),
                with.cpu_values::<f32>().unwrap(),
                "{groups} {filters} {channels} {stride:?} {padding:?} {dilation:?}"
            );
        }
    }
}

/// The gradient must not change how a convolution is computed.
#[test]
fn recording_gradients_does_not_change_a_bit() {
    let thirds = |shape: Vec<usize>, start: usize| {
        let data = (0..shape.iter().product())
            .map(|index| ((index * 7 + start) % 23) as f32 / 3.0 - 3.5)
            .collect();
        Tensor::from_vec(data, shape).unwrap()
    };
    // (image, kernel, stride, padding, dilation)
    let cases = [
        // A single position.
        ([3, 8, 8], [8, 8], [1, 1], Padding::Zeros([0, 0]), [1, 1]),
        // Two and three positions.
        ([9, 8, 9], [8, 8], [1, 1], Padding::Zeros([0, 0]), [1, 1]),
        ([9, 10, 8], [8, 8], [1, 1], Padding::Zeros([0, 0]), [1, 1]),
        ([5, 6, 7], [3, 3], [1, 1], Padding::Zeros([1, 1]), [1, 1]),
        ([5, 9, 20], [3, 2], [2, 3], Padding::Zeros([1, 0]), [1, 2]),
        ([4, 7, 5], [2, 4], [1, 1], Padding::Same, [3, 1]),
        ([2, 40, 40], [5, 5], [1, 1], Padding::Zeros([4, 4]), [1, 1]),
        // Only the middle of the filter ever lies on the image.
        (
            [1, 2, 2],
            [3, 3],
            [1, 1],
            Padding::Same,
            [i64::MAX as usize; 2],
        ),
    ];
    for (image, kernel, stride, padding, dilation) in cases {
        let options = ConvOptions {
            stride,
            padding,
            dilation,
            groups: 1,
        };
        for batch in [1, 9] {
            let input = thirds(vec![batch, image[0], image[1], image[2]], 1);
            let mut weight = thirds(vec![7, image[0], kernel[0], kernel[1]], 4);
            let without = conv2d_with(&input, &weight, None, options).unwrap();
            weight.set_requires_grad(true).unwrap();
            let with = conv2d_with(&input, &weight, None, options).unwrap();
            assert_eq!(without.shape, with.shape);
            assert_eq!(
                without.cpu_values::<f32>().unwrap(),
                with.cpu_values::<f32>().unwrap(),
                "{image:?} {kernel:?} {batch}"
            );
        }
    }
}

/// Compare with the definition, for steps, sizes and groups that take different ways.
#[test]
fn convolutions_are_sums_over_the_filter() {
    // Eighths, so that every sum is exact in any order.
    let eighths = |len: usize, start: usize| -> Vec<f32> {
        let number = |index: usize| ((index * 7 + start) % 23) as f32 / 8.0 - 1.5;
        (0..len).map(number).collect()
    };
    // (groups, filters of each, channels of each, stride, padding, dilation)
    let cases = [
        (1, 20, 5, [1, 1], [1, 1], [1, 1]),
        (1, 20, 5, [2, 2], [1, 1], [1, 1]),
        (1, 13, 2, [1, 3], [0, 2], [2, 1]),
        (1, 7, 3, [3, 5], [2, 4], [1, 3]),
        (1, 1, 6, [2, 2], [1, 1], [1, 1]),
        (4, 1, 1, [2, 2], [1, 1], [1, 1]),
        (4, 2, 1, [1, 3], [1, 0], [2, 2]),
        // A single position in each row, with a step that is larger than the image.
        (4, 1, 1, [1, 90], [1, 1], [1, 1]),
        (1, 9, 2, [1, 90], [1, 1], [1, 1]),
        // A single row, with the largest step.
        (1, 20, 2, [usize::MAX / 2, 1], [1, 1], [1, 1]),
    ];
    for (groups, filters, channels, stride, padding, dilation) in cases {
        for [height, width] in [[7, 11], [9, 34], [12, 65]] {
            let (batch, image) = (2, groups * channels * height * width);
            let input = eighths(batch * image, 1);
            let weight = eighths(groups * filters * channels * 9, 4);
            let options = ConvOptions {
                stride,
                padding: Padding::Zeros(padding),
                dilation,
                groups,
            };
            let result = conv2d_with(
                &Tensor::from_vec(input.clone(), vec![batch, groups * channels, height, width])
                    .unwrap(),
                &Tensor::from_vec(weight.clone(), vec![groups * filters, channels, 3, 3]).unwrap(),
                None,
                options,
            )
            .unwrap();
            let (rows, columns) = (result.shape[2], result.shape[3]);
            for (index, &value) in result.cpu_values::<f32>().unwrap().iter().enumerate() {
                let (row, column) = (index / columns % rows, index % columns);
                let index = index / (rows * columns);
                let (picture, filter) = (index / (groups * filters), index % (groups * filters));
                let mut expected = 0.0;
                for place in 0..channels * 9 {
                    let channel = filter / filters * channels + place / 9;
                    let y = row * stride[0] + place / 3 % 3 * dilation[0];
                    let x = column * stride[1] + place % 3 * dilation[1];
                    let (y, x) = (y.wrapping_sub(padding[0]), x.wrapping_sub(padding[1]));
                    if y < height && x < width {
                        let pixel = picture * image + (channel * height + y) * width + x;
                        expected += input[pixel] * weight[filter * channels * 9 + place];
                    }
                }
                assert_eq!(
                    value, expected,
                    "{groups} {filters} {stride:?} {width} {index}"
                );
            }
        }
    }
}
