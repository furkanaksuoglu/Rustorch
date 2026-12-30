# Changelog

## Unreleased — The same training as in PyTorch for the same seed

- **Changed:** random numbers follow the order in memory, as in PyTorch. This changes `dropout`, `rand_like`, `randn_like`, `randint_like`, `nn.init` and functions such as `normal_` for transposed tensors, and so the training of `Transformer` layers with `batch_first=True` and dropout.
- **Changed:** `trunc_normal_`, `alpha_dropout`, `rrelu`, and `bernoulli` with a number give the same random numbers as in PyTorch.
- Fixed: lazy layers such as `LazyLinear` used random numbers when they were made, so everything after them was different from PyTorch for the same `manual_seed`.
- Fixed: `F.dropout1d` and `F.dropout3d` drop whole channels also for one sample without a batch.
- Fixed: `normal_` and `randn_like` for whole numbers, and `bernoulli_` with a number for complex tensors, are errors as in PyTorch.
- Added: numbers of NumPy, such as `numpy.int64(3)` and `numpy.float32(0.5)`, work as sizes, dimensions and values.
- Different from PyTorch: results of functions such as `relu`, `clone` or `expand` are in the usual order in memory. For the same seed, random numbers can so be others for the result of a transposed tensor, or for an expanded tensor that is transposed.

## Unreleased — Sparse tensors and mixed precision

- Sparse tensors in all layouts of PyTorch: `sparse_coo_tensor`, `sparse_csr_tensor`, `sparse_csc_tensor`, `sparse_bsr_tensor`, `sparse_bsc_tensor`, `to_sparse`, `to_dense`, `coalesce` and `sparse_mask`; arithmetic, products with dense and sparse matrices, sums, `cat`, `stack`, indexing and other functions; `rustorch.sparse` with `mm`, `sum`, `softmax`, `addmm`, `sampled_addmm` and `spdiags`. They have gradients, and can be saved in `.pt` files. A function that cannot work with them raises an error.
- `Embedding` and `embedding_bag` with `sparse=True`, and `gather` with `sparse_grad=True`, give sparse gradients. `optim.SparseAdam`, `SGD` and `Adagrad` use them, and only touch the rows that have a gradient.
- `amp.autocast` on the CPU with `bfloat16` and `float16`, also as a decorator, with PyTorch's choice of the type for each function, and `amp.GradScaler`. `utils.checkpoint` keeps the settings.
- Hooks for all modules at once: `nn.modules.module.register_module_forward_hook`, `register_module_forward_pre_hook`, `register_module_full_backward_hook` and the others.
- `rustorch.testing` with `assert_close`, `assert_allclose` and `make_tensor`.
- **Changed:** `Embedding(sparse=True)` gave a normal gradient before, and now gives a sparse one.
- Fixed: `Conv3d` starts with the same weights as in PyTorch for the same `manual_seed`. `isclose` of `bool` tensors ignored `rtol` and `atol`.
- Different from PyTorch 2.9.1: positions outside of a sparse tensor are always an error, not only with `check_invariants=True`. Some functions also work with layouts where PyTorch raises an error. The gradient of `sparse.softmax` for a negative `dim` is the right one. A product of two sparse matrices also works for `csr` without Intel's MKL.
- Also different: the gradient of a sparse tensor that is not coalesced is a copy, so changing it in place is an error; set `x.grad = ...` instead. A gradient with positions that its sparse tensor does not have is an error, too. `autocast` is off inside of `backward`, also in your own hooks and functions there.
- After a program has made its first sparse tensor or used `autocast`, each function call takes about half a microsecond longer.
- Missing: `sparse.spsolve`, semi-structured sparse tensors, and `testing.FileCheck`.

## Unreleased — Complex numbers and Fourier transforms

- Tensors can be `complex64` and `complex128`, with PyTorch's rules for mixed types, and gradients. Nearly all functions that have a meaning for complex numbers take them; the others, such as `max` and `sort`, raise an error. `complex32` works, too, but is rounded much more.
- New functions: `complex`, `polar`, `real`, `imag`, `angle`, `sgn`, `conj`, `view_as_real`, `view_as_complex`, `isreal` and others. `x.real`, `x.imag` and `view_as_real` share the memory of `x`, and so does `view` with a dtype between complex numbers and floats.
- `rustorch.fft` with all functions of PyTorch, for any length, also for prime numbers; `stft` and `istft`; `signal.windows`.
- `linalg.eig` and `linalg.eigvals`, also for real matrices. All other functions of `linalg` take complex matrices.
- Layers such as `Linear` and `Conv2d`, the optimizers, NumPy arrays, `.pt` files and safetensors files work with complex numbers.
- **Changed:** `rustorch.complex64`, `rustorch.fft` and `from_numpy` with complex numbers no longer raise an error.
- Fixed: the second derivative of `det` was wrong for matrices that are singular or almost singular, and `slogdet` of several matrices raised an error in `backward` after `sum()`.
- Different from PyTorch: `conj()`, `mH` and `adjoint()` of complex numbers make a copy, and `is_conj()` is always false. `eig` can return the eigenvalues in another order, and the vectors of `eig`, `eigh` and `svd` can have another phase. As in PyTorch, a loss that depends on this phase is an error.
- Also different: `polar` has the right gradient for sizes that are 0 or negative. The gradient of `cholesky` for a complex matrix has real numbers on its diagonal. The imaginary part of `logcumsumexp` can differ by a multiple of 2π. `view` with another dtype only works between complex numbers and their parts.

## Unreleased — Your own gradients and gradients of gradients

- `create_graph=True` for `backward` and `autograd.grad`: gradients of gradients, as often as you like. Only a few functions raise an error there, such as `ctc_loss`, which PyTorch cannot differentiate twice either, and samples of `Gamma` and `Dirichlet`.
- `autograd.Function` for operations with your own `forward` and `backward`, with everything around it: `save_for_backward`, `mark_dirty`, `mark_non_differentiable`, `set_materialize_grads`, `setup_context`, `needs_input_grad`, `once_differentiable`, and `jvp`.
- Hooks: `register_hook`, `register_post_accumulate_grad_hook`, `grad_fn` with `next_functions`, `register_hook` and `register_prehook`, `autograd.graph` with `saved_tensors_hooks`, `register_multi_grad_hook` and `GradientEdge`, and `register_full_backward_hook`, `register_full_backward_pre_hook` and `register_backward_hook` of modules.
- `rustorch.func` with `grad`, `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `vmap`, `linearize`, `functional_call` and `stack_module_state`; `autograd.functional`; `autograd.forward_ad`; `autograd.gradcheck` and `gradgradcheck`; `autograd.detect_anomaly`.
- `utils.checkpoint` computes parts of a model again in `backward`, and so needs less memory. Both ways of PyTorch work, with and without `use_reentrant`.
- `autograd.grad` takes `is_grads_batched` and `materialize_grads`, and `backward` takes `inputs`.
- `ExponentialFamily.entropy` and the general `kl_divergence` have gradients. PyTorch leaves out a part of the gradient of this entropy.
- **Changed:** `Tensor::without_derivative` in Rust takes all inputs of the function. New in Rust: `Tensor::gradients_with_graph`.
- Fixed: `autograd.grad` for only the second input of a function without a derivative, as in `special.gammainc`, said that the input was not used. Now it is the same error as for the first one.
- Different from PyTorch 2.9.1: the second derivative of `weight_norm` is the right one. A function that only defines `jvp` also has a `backward`.
- Also different: `no_grad` inside of `func.jvp`, `jacfwd`, `hessian`, `linearize` or a `dual_level` is an error, because the tangents need the graph here. PyTorch still computes them. Dual tensors have `requires_grad=True`. `mark_dirty` is an error for a tensor whose memory another tensor shares.
- Fixed: a tensor keeps its hooks, and its graph still reaches it, after `x.data = y` with the same shape and type. `x.grad = None` also works for a result after `retain_grad`.
- `vmap` is a loop here, so it is not faster than one. `jacrev`, `jacfwd` and `hessian` run once for each number of the result, and forward mode uses two backward runs. The results are the same, but large ones take longer than in PyTorch. `vmap` cannot run over 0 parts.
- Missing: selective checkpoints.

## Unreleased — Distributions and special functions

- `rustorch.distributions` with everything PyTorch has there: 42 distributions such as `Normal`, `Categorical`, `Gamma`, `Dirichlet`, `MultivariateNormal`, `Wishart` and `MixtureSameFamily`, all transforms and constraints, `biject_to`, `transform_to`, `kl_divergence` for all pairs of PyTorch, and `register_kl` for your own. Samples have gradients wherever PyTorch has them.
- `rustorch.special` with all 56 functions of PyTorch, such as `i0e`, `erfcx`, `ndtri`, `log_ndtr`, `zeta`, the Bessel functions, `airy_ai` and the Chebyshev, Hermite, Laguerre and Legendre polynomials.
- **Changed:** `poisson`, `binomial`, `geometric_`, `log_normal_` and the samples of all distributions are the same as in PyTorch for the same `manual_seed`. Before, the first four gave other numbers. Exceptions: `Wishart`, and `Exponential`, `Bernoulli`, `Pareto`, `Weibull` and a single sample of `Categorical` where PyTorch uses Intel's MKL, as on most Linux and Windows computers.
- **Changed:** `backward` through a function without a derivative raises `NotImplementedError`, as in PyTorch, and no longer `ValueError`.
- Fixed: `zeta` with huge exponents was nan, `softplus` of numbers below -30 lost its digits and became 0, and `binomial` was not exact for counts above a billion.
- Different from PyTorch 2.9.1, whose results are wrong there: `Wishart` draws samples again if they are singular, not if they are good, and its `kl_divergence` is never negative. `Kumaraswamy.mode` is a number, and `Weibull.mode` is 0 for concentrations below 1. `GeneralizedPareto` takes `float64`. `kl_divergence` from `Pareto` to `Normal` marks the right rows as infinite. The Bessel functions `j0`, `j1`, `y0`, `y1` and `airy_ai` are exact near their zeros, `ndtr` is not 0 for numbers below -6, `i0` and `i1` of infinity are infinite and not nan, and the gradients of `log_ndtr` and of samples of `Gamma`, `Beta` and `Dirichlet` have more correct digits.
- Slower than PyTorch: the gradients of samples of `Gamma`, `Beta`, `Dirichlet` and those that use them, about 2 to 10 times, because they are computed to 8 digits and not to 4.

## Unreleased — Linear algebra

- `rustorch.linalg` with all functions of PyTorch except `eig` and `eigvals`, whose results are complex numbers: equations (`solve`, `lstsq`, `solve_triangular`, `lu_solve`, `ldl_solve`), decompositions (`svd`, `eigh`, `qr`, `lu`, `cholesky`, `ldl_factor`), `inv`, `pinv`, `det`, `slogdet`, `matrix_exp`, `matrix_rank`, `cond`, all matrix norms and others. They work on batches, and have gradients wherever PyTorch has them.
- The older names, also as methods: `inverse`, `det`, `logdet`, `svd`, `qr`, `cholesky`, `cholesky_solve`, `lu`, `lu_unpack`, `triangular_solve`, `geqrf`, `ormqr`, `pinverse`, `matrix_exp`, and `svd_lowrank`, `pca_lowrank` and `lobpcg`. `matrix_power` takes negative exponents, and `norm` takes `"nuc"`.
- `nn.utils.parametrizations.orthogonal` keeps the weights of a layer orthogonal while it is trained.
- Different from PyTorch: the vectors of `svd` and `eigh` can have the opposite sign, which is just as correct. Both compute in `float64` and round the result.
- Different from PyTorch: the gradient of `det` is also right for a matrix with one zero on the diagonal, where PyTorch 2.9.1 can return 0. `cholesky_solve` and `cholesky_inverse` give no gradient to the half of the triangle that they do not read. `cond` has a gradient for all norms. `lobpcg` computes all eigenvalues exactly and ignores the options for approximations. `svdvals`, `pinv`, `matrix_rank` and `cond` always raise `LinAlgError` for numbers that are not finite; PyTorch sometimes returns a number. `matrix_exp` refuses half precision, where PyTorch 2.9.1 returns wrong numbers.

## Unreleased — All number types

- Tensors can be `uint8`, `int8`, `int16`, `int32`, `uint16`, `uint32`, `uint64`, `float16` and `bfloat16`, with PyTorch's rules for mixed types, overflow and rounding. They need as little memory as in PyTorch. As there, `uint16`, `uint32` and `uint64` have only the basic operations.
- **Changed:** `x.int()` and `IntTensor` give `int32`, as in PyTorch. Before, they gave `int64`.
- `set_default_dtype` and `get_default_dtype`, `finfo` and `iinfo` for all types, the types of tensors such as `HalfTensor`, `model.half()` and `model.bfloat16()`. Layers, losses and optimizers work in half precision, with the same random numbers as PyTorch for the same seed.
- NumPy arrays, `.pt` files and safetensors files of all these types can be read and written.
- `interpolate` resizes `uint8` images, with the same rounding as PyTorch.
- `int32` positions work wherever PyTorch takes them, and `uint8` tensors work as masks.
- Fixed: the gradient of `grid_sample` for places exactly on the border of the image, `addcmul` and `addcdiv` with several types, and windows and `normal_` with fewer than 16 numbers in another type than `float32`. `index_select`, `take`, `take_along_dim`, `repeat_interleave` and `nll_loss` refuse positions of the wrong type.

## Unreleased — Many more functions, layers and optimizers

- About 300 more functions of tensors, such as `scatter_reduce`, `cummax`, `searchsorted`, `histogram`, `tensordot`, `as_strided`, `lgamma`, `igamma` and `poisson`, most of them also as methods and in place, and `out=`.
- All layers and losses of PyTorch: `Conv3d`, `ConvTranspose3d`, pooling and padding in 1 to 3 dimensions with all options, `LazyLinear` and the other lazy layers, `Bilinear`, `EmbeddingBag`, `RMSNorm`, `AdaptiveLogSoftmaxWithLoss`, `CTCLoss` and many others, and functions such as `grid_sample`, `fold` and `interpolate` with `bicubic` and `antialias`.
- `LSTM`, `GRU` and `RNN` take packed sequences, and `LSTM` has `proj_size`. `MultiheadAttention` has `kdim`, `vdim`, `add_bias_kv` and `add_zero_attn`.
- `nn.utils` has `weight_norm`, `spectral_norm`, `parametrize`, `prune`, `rnn` and the functions that join a layer with its `BatchNorm`. `func.functional_call` calls a module with other parameters.
- Modules have hooks for saving and loading, `get_extra_state`, `load_state_dict(assign=True)`, `state_dict(keep_vars=True)`, and the options `prepend`, `with_kwargs` and `always_call` for hooks.
- The optimizers `ASGD`, `Rprop`, `Adafactor`, `Muon` and `LBFGS`, the schedules `CyclicLR` and `ChainedScheduler`, `optim.swa_utils`, hooks of optimizers, and parameters with names. The options in `param_groups` and the order in `state_dict` are those of PyTorch. The learning rate can be a tensor with one number.
- Tensors can have attributes and weak references, and `nn.Parameter` can have subclasses.
- Fixed: the sign of infinity, `diagonal`, which was a copy and not a view, `remainder` and `fmod` of large numbers with gradients, `logsigmoid` of infinity, small values of `sinh`, `BatchNorm.reset_running_stats`, which also reset the weights, and functions such as `F.relu` can be pickled.
- Different from PyTorch: with `scale_grad_by_freq=True`, `embedding_bag` divides the gradient of each row by how often this row appears, as PyTorch describes it; PyTorch 2.9.1 uses the count of another row. With `include_last_offset=True` and a table of rows, it returns all bags, and PyTorch leaves out the last one. An `LBFGS` that loads the state of another one does not change that one.
- Different from PyTorch: `Muon` computes its directions with 32 or 64 bits, PyTorch with 16, so the results only agree to about two digits. A copy of a layer with parametrizations keeps them when they are removed from the first one.

## Unreleased — Safer files

- `rustorch.load` refuses harmful files that it read before. Small files could crash Python with very many tuples inside of each other, hang it with tuples that share others, with huge keys or with many keys of the same hash, or need very much memory: with compressed parts, parts that share the same bytes, a false size, or many copies of a long shape, a dict or a set. Instructions that change lists, dicts and sets no longer work on tensors. A `Size` in a file can only have whole numbers.
- `SECURITY.md` explains how to report a security problem privately, and what counts as one.
- Packages with the folder of a person in them are refused before publishing, and every `unsafe` block in the Rust code has to explain why it is safe.

## Unreleased — Many faster operations

- `topk`, `sort`, `argsort`, `gather`, `cumsum`, selecting with a mask, `sin`, `cos`, `gelu`, `x ** 3`, `leaky_relu`, `hardswish`, `cat` and `stack` of whole tensors, global average pooling, sums over the image dimensions, and convolutions with `groups` and few channels in each are several times faster. `topk` of 1024 rows of 1024 numbers was 49 times slower than PyTorch on a Mac with 4 threads and is now faster than PyTorch.
- On Linux and Windows, convolutions and small matrix products are faster, and the product of a matrix and a vector is up to 4 times faster. On a Mac, the product of two vectors is about 40 times faster.
- `LayerNorm` and `GroupNorm` are faster without gradients, and large tensors are copied with several threads.
- Threads no longer go to sleep between two operations that follow each other closely.
- The last digits of these results can differ from before. They still do not depend on the number of threads. `gelu` is more accurate than before.
- `leaky_relu` and `hardswish` of integers are an error now, as in PyTorch.

## Unreleased — Packages for `pip install rustorch`

- One package for each system works with Python 3.9 and all later versions: macOS (Apple and Intel), Linux (Intel/AMD and ARM, glibc 2.17 or later) and Windows (Intel/AMD). A workflow builds them, installs them on systems without using Rust, and runs the examples. It does not publish them.
- The source package contains only the code, the README and the licenses.

## Unreleased — Faster convolutions without gradients on Linux and Windows

- `conv2d` without gradients and `groups` no longer writes all patches of the images to memory first, on the CPUs that use the new matrix products. The results are the same bit for bit. A small ResNet runs in about 26 instead of 35 ms on Linux with 4 threads of an M4 chip.

## Unreleased — Faster matrix products on Linux and Windows

- Matrix products of floats have a new implementation in Rust for CPUs that multiply and add in one step: 64-bit ARM chips, and x86 chips with AVX2, which is checked when the program runs. Other CPUs use the old one, and macOS still uses Accelerate. The threads share the work more evenly, and the gradient of the filters of a convolution no longer needs memory for each image.
- One training step on Linux with 4 threads of an M4 chip, before and after: a small ResNet 155 and 100 ms, a word model with `LSTM` 49 and 27 ms, a Transformer for translation 279 and 177 ms. The speed on x86 chips is not measured yet.
- On these CPUs, the last digits of matrix products can differ from before, because each step is rounded once instead of twice. They still do not depend on the number of threads.

## Unreleased — Transformer

- Add `nn.Transformer`, `nn.TransformerDecoder` and `nn.TransformerDecoderLayer`, with the parameters, starting weights, masks and results of PyTorch.
- `MultiheadAttention` checks the shapes of its inputs and masks. Some wrong shapes, such as a `key_padding_mask` with its axes swapped, gave a result before.
- `TransformerEncoderLayer` called with `is_causal=True` but without a mask is an error now, as in PyTorch.
- Different from PyTorch: an activation that is a module, such as `nn.GELU()`, is kept in the decoder. PyTorch 2.9.1 changes it to ReLU without a message when the layer is copied, also in `nn.Transformer`. For the results of PyTorch, use `activation="relu"` in a `custom_decoder`.
- Different from PyTorch: in evaluation, without gradients and with `batch_first=True`, PyTorch's encoder can write zeros where `src_key_padding_mask` leaves positions out. Rustorch computes them as in training.

## Unreleased — Faster attention, GELU, convolution gradients and LSTM

- `scaled_dot_product_attention` without a mask or dropout is computed by one Rust function with its own gradient, if there are at least 4 matrices. New in Rust: `scaled_dot_product_attention`.
- The gradient of the filters of a convolution no longer needs memory for each image (macOS). `RNN`, `LSTM` and `GRU` multiply the input of all steps at once. Gradients of `split`, `chunk`, `unbind` and slices no longer write zeros for the whole tensor each time. Large matrix products on macOS no longer fill their result with zeros first.
- `gelu` is computed in one pass that also saves its slope for the gradient.
- The Python module keeps blocks of 1 to 256 MB that were freed, at most 1 GB in total, and uses them again. Rust programs are not affected.
- One training step on a Mac with an M4 chip and 4 threads, before and after: VGG-16 278 and 143 ms, ResNet-18 299 and 193 ms, U-Net 179 and 133 ms, a nanoGPT with 10.6 million parameters 184 and 137 ms, a word model with `LSTM` 29 and 23 ms.
- Different from PyTorch: NaN in a key that `is_causal` hides from a query does not reach that query.

## Unreleased — Exact updates after an edit

- `examples/edits.rs`: a small GPT in Rust whose letters look back only 16 letters. After an edit it computes only the new letters and at most 45 after them, and the result is bit for bit what the same code gives for the whole text.

## Unreleased — Faster ConvTranspose and Upsample

- `ConvTranspose1d`, `ConvTranspose2d` and `Upsample` are computed in Rust now. A training step of the layer is 1.6 to 17 times as fast as before on a Mac with 4 threads. New in Rust: `conv_transpose2d` with `ConvTransposeOptions`, and `interpolate2d`.
- `interpolate` now ignores a scale factor in the cases in which PyTorch does: linear modes for an axis that keeps its size, and `nearest` for small images of the same or twice the size.
- Different from PyTorch: the gradient of `nearest` always belongs to the pixels that were chosen. PyTorch's does not for some factors such as 1.16. `nearest-exact` may choose the other pixel when two are equally close.

## Unreleased — The everyday names of PyTorch

- Many programs written for PyTorch now run after changing only the imports. The [README](README.md#what-works-and-what-is-missing) lists what works and what is missing.
- Tensors: about 200 more functions and methods, among them `tensor`, `size`, `max`, `min`, `sort`, `topk`, `gather`, `scatter`, `einsum`, `cumsum`, `std`, `//`, `%`, `**`, and `shape`, `dtype` and `device` objects.
- `x += y`, `x[index] = y` and methods such as `relu_` keep gradients. If another tensor shares the memory, they are an error.
- Layers: `Conv1d`, `ConvTranspose1d`, `ConvTranspose2d`, `GroupNorm`, `InstanceNorm2d`, `Upsample`, `LSTM`, `GRU`, `RNN`, `MultiheadAttention`, `TransformerEncoder`, layers for losses, and `groups`, `dilation`, `padding_mode`, `"same"` and `"valid"` of `Conv2d`, `ceil_mode` of pooling.
- Training: six more optimizers, parameter groups, `state_dict` of optimizers, learning rate schedules, `nn.init`, gradient clipping, `autograd.grad`, `Dataset` and `DataLoader`.
- `rustorch.save` and `rustorch.load` use PyTorch's file format. Loading never runs code from the file.
- Models can be copied with `copy.deepcopy`, and layers can be subclassed with other arguments.
- Changed: `x.data` is a tensor, as in PyTorch, and no longer a list; use `x.flatten().tolist()`. `x.ndim` is a number and no longer a method.
- In Rust: `Tensor::gradients`, `pow`, `expand`, `repeat`, `gather`, `sort`, `max_dim`, `var_dims`, `floor_divide`, `remainder`, `fmod`, `floor`, `sin`, `log1p` and others, and `conv2d_with` with `ConvOptions`.
- Random numbers that differ from PyTorch's: `bernoulli`, `nn.init.trunc_normal_` and `WeightedRandomSampler`.

## Unreleased — BatchNorm and average pooling

- Add `rustorch.nn.BatchNorm1d`, `BatchNorm2d`, `AvgPool2d` and `AdaptiveAvgPool2d`, and `avg_pool2d` and `adaptive_avg_pool2d` in `rustorch.nn.functional`, with gradients. ResNets train like in PyTorch.
- Add `Module.register_buffer`, `buffers` and `named_buffers`: tensors that belong to `state_dict` but are not trained.
- Not supported yet: integer images, and `BatchNorm` of a batch without elements.

## Unreleased — MNIST example

- `examples/cnn.py` trains a small CNN on pictures of handwritten digits.

## Unreleased — Threads

- Large operations now share their work between several threads. `rustorch.set_num_threads(n)` and `rustorch.get_num_threads()` work as in PyTorch. The default is the number of cores; on Apple's chips, only the fast ones count. The environment variable `OMP_NUM_THREADS` changes the default, as in PyTorch.
- Results are the same, bit for bit, for any number of threads. A process made by `fork` uses one thread.
- On a Mac with an M4 chip, a training step of a small CNN takes 2.3 ms with 4 threads instead of 3.6 ms with one, and a step of a small GPT 3.5 ms instead of 4.7 ms.
- `Adam` and `AdamW` change their numbers in place: a step for a million numbers is 3 times faster with one thread and 7 times with four. `amax`, `amin` and `prod` over the first dimensions are 2 to 17 times faster with one thread if the other dimensions have many elements.
- `clamp`, `prod`, `amax`, `amin`, `tril`, `triu`, `sum` over many short rows, float32 `log`, `SGD`, copies of transposed matrices, and `softmax` over other dimensions than the last are several times faster with one thread too. Their results can differ from earlier versions in the last digits.
- An operation never uses more than 256 threads. Random numbers and the gradient of `embedding` use one. On macOS, Accelerate decides itself how to calculate float matrix products.

## Unreleased — Pooling

- Add `rustorch.nn.MaxPool2d(kernel_size, stride=None, padding=0)`, `rustorch.nn.functional.max_pool2d` and `rustorch.nn.Flatten(start_dim=1, end_dim=-1)`, with gradients. Equal numbers, NaN and infinities behave as in PyTorch.
- Not supported yet: `dilation`, `ceil_mode` and `return_indices`.

## Unreleased — Faster basic operations

- `relu`, `sum`, `mean`, `amax`, `amin`, `where`, `masked_fill`, comparisons, slices, `cat` and copies of transposed tensors are several times faster, most of them now about as fast as PyTorch on one CPU thread of a Mac. The last digit of a long sum can change.
- `exp`, `tanh`, `sigmoid`, `gelu`, `softmax`, `log_softmax`, `cross_entropy`, `layer_norm` and `embedding` are up to 11 times faster. Their results can differ from earlier versions in the last digits.
- `conv2d`, `linear`, products with transposed matrices on macOS and their gradients are 1.5 to 3.5 times faster; `dropout` is about 4 times faster, and selecting rows with an index tensor about 6 times. Gradients are added up in place.
- Rustorch uses the 2024 edition of Rust. Building it needs Rust 1.88 or newer.

## Unreleased — Accelerate on macOS

- On a Mac, `matmul`, `@`, `nn.Linear` and `nn.Conv2d` use Accelerate, the math library that is part of macOS and that PyTorch uses too. A product of two 512×512 float32 matrices is about 27 times faster. The last digits of float results can change. Other systems and int64 products are not affected.

## Unreleased — Convolution

- Add `rustorch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)` and `rustorch.nn.functional.conv2d`, with gradients. `kernel_size`, `stride` and `padding` are an int or a pair for the height and the width. The starting weights are PyTorch's for the same `manual_seed`. In Rust, use `conv2d` and `Conv2d`.
- Not supported yet: `dilation`, `groups`, `padding_mode`, and the paddings `"same"` and `"valid"`. `bias` must be given by name.
- Known differences: a negative `stride` or `padding` is already an error when the layer is created. For images with 0 channels the result has all output channels, filled with the bias, where PyTorch gives it 0 channels.

## Unreleased — Faster matrix products

- `matmul`, `@` and `nn.Linear` are about twice as fast on a Mac when the left matrix has 12 or more rows. The results are the same, bit for bit.

## Unreleased — Faster broadcasting

- Operations between tensors of different shapes, or with a number, are much faster, and so are `where`, `masked_fill`, and sums and means over the last dimensions. On a Mac, `LayerNorm` is about 8 times faster, `GELU` about 4 times, and training the small GPT twice as fast. The results are the same, bit for bit.

## Unreleased — A small GPT

- Add `examples/gpt.py`, which trains a small GPT on Shakespeare in a few minutes, saves it, and writes new text. The first run downloads the text, about 1 MB. With `--text` it learns from another file.

## Unreleased — Sampling

- Add `rustorch.randint`, `multinomial`, `argmax` and `argmin`, the last three also as tensor methods. In Rust, use the methods of `Tensor` with these names.
- `randint`, and `multinomial(..., replacement=True)` with several samples, give the same numbers as PyTorch for the same `manual_seed`. Other calls of `multinomial` do so on macOS. Where PyTorch uses Intel's MKL, as on most Linux and Windows computers, it draws other numbers for them.
- Known differences: `randint` only makes int64 tensors; use `.to("float32")` on the result. When `multinomial` without replacement has to choose positions of weight 0, their order can differ from PyTorch's.

## Unreleased — ModuleList and Dropout

- Add `rustorch.nn.ModuleList`, with `append`, `extend`, `len`, iteration, indexing, slicing and replacing, and `nn.Dropout` with `nn.functional.dropout`. In Rust, use `Tensor::dropout`.
- On macOS, `Dropout` drops the same elements as PyTorch for the same `manual_seed`. Where PyTorch uses Intel's MKL, as on most Linux and Windows computers, it has another random generator for this, so it drops other elements there, and the random numbers after it differ too. It also drops other elements of transposed tensors, because it follows the order in memory.
- Known differences: `inplace=True` raises `NotImplementedError`, and `Dropout` with a probability of NaN raises an error when it is created, not when it is called. Not supported yet: `insert`, `pop`, `del` and `+` on `ModuleList`.

## Unreleased — LayerNorm and GELU

- Add `rustorch.nn.LayerNorm` and `GELU`, and `layer_norm` and `gelu` in `nn.functional`. `GELU(approximate="tanh")` uses the faster formula of GPT-2. Add the tensor method `erf`. In Rust, use `LayerNorm`, `layer_norm`, `Tensor::gelu` and `Tensor::erf`.
- Known differences: `GELU` with an unknown `approximate` raises an error when it is created, where PyTorch waits until it is called. In float32, `erf` and `GELU` can differ from PyTorch by about 1e-6, because PyTorch uses a faster and less exact `erf` on some computers. `LayerNorm` rounds differently, which shows when the numbers are large but close together, and it gives 0 where PyTorch gives NaN for numbers so large that their variance overflows.

## Unreleased — Embedding

- Add `rustorch.nn.Embedding` and `nn.functional.embedding`, which look up a learned vector for each int64 position. The starting weights equal PyTorch's for the same `manual_seed`. In Rust, use `Embedding` and `embedding`.
- Known differences: a position out of range raises a ValueError, where PyTorch raises an IndexError. Not supported yet: `padding_idx`, `max_norm`, `scale_grad_by_freq`, `norm_type`, `sparse` and `from_pretrained`.

## Unreleased — Positions and masks

- Add `rustorch.arange`, `tril`, `triu`, `zeros` and `ones`, and the methods `tril`, `triu` and `masked_fill`, for example `scores.masked_fill(rustorch.tril(rustorch.ones(n, n)) == 0, float("-inf"))`. Gradients flow through `tril`, `triu` and `masked_fill`. In Rust, use `Tensor::arange`, `tril`, `triu`, `masked_fill` and `masked_fill_tensor`.
- Known differences: `arange` rounds each value on its own, so with uneven steps the last digit can differ from PyTorch's, which depends on the CPU. `arange(start=3)` counts to 3, where PyTorch raises an error, and it does not accept tensors or NumPy integers. Numbers near 2^63 give the right result in `arange`, `tril` and `triu`, where PyTorch overflows. An int64 `arange` with a step such as 0.5, which becomes 0, raises an error, where PyTorch returns nothing.

## Unreleased — Batched matrix products

- `matmul` and `@` accept tensors of 3 or more dimensions: the last two are matrices and the ones before them broadcast, as in PyTorch, also for gradients. `nn.Linear` accepts inputs of shape `(..., in_features)`.

## Unreleased — Python 3.14

- Rustorch now installs on Python 3.14 and 3.15, with PyO3 0.30 instead of 0.22. Building the Python package needs Rust 1.85 or newer.
- When an argument has the wrong type, most errors now name it in a note below the message ("while processing 'lr'") instead of in the message. Python 3.9 and 3.10 do not show the name.
- Free-threaded Python keeps the GIL enabled while Rustorch is loaded.

## Unreleased — Example

- Add `examples/classifier.py`, which trains a small classifier, saves it and loads it again, and a "Getting started" section in the README.

## Unreleased — Saving and loading weights

- Add `save_file(tensors, filename)` and `load_file(filename)` in `rustorch.safetensors`, for example `save_file(model.state_dict(), "model.safetensors")`. The files are identical to those of the official `safetensors` package. In Rust, use `save_safetensors` and `load_safetensors`. There is still no runtime dependency.
- Saving writes a temporary file next to the target and then replaces the target, so a failure keeps the earlier version. The new file has the permissions of the one it replaces, and read-only files are not replaced.
- Differences from the official package: tensors that share memory, such as tied weights, are saved separately, and noncontiguous tensors are saved too, where it raises an error. A wrong file raises a ValueError, not a `SafetensorError`. The argument `metadata`, and the metadata in a file, are not supported; loading ignores it.
- Files with other dtypes, such as F16, BF16 and I32, cannot be loaded yet.

## Unreleased — Copying model weights

- Add `Module.state_dict()` and `load_state_dict(state_dict, strict=True)`, with the same names as in PyTorch. As there, `state_dict()` shares its memory with the model; `copy.deepcopy(model.state_dict())` keeps the current weights.
- Known differences: when loading fails, no weight is changed, where PyTorch 2.9.1 still loads those that fit. A layer that overrides `state_dict` is only asked when it is the outermost one. Loading a weight from a tensor that overlaps it works, where PyTorch raises an error. Loading a tensor of shape `(1)` into a 0-dimensional weight is an error, where PyTorch allows it. After `copy.deepcopy`, tensors that shared memory, such as tied weights, are separate.
- Not supported yet: the arguments `prefix`, `keep_vars`, `destination` and `assign`, the `state_dict` of optimizers, and `copy.deepcopy` of models, parameters and tensors that require gradients.

## Unreleased — Reading values

- Add `item()`, `tolist()`, `float(tensor)`, `int(tensor)` and formatting such as `f"{loss:.3f}"`. In Rust, `Tensor::item` returns a `Scalar`.
- Known differences: `item()` on several elements raises a ValueError, where PyTorch raises a RuntimeError, and `float()` does not warn when the tensor requires gradients.
- NumPy can convert tensors, for example with `np.array(tensor)`; the array is always a copy.
- Not supported yet: `complex(tensor)`, `tensor.numpy()`, and a tensor in place of a Python int, as in `range(tensor)`.

## Unreleased — Sequential and activation layers

- Add `rustorch.nn.Sequential`, created from layers or from an `OrderedDict` with their names. It supports `len`, iteration, indexing, slicing, replacing a layer (`model[0] = layer`), `append()` and subclassing.
- Add the layers `ReLU`, `Sigmoid`, `Tanh`, `Softmax(dim)` and `LogSoftmax(dim)`.
- Known differences: `ReLU(inplace=True)` raises `NotImplementedError`, `Softmax` and `LogSoftmax` need a `dim`, where PyTorch guesses one with a warning. Changing a `Sequential` while it runs takes effect in the next call, and calling its `__init__` again keeps the old layers.
- Not supported yet: `insert`, `extend`, `pop`, `del model[0]`, and `+` and `*` on `Sequential`; subclassing the activation layers.

## Unreleased — Modules and linear layers

- Add `rustorch.nn.Module`, `Parameter` and `Linear`, and `nn.functional.linear`. Subclass `Module`, call `super().__init__()` and define `forward`, as in PyTorch. Models support `parameters()`, `named_parameters()`, `zero_grad()`, `train()`, `eval()`, and assigning, replacing and deleting layers.
- Module calls, `train()`, `eval()` and `repr` may be at most 200 levels deep inside each
  other, also when one module calls itself; more raise `RecursionError`. PyTorch's limit
  comes from Python's recursion limit.
- Known differences: layers may be assigned before `super().__init__()`, and a parameter may be replaced with a layer; PyTorch raises an error for both.
- `Linear` starts with the same weights as PyTorch for the same `manual_seed`. In Rust, `Linear` has `forward` and `parameters`.
- Not supported yet: buffers, hooks, `modules()`, `children()`, `apply()`, `to()`, `copy.deepcopy` and pickling, subclassing `Linear` or `Parameter`, and inputs of 3 or more dimensions.

## Unreleased — Adam and AdamW optimizers

- Add `rustorch.optim.Adam` and `AdamW` with `lr`, `betas`, `eps`, `weight_decay`, `amsgrad` and `maximize`, and their base class `Optimizer`. In Rust, `Adam` covers both (`AdamOptions::adamw()`), and `step` is in the `Optimizer` trait.
- The known differences of `SGD` apply here too. The arguments `capturable` and `decoupled_weight_decay` are not supported, and int `betas` such as `(0, 0)` are accepted, where PyTorch 2.9.1 raises an error.

## Unreleased — SGD optimizer

- Add `rustorch.optim.SGD` with `lr`, `momentum`, `dampening`, `weight_decay`, `nesterov` and `maximize`, `step()` and `zero_grad()`. In Rust, `Sgd::step` takes the parameters. A test trains a classifier from the same seed in both libraries and compares every weight.
- Known differences: passing the same parameter twice is an error, where PyTorch 2.9.1 warns. Parameter groups, closures, `state_dict`, subclassing, a tensor as `lr`, and the arguments `foreach`, `fused`, `differentiable` and `set_to_none` are not supported; `zero_grad()` always sets the gradients to None. Change the learning rate with `optimizer.lr`, not `optimizer.param_groups`.

## Unreleased — Random numbers

- Add `manual_seed`, `rand` and `randn` for float32 and float64. The same seed gives the same numbers as PyTorch on the CPU: exactly for `rand`, and within rounding for `randn`. Without a seed, the numbers differ on every run.
- Not supported yet: separate `Generator` objects (so `manual_seed` returns None), `randint`, `randperm`, passing the size by name, and the arguments `requires_grad` (use `requires_grad_()`), `device` and `generator`. The seed must be an int; PyTorch also converts floats and strings.

## Unreleased — Loss functions

- Add `cross_entropy` and `mse_loss` in `rustorch.nn.functional`, with gradients and the `none`, `mean` and `sum` reductions. In Rust they are `Tensor` methods that take a `Reduction`.
- `cross_entropy` takes int64 class indices and supports `ignore_index`, inputs without a batch, and extra dimensions. Class probabilities, `weight` and `label_smoothing` are not supported yet.
- `mse_loss` broadcasts, with PyTorch's warning when the shapes differ.
- Known differences: `reduction` and `ignore_index` must be passed by name. For an input without a batch and a target of shape `(1)`, `backward` works, where PyTorch 2.9.1 raises a size mismatch.

## Unreleased — Activation functions

- Add the tensor methods `relu`, `sigmoid`, `tanh`, `softmax(dim)` and `log_softmax(dim)`, with gradients. `sigmoid` and `tanh` convert integer and bool input to float32; `relu` rejects bool; `softmax` and `log_softmax` need a float dtype. PyTorch's optional `dtype` argument is not supported, and a `dim` of None raises a TypeError, not PyTorch's RuntimeError.
- Known difference: `relu` always keeps `-0.0`. For float32, PyTorch 2.9.1 returns `-0.0` or `0.0` depending on the tensor's length and the element's position.
- Like `exp`, results can differ from PyTorch in the last digits, because the two use different math libraries. For example, on macOS PyTorch rounds the float32 `tanh(8.7)` to 1, with gradient 0, while Rustorch returns the closer 0.99999994, with gradient 1.2e-7.

## Unreleased — Autograd for prod, amax and amin

- Add gradients for `prod`, `amax` and `amin` over all or selected dimensions, with PyTorch's rules: equal extremes share the gradient, and `prod` never divides by zero when some elements are 0.
- Every operation on float tensors now supports gradients, except assignment and in-place operators, which still raise an error on tensors that require them.

## Unreleased — Autograd for where, clamp, maximum, minimum, cat and stack

- Add gradients for `where`, `clamp` with number or tensor bounds, `maximum`, `minimum`, `cat` and `stack`, with PyTorch's rules for ties, NaN and crossed bounds. `t.clamp(min=0)` can be used as ReLU (its gradient at exactly 0 is 1, unlike `torch.relu`, which gives 0), so small neural networks can be trained; a test trains one for 100 steps and compares every weight with PyTorch.
- Known difference: `backward` through `clamp` works for tensor bounds of different shapes, where PyTorch 2.9.1 can raise a shape error.
- Assignment, in-place operators, `prod`, `amax` and `amin` still raise an error on tensors that require gradients.

## Unreleased — Autograd for views and indexing

- Add gradients for `reshape`, `view`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`, `t()`, `.T`, `contiguous` and every kind of indexing, including lists, index tensors and masks. An element that is selected several times gets the sum of its gradients. Looping over a tensor that requires gradients works.
- Fix looping over a zero-dimensional tensor: it silently did nothing and now raises `TypeError`, as in PyTorch.
- Assignment and in-place operators, `cat`, `stack`, `where`, `clamp`, `maximum`, `minimum`, `prod`, `amax` and `amin` still raise an error on tensors that require gradients.
- Known difference: `grad` is always contiguous. PyTorch keeps the memory order of a noncontiguous leaf. Values are the same.

## Unreleased — Autograd for division, mean and math functions

- Add gradients for `/` (including `2 / t`), negation, `abs`, `square`, `exp`, `log`, `sqrt` and `mean` over all or selected dimensions, with PyTorch's formulas and its results for 0, infinity and NaN. Together with the first part, this covers mean squared error.
- Views, indexing, assignment, `cat`, `stack`, `where`, `clamp`, `maximum`, `minimum`, `prod`, `amax` and `amin` still raise an error on tensors that require gradients.

## Unreleased — Autograd, first part

- Add reverse-mode differentiation: `requires_grad`, `requires_grad_()`, `backward(gradient=None, retain_graph=False)`, `grad`, `is_leaf`, `detach()` and `with rustorch.no_grad():`. In Rust: `set_requires_grad`, `backward`, `backward_with`, `grad`, `clear_grad`, `detach` and `no_grad(|| ...)`.
- Gradients work through `+`, `-`, `*` (with broadcasting, dtype promotion and Python numbers), `matmul`, `sum`, `clone` and conversion between float dtypes. They accumulate in `grad`, as in PyTorch, until `t.grad = None`.
- **Every other operation raises an error on a tensor that requires gradients**, instead of silently losing them. This includes division, `neg`, `mean`, views, indexing and assignment. Use `detach()` or `no_grad` where gradients are not needed.
- Known differences:
  - Changing a tensor in place after it was used does not make `backward` fail: it uses the values from the time of the operation. PyTorch raises.
  - If `backward` fails, no `grad` has changed. PyTorch can leave some updated.
  - `grad` returns a new Python object each time, so `t.grad is t.grad` is false; the objects share their data. `repr` does not show `requires_grad`.
  - `grad` can only be set to `None`, and is `None` without a warning for results.
- Not supported yet: `create_graph` (higher-order derivatives), hooks, `retain_grad`, `torch.autograd.grad`, `no_grad` as a decorator, and `requires_grad=` when creating a tensor.

## Unreleased — Overlap checks with size-1 dimensions

- Fix `a[...] = b` when both share memory and `b` has reordered size-1 dimensions: a few such writes raised the overlap error where PyTorch allows them, or the reverse.

## Unreleased — Views

- **Behavior change: indexing with integers, slices, `None` and `...`, and `transpose`, `permute`, `t()`, `.T`, `view`, `flatten`, `squeeze` and `unsqueeze`, now return views that share memory with the source, as in PyTorch.** Writing to one changes the other, so `t[0][1] = 5` now changes `t`. `reshape`, `flatten` and `contiguous` copy only when the strides require it, and `to` with the same dtype shares the data. Use `clone()` for an independent copy. Lists, index tensors and masks still return copies.
- In-place operators write through views: `row = t[0]; row += 1` changes `t`.
- `view` raises when the data cannot be shared, and writing to a slice or in place while reading an overlapping view (`t[1:] = t[:-1]`) raises, both as in PyTorch.
- Add `clone`, `contiguous` and `is_contiguous` in Python, and `contiguous` and `is_contiguous` in Rust.
- Known difference: results of math, `clone()` and dtype conversion are always contiguous; PyTorch often keeps the memory order of a noncontiguous input. Values are the same.
- Known difference: PyTorch detects overlaps only between tensors without gaps. For others, such as `x -= x[:, :1]`, it can read values it has already overwritten; Rustorch reads all values before writing, so results can differ.
- Known difference: PyTorch also refuses writes through lists, index tensors and masks when the value shares the tensor's memory (`t[[0]] = t[1]`). Rustorch reads the value first, so these work.
- Known difference: an empty view can report stride 1 where PyTorch reports 0.
- Math on a noncontiguous view copies it first.
- Tests that expected contiguous copies now expect PyTorch's view strides.

## Unreleased — Shared storage

- Tensor storage can now be shared between tensors, in preparation for views. Results do not change: every tensor still has its own storage, and the existing tests pass. Three Rust tests that compared data addresses now use `shares_storage`, and one needed a type adjustment.
- Rust API change: `cpu_data` and `cpu_values` return an owned `Vec` instead of a borrowed slice, because shared data could change while borrowed. `Tensor::clone` still copies the data. The new `Tensor::shares_storage` tells whether two tensors use the same memory.
- Uses only safe Rust. Operations read from snapshots and never hold two locks, so they cannot deadlock.

## Unreleased — Indexed assignment, list and tensor indexing

- Add `t[...] = value` for a tensor or a Python bool, int or float, with every kind of index that reading supports. Values broadcast, and a failed assignment changes nothing. In Rust: `Tensor::set_index` and `set_index_scalar`.
- Add indexing with integer lists, bool lists, int64 tensors, and bool masks combined with other items: `t[[0, 2]]`, `t[:, [2, 0]]`, `t[rows, columns]`, `t[:, mask]`. In Rust: `TensorIndex::Tensor`, which gives `TensorIndex` a lifetime parameter; it no longer implements `PartialEq` and `Eq`.
- Add the in-place operators `+=`, `-=`, `*=`, `/=`, `&=`, `|=` and `^=`, which change the tensor itself (every name for it sees the change) and also work on `t[1:] += 10`. As in PyTorch, a result that does not fit the shape or dtype kind raises: `int_tensor += 0.5` is an error.
- Dtypes follow PyTorch: basic indexing converts the assigned tensor, while index tensors require the same dtype, except for a one-element value assigned through a single mask. Numbers outside the dtype's range are rejected.
- Fix several bools in one index: `t[True, True]` adds one dimension, as in PyTorch, not two.
- Known differences:
  - **Chained assignment does not change the tensor.** Indexing returns copies, so `t[0][1] = 5` changes a temporary copy; write `t[0, 1] = 5`.
  - For the same reason, `t[1:] = t[:-1]` works, where PyTorch asks for `clone()`.
  - `reshape`, `transpose`, `to` with the same dtype and similar functions also return copies, so changing their result never changes the original tensor.
  - A list as the whole index is rejected if it contains lists, slices, `None` or `...` (`t[[[0, 1], [1, 0]]]`). PyTorch 2.9.1 reads it as a tuple, with a warning that this will change.
  - Floats inside index lists are rejected; PyTorch truncates them.
  - Assigning a value that is invalid in two ways can raise the other error first.
  - Shape errors for assigned values use one message for every kind of index.
- An indexing result too large to allocate raises an error instead of aborting the process.
- Not supported yet: NumPy arrays and ranges as indices, tensors inside index lists, uint8 masks, and NumPy float32 values.
- Add native integration tests and 700 exact official PyTorch 2.9.1 checks.
- Reviewed with the ECC `rust-reviewer` and `python-reviewer` agents before submission. Their findings led to the in-place operators (`t[1:] += 0.5` silently truncated on an int64 tensor), NumPy bools in index lists read as bools, NumPy integers as values, and the allocation error.

## Unreleased — Reliable process-group cleanup on macOS

- Fix a race when a timed-out or cancelled command is killed on macOS. If its last process had exited but was not yet reaped, `killpg` returned "Operation not permitted" and the command was recorded as `SPAWN_ERROR` instead of `TIMEOUT` or `CANCELLED`. The scheduler now waits up to one second for the group to disappear. A permission error that lasts longer is still reported.

## Unreleased — cat and stack

- Add `rustorch.cat(tensors, dim=0)` and `rustorch.stack(tensors, dim=0)` for a list or tuple of tensors of any dtype. In Rust: `Tensor::cat` and `Tensor::stack`.
  - Tensors of different dtypes promote together.
  - As in PyTorch, `cat` skips tensors of shape `(0,)`, though they still count for the result dtype.
- Error messages match PyTorch's, except for arguments of the wrong Python type and dims outside int64, which raise `OverflowError`. Errors PyTorch raises as `RuntimeError` or `IndexError` are `ValueError`, as in Rustorch's other functions.
- Not supported yet: `out=`, `axis=`, the `concat`/`concatenate` aliases, `hstack`/`vstack`, and NumPy integers as `dim`.
- Add native integration tests and 184 exact official PyTorch 2.9.1 checks, plus 30 error cases.
- Reviewed with the ECC `rust-reviewer` and `python-reviewer` agents before submission. Following their findings, `dim=None` is rejected instead of meaning 0, and a wrong `dim` type gets a clearer error.

## Unreleased — where, clamp, exp, log and sqrt

- Add `rustorch.where(condition, input, other)` and `t.where(condition, other)`. The condition must be bool, all three broadcast, and `input` and `other` can be tensors or Python numbers. In Rust: `Tensor::where_cond`.
- Add `t.clamp(min, max)` with both bounds as tensors or both as numbers, either one optional. In Rust: `clamp` and `clamp_scalar`.
- Add `t.exp()`, `t.log()` and `t.sqrt()`. Integer and bool input gives float32.
- `where` and `clamp` reject numbers beyond float32's range for float32 results, as PyTorch does.
- Known differences:
  - In float32 tensors of 8 or more elements on ARM, PyTorch 2.9.1's vector loop propagates a single NaN number bound in `clamp` and picks between -0.0 and +0.0 by sign. Its scalar loop does neither, so its results depend on length and position. Rustorch follows the scalar loop everywhere: the NaN bound is ignored and ties keep the input.
  - With tensor bounds, PyTorch also resolves -0.0/+0.0 ties by length and position. Rustorch keeps the input.
  - `exp` and `log` use the platform math library and are compared within 4 ULP. `sqrt` is correctly rounded, while PyTorch's x86 builds can be 1 ULP off. `where` and `clamp` are compared exactly.
- Not supported yet: one-argument `where(condition)`, `clamp_min`/`clamp_max`/`clip`, module-level `clamp`/`exp`/`log`/`sqrt`, and NumPy integer or float32 scalars as operands.
- Add native integration tests and 318 official PyTorch 2.9.1 checks.
- Reviewed with the ECC `rust-reviewer` and `python-reviewer` agents before submission. Their findings led to these fixes:
  - `where` returned infinity for numbers PyTorch rejects.
  - The float32 range check let through values just above the maximum.
  - `where` no longer builds offset tables (24 bytes per element), so it allocates only its output and any dtype-converted inputs.
  - Tests for longer, empty and zero-dimensional tensors.

## Unreleased — Indexing and boolean masks

- Add Python `t[...]` basic indexing and `len(t)`, so `for row in t` works, for every dtype. In Rust: `TensorIndex`, `Tensor::index` and `Tensor::index_mask`.
  - Indices can be integers (negative from the end), `start:stop:step` slices with Python clamping, `None`, `...`, Python bools (`True` adds a size-1 dimension, `False` a size-0 one) and combinations of these.
  - A single bool mask tensor can index the leading dimensions: `t[t > 0]`.
  - NumPy integers and other `__index__` objects are accepted as integers.
- Errors follow PyTorch's messages and exception classes, which `for` loops rely on:
  - `IndexError` for out-of-range, too-many and 0-dim indices, mismatched masks and float indices.
  - `ValueError` for zero or negative steps and integers outside int64.
  - `TypeError` for unsupported index types.
  - Slice bounds of any size are clamped.
- Known differences:
  - PyTorch returns indexing results as strided views sharing storage. Rustorch returns contiguous copies with the same values, shape and dtype; tests compare against a fresh contiguous clone.
  - PyTorch 2.9.1 accepts several ellipses inconsistently (`x[..., 0, ...]` works, `x[..., ..., 1]` fails with "dimension 2 with size 0"). Rustorch rejects more than one ellipsis.
- Not supported yet: advanced indexing with integer lists or integer tensors, bool masks combined with other items in a tuple, and `__setitem__` (assignment).
- Add native integration tests and 308 official PyTorch 2.9.1 checks, all exact:
  - Every dtype × 77 index forms: mixed orders, zero-size and zero-dimensional tensors, huge steps and bounds, NumPy integers, masks of every rank, and 17 error cases.
  - Each error case asserts the exception class PyTorch must raise, and the source tensor is checked unchanged on error paths too.
- Reviewed with the ECC `rust-reviewer` and `python-reviewer` agents before submission. Their findings led to these fixes:
  - A slice stride that could overflow for huge steps (a debug-build panic, now covered by a regression test).
  - Skipping offset tables for empty results.
  - Clamping slice bounds beyond 128 bits.
  - `ValueError` for integers outside int64, as PyTorch raises.
  - Explicit expected-error assertions, plus 20 added index cases.

## Unreleased — Python package license metadata

- `pyproject.toml` declares `license = "MIT OR Apache-2.0"` and both license files. Built wheels now carry `License-Expression: MIT OR Apache-2.0` in their metadata; previously the wheel included the license files but declared no license.
- License audit:
  - `LICENSE-APACHE` is byte-identical to <https://www.apache.org/licenses/LICENSE-2.0.txt>, and `LICENSE-MIT` is the standard MIT text.
  - The core crate has no runtime dependencies. The optional Python bindings' dependencies (PyO3 and its build tooling) are MIT, Apache-2.0, Apache-2.0 WITH LLVM-exception or Unicode-3.0.
  - No third-party source is vendored. PyTorch is used only as a test-time reference and is not distributed.

## Unreleased — Comparisons, bitwise operations and truth values

- Add `==`, `!=`, `<`, `<=`, `>`, `>=` and the `eq`/`ne`/`lt`/`le`/`gt`/`ge` methods. They take tensors or Python numbers on either side and return bool tensors.
  - In Rust: the `Comparison` enum with `compare` and `compare_scalar`.
  - Operands promote like arithmetic, including wrapped-number and zero-dimensional rules, and broadcast. An int64 tensor compared with a Python float is compared in float32, so `tensor([2**24 + 1]) == 16777216.0` is True, as in PyTorch.
  - Comparisons follow IEEE rules: NaN is unequal to everything and unordered, and -0.0 equals +0.0.
- Add `&`, `|`, `^`, `~` (with reflected forms) and `bitwise_and`/`bitwise_or`/`bitwise_xor`/`bitwise_not`, plus `*_scalar` variants in Rust.
  - They are logical for bool and two's-complement bitwise for int64, with the same promotion (`bool_tensor & 1` is int64).
  - Float results raise PyTorch's `"bitwise_and_cpu" not implemented for 'Float'`-style errors, and `~` on a float tensor raises `TypeError`.
- Add `bool(tensor)` (`is_truthy` in Rust) for one-element tensors, with PyTorch's "ambiguous" errors for zero or several elements. Without it, every Python tensor was truthy, so `if t > 0:` silently passed.
- Tensors hash by identity, like `torch.Tensor`. Comparing with unsupported types follows Python's fallback: `t == "a"` is False, `t < "a"` raises `TypeError`.
- Elementwise kernels now share one broadcasting map, so comparisons and arithmetic use the same layout code.
- Add native integration tests and 1,002 official PyTorch 2.9.1 checks, all exact:
  - All 16 dtype pairs for every comparison, across same-shape, broadcast and zero-dimensional layouts.
  - 8 scalars, including 2^24+1, ±0.0, NaN and infinity, in both operand orders.
  - Bitwise operators and methods for all dtype pairs and scalars, including the float errors.
  - `~`/`bitwise_not` on every dtype.
  - Truth values.
- Not supported: `logical_and`/`logical_or`/`logical_xor`/`logical_not`, shifts (`<<`, `>>`), in-place operators, `torch.eq`-style functions and `equal`/`allclose`.

## Unreleased — Reshape and dimension reordering

- Add `reshape`, `view`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`, `t()` and `.T` for every dtype.
  - In Rust: `reshape`, `view`, `flatten`, `squeeze`, `squeeze_dims`, `unsqueeze`, `transpose`, `permute`, `t` and `reversed_dims`.
  - In Python, shapes and dims are accepted as separate ints or as one list/tuple (`t.reshape(2, 3)` and `t.reshape((2, 3))`).
- Follows PyTorch's rules and messages:
  - One inferred `-1` dimension; "invalid for input of size" errors.
  - The ambiguous `-1` with zero elements is rejected.
  - Negative dims wrap; out-of-range and repeated dims raise errors.
  - Zero-dimensional tensors are handled (flatten gives `[1]`; dim 0/-1 is accepted).
  - `t()` rejects more than two dimensions.
  - Missing, bool and float sizes raise `TypeError`.
- `reshape`, `view`, `flatten`, `squeeze` and `unsqueeze` produce the same contiguous shape and strides as PyTorch.
- Known difference: PyTorch returns `transpose`, `permute`, `t()` and `.T` as strided views sharing storage. Rustorch storage is contiguous-only, so these return a contiguous copy with the same values, shape and dtype; for example, `t()` of a 2×3 tensor has strides `[2, 1]` where PyTorch's view has `(1, 3)`. Without in-place operations the copy is not observable except through `strides`. Strided views are future work.
- Add native integration tests and 272 official PyTorch 2.9.1 checks, all passing. They cover every dtype × 68 operation/shape/argument cases, including errors and zero-size and zero-dimensional tensors. The reordering operations are compared against a fresh contiguous clone (`.contiguous()` keeps view strides for empty tensors).
- Not supported: `view` on non-contiguous storage (there is none yet), `reshape` with `torch.Size`, named dimensions, `movedim`/`swapaxes` aliases, `mT`/`H`, and autograd.
## Unreleased — Compressed CI test evidence

- `scripts/ci/evidence.py` uploads the sanitized JUnit report as `pytest.xml.gz` instead of an uncompressed `pytest.xml`. The approved 1 MiB upload bound now applies to the two compressed files together. The uncompressed report keeps the existing 16 MiB artifact bound.
- With 2,677 tests, the JUnit evidence shrinks from 313 KB to 13 KB, and the whole upload from 740 KB to 448 KB. Before this change, the bound would have been reached at roughly 3,600 tests.
- The autonomous publication gate (`GithubClient._verify_test_artifact`) reads `pytest.xml.gz` through its bounded decompression helper. It still accepts the previous `pytest.xml` layout from earlier runs. Tests cover both layouts, and the existing tampered-evidence tests still pass.

## Unreleased — Reductions along dimensions

- `sum`, `mean`, `amax` and `amin` accept `dim` (an int, or a list or tuple of ints) and `keepdim`; `prod` accepts a single int `dim`, like PyTorch.
  - In Rust: `sum_dims`, `mean_dims`, `prod_dim`, `amax_dims` and `amin_dims`. An empty dim list means every dimension, as `dim=()` does in PyTorch.
  - Every existing per-dtype rule applies along dims: int64 accumulation for bool, wrapping int64, the `mean` error for integer input, NaN propagation and signed zeros.
- Dims follow PyTorch's validation:
  - Negative dims wrap.
  - Out-of-range and repeated dims raise PyTorch's messages.
  - A zero-dimensional tensor accepts dim `0` or `-1` and reduces nothing.
  - `amax`/`amin` over an empty dimension raise "Expected reduction dim N to have non-zero size", naming the first such dim in the order given.
  - `bool` and `float` dims raise `TypeError`.
- Reducing every dimension keeps the existing whole-storage path. Other dim sets gather each output's elements through an offset table, which uses one machine word per element; a strided fast path is future work.
- Add native integration tests and 664 official PyTorch 2.9.1 checks, all passing:
  - All dtypes × 23 shape/dim combinations (negative, repeated, empty, `()`, zero-dimensional and zero-size).
  - `keepdim` on `sum` and `amax`; keepdim's shape logic is shared by every op.
  - NaN, infinities and signed zeros per slice.
  - Random float32/float64 data within per-output rounding-error bounds.
  - Invalid dim types.

  The main dataset uses powers of two, so every slice result is exact in any order and is compared bit-exactly.
- Not compared: string dims (PyTorch named dimensions, unsupported) and bools inside a dim list, which PyTorch's argument parser accepts after an int (`[0, True]`) but rejects first (`(False,)`). `sum(keepdim=True)` without `dim` is accepted (all dims), where PyTorch raises `TypeError`.
- The scalar and dim-reduction suites no longer copy operands into the evidence log after the unchanged-operand check, since the inputs are already logged. The check itself still runs.

## Unreleased — Python number operands

- `+`, `-`, `*` and `/` now accept Python `bool`, `int` and `float` operands on either side (`t + 1`, `2.5 * t`, `1 - t`, `2 / t`), and so do the `add`, `sub`, `mul` and `div` methods. In Rust: the `Scalar` enum, plus `add_scalar`, `sub_scalar`, `rsub_scalar`, `mul_scalar`, `div_scalar` and `rdiv_scalar`.
- Type promotion follows PyTorch's "wrapped number" rules:
  - A number never widens a tensor of the same or a higher category (bool < integer < floating point). `float64_tensor + 0.1` stays float64 and keeps the full-precision `0.1`; `float32_tensor + 2**60` stays float32. This holds for zero-dimensional tensors too.
  - When the number outranks the tensor, the result takes that category's default dtype: `int64_tensor * 2.5` is float32, and `bool_tensor + 2` is int64.
  - `True`/`False` keep PyTorch's bool-subtraction errors.
- `number / tensor` is computed like PyTorch's `Tensor.__rtruediv__`, as `tensor.reciprocal() * number`. In PyTorch 2.9.1 this rounds twice and can differ by one ulp from the correctly rounded `torch.div(number, tensor)`: for example `-3 / tensor([1e300])` is `-3e-300`, not `-2.9999999999999996e-300`. Rustorch matches the operator.
- Unsupported operand types raise `TypeError`: operators return `NotImplemented`, and methods raise directly.
- Add native integration tests and 816 official PyTorch 2.9.1 checks, all bit-exact. They cover every tensor dtype × 12 scalars (bools, ints including 2^62+1, floats including ±0.0, 1e300, infinity and NaN) × 4 operators × both operand orders × one- and zero-dimensional tensors, plus the method forms.
- Not compared: Python ints outside the int64 range. PyTorch wraps them (`t + 2**63` adds -2^63); Rustorch raises `OverflowError`. `torch.add(..., alpha=)`, `rounding_mode`, in-place operators, complex numbers and NumPy scalars remain unsupported.
- `src/python.rs` allows `clippy::useless_conversion`, a false positive in PyO3 0.22's generated method wrappers.

## Unreleased — Reductions and matmul for every dtype

- `sum`, `mean`, `prod`, `amax`, `amin` and `matmul` now accept bool, int64, float32 and float64 tensors. Every operation in Rustorch now supports every implemented dtype.
- Per-dtype rules, following PyTorch:
  - `sum`/`prod` of bool or int64 return int64 and wrap on overflow; wrapping addition and multiplication are order-independent, so these results are exact.
  - `mean` of bool or int64 raises PyTorch's "could not infer output dtype" error.
  - `amax`/`amin` keep the input dtype; for bool they are logical OR/AND.
  - Float64 uses the same pairwise summation as float32.
- `matmul`:
  - Operands must share a dtype, as in PyTorch; there is no promotion.
  - Int64 products wrap on overflow.
  - Bool raises PyTorch's "not implemented for 'Bool'" error, except that `dot` (1-D · 1-D) always raises and empty products return all-false.
- Reductions and `matmul` share the generic per-dtype arithmetic used by elementwise operations; the float32-only accessor and its error are removed.
- Add native integration tests and 219 official PyTorch 2.9.1 checks, all passing:
  - Reductions over bool, int64 and float64, including empty and zero-dimensional inputs, int64 wrap-around, a 100,003-element int64 sum, IEEE-754 special values and float64 overflow.
  - `matmul` for every dtype and shape form, including the bool empty-product rules.
  - All 12 mixed-dtype pairs, which raise errors.
- Float64 `sum`, `mean`, `prod` and random `matmul` use the float32 suites' rounding-error bounds with float64's unit roundoff. Order-independent inputs are compared bit-exactly.
- Python's `NotImplementedError` from PyTorch maps to Rustorch's `ValueError`, like other errors.
- `dim`/`keepdim`, `dtype=` accumulation, batched `matmul` and other dtypes remain unsupported.

## Unreleased — Elementwise operations for every dtype

- `add`, `sub`, `mul`, `div`, `maximum`, `minimum` and their operators, plus `neg`, `abs` and `square`, now work on bool, int64, float32 and float64 tensors.
- Mixed dtypes follow `torch.result_type`. The wider dtype wins (bool < int64 < float32 < float64), except that a zero-dimensional operand decides the dtype only when its category (bool < integer < floating point) is higher than the dimensioned operand's. So `float32[n] + float64[]` stays float32, while `int64[n] + float64[]` is float64.
- Per-dtype behavior:
  - True division of int64 or bool inputs computes in float32.
  - Int64 `+ - * neg abs square` wrap on overflow, like PyTorch.
  - Bool `+` and `maximum` are logical OR; bool `*` and `minimum` are logical AND.
  - `square(bool)` gives int64.
  - Bool subtraction, negation and `abs` raise PyTorch's errors.
- Operands are converted to the result dtype before the kernel runs. This costs a temporary copy for mixed-dtype inputs; same-dtype inputs are not copied.
- Add native integration tests and 492 official PyTorch 2.9.1 differential checks, all bit-exact:
  - Every binary op on all 16 dtype pairs, across same-shape, broadcast and zero-dimensional operand layouts.
  - Every unary op on every dtype, including int64 extremes, NaN, infinities, subnormals and float32 overflow from float64 operands.
  - The expected dtype comes from PyTorch's result, not from Rustorch's promotion rule.
- Mixed-sign zero ties in `maximum`/`minimum` remain excluded, as in the float32 suites. Python scalar operands, other dtypes, `out=`, in-place variants, `rounding_mode`, reductions and matmul on non-float32 dtypes remain unsupported.

## Unreleased — Tensor dtypes: storage, construction and conversion

- Add `DType` (`bool`, `int64`, `float32`, `float64`) and per-dtype CPU storage. In Rust: `Tensor::from_vec` for `Vec<bool | i64 | f32 | f64>`, `zeros_dtype`/`ones_dtype`, `dtype()`, `cpu_values::<T>()` and `to(dtype)`. In Python: a `dtype=` keyword on `Tensor(...)`, `zeros` and `ones` (default `"float32"`), a `.dtype` property, `.to(dtype)`, and `.data` returning Python `bool`/`int`/`float` values. `Tensor::new`, `zeros`, `ones` and `cpu_data()` keep their float32 behavior. `repr` adds `dtype=` for non-float32 tensors.
- `to` follows PyTorch CPU conversion rules: round-to-nearest-even narrowing (float64 overflow becomes infinity), truncation toward zero for float-to-int64, and `x != 0` for bool, so NaN is `True` and `-0.0` is `False`. Converting to the same dtype returns a copy, where PyTorch returns `self`; this is not observable without in-place operations.
- All other operations reject non-float32 tensors, and mixed-dtype operands, with an explicit "supports only float32 tensors" error. Type promotion and per-dtype kernels are the next step.
- The differential harness now records each Rustorch tensor's real dtype instead of an implicit float32. Int64 and bool results are compared exactly, including the Python element type.
- Add native integration tests and 62 official PyTorch 2.9.1 checks, all bit-exact: construction, `zeros`/`ones` for 4 shapes, and all 16 source/target `to` pairs. These include the int64 extremes, 2^24+1 and 2^53+1 rounding, float64 values that overflow or underflow float32, subnormals, signed zeros, infinities and NaN.
- Not compared: float-to-int64 conversion of NaN, infinities and out-of-range values, which PyTorch leaves undefined and which differs between x86 and ARM. Rustorch saturates, and NaN becomes 0. Python construction does not convert element types: `Tensor([1.5], [1], dtype="int64")` raises `TypeError`, where `torch.tensor` truncates. Other dtypes (float16, bfloat16, int8–int32, uint8, complex), `torch.dtype` objects as arguments, `to(device)`, `copy=`, `non_blocking=` and autograd remain unsupported.

## Unreleased — Matrix multiplication

- Add native `Tensor::matmul()` and `__matmul__`, and Python `Tensor.matmul()` and `@`, for 1-D and 2-D contiguous CPU float32 tensors with `torch.matmul` shape rules: vector-vector dot product (zero-dimensional result), matrix-vector, vector-matrix and matrix-matrix. Zero-size inner dimensions produce zeros. Zero-dimensional operands and mismatched inner dimensions raise errors like PyTorch. Batched (3-D and higher) operands are rejected with an explicit unsupported error instead of being broadcast.
- Add native integration tests and 41 official PyTorch 2.9.1 differential checks. 32 comparisons are bit-exact (integer-valued inputs, including a 33x70 by 70x17 product, zero sizes, IEEE-754 propagation and invalid shapes). PyTorch delegates float32 matmul to a platform BLAS whose accumulation order varies by CPU, so random inputs use tolerances derived from the dot-product rounding-error bound; observed differences were 100 to 4,000 times below those bounds.
- Coverage is scoped to forward CPU float32 1-D and 2-D `Tensor.matmul`. Batched broadcasting, `torch.matmul`, `mm`, `mv`, `dot`, `bmm`, `out=`, other dtypes, devices, noncontiguous layouts, autograd and performance parity with BLAS remain unsupported or unverified. The kernel is a straightforward cache-friendly loop without blocking, SIMD or threading.

## Unreleased — Whole-tensor reductions

- Add native `Tensor::sum()`, `mean()`, `prod()`, `amax()` and `amin()` and the matching Python methods for contiguous CPU float32 tensors. Each returns a zero-dimensional tensor. `sum` and `mean` use float32 pairwise summation, whose error grows with log2(n). Empty tensors give 0 (`sum`), NaN (`mean`) and 1 (`prod`); `amax` and `amin` reject empty input like PyTorch. `amax` and `amin` propagate NaN and order `-0.0` below `+0.0`.
- Add native integration tests and 75 official PyTorch 2.9.1 differential comparisons. 47 are bit-exact: `amax`/`amin`, small cases, and large order-independent inputs (100,003-element integer sums and overflow-free power-of-two products). PyTorch's float32 `sum`, `mean` and `prod` accumulate in a CPU-dependent vectorized order, so the remaining random cases use per-case tolerances derived from both implementations' rounding-error bounds; observed differences were at most a few units in the last place.
- Known reference difference, not compared: PyTorch's lane-wise `prod` can overflow or underflow in an intermediate product that a sequential product avoids. For example, `[2, -0.5, 4, -0.25] * 250` gives NaN in PyTorch 2.9.1 (an `inf * 0` lane combination) and the exact `1.0` in Rustorch. Mixed-sign zero ties in `amax`/`amin` are also not compared.
- Coverage is scoped to whole-tensor, forward CPU float32 reductions. `dim`, `keepdim`, `dtype=`, `torch.sum` and other functional forms, `max()`/`min()` with indices, `nansum`/`nanmean`, `out=`, other dtypes, devices, noncontiguous layouts and autograd remain unsupported or unverified.

## Unreleased — Tensor elementwise maximum and minimum

- Add native `Tensor::maximum()` and `Tensor::minimum()` and Python `Tensor.maximum()` and `Tensor.minimum()` for tensor-to-tensor CPU float32 inputs through the existing checked broadcast layout and backend dispatch. Both propagate NaN and follow IEEE 754-2019 `maximum`/`minimum` signed-zero ordering (`-0.0 < +0.0`).
- Add native integration tests and 36 official PyTorch 2.9.1 differential comparisons for scalar, broadcast, zero-size, invalid-shape, NaN, infinity, subnormal and signed-zero inputs with zero tolerance.
- Known reference difference, not compared: for mixed-sign zero ties (`maximum(-0.0, +0.0)`), PyTorch 2.9.1 CPU returns a sign that depends on tensor length and CPU architecture because its vectorized body and scalar tail disagree. Rustorch always returns `+0.0` for `maximum` and `-0.0` for `minimum`.
- Coverage is scoped to forward, out-of-place CPU float32 tensor operands. `torch.maximum`, `torch.max`/`min` with two tensors, `fmax`/`fmin`, `clamp`, Python scalar operands, `out=`, other dtypes, devices, noncontiguous layouts and autograd remain unsupported or unverified. NaN payload and sign parity are unverified.

## Unreleased — Tensor square

- Add checked native `Tensor::square()` and Python `Tensor.square()` for contiguous CPU float32 tensors through backend dispatch, computing `x * x` with independent storage and preserved shape, strides and device.
- Add native integration tests and 13 official PyTorch 2.9.1 differential comparisons for scalar, zero-size, multidimensional, signed-zero, overflow, underflow, subnormal and IEEE-754 inputs with zero tolerance. Coverage is scoped to forward, out-of-place CPU float32 `Tensor.square`. `torch.square`, `square_`, `out=`, other dtypes and integer promotion, devices, noncontiguous layouts and autograd remain unsupported or unverified.

## Unreleased — Tensor absolute value

- Add checked native `Tensor::abs()` and Python `Tensor.abs()` for contiguous CPU float32 tensors through backend dispatch. The result has independent storage, preserves shape, strides and device, maps negative zero to positive zero and infinities to positive infinity, and propagates NaNs.
- Add native integration tests and 11 official PyTorch 2.9.1 differential comparisons for scalar, zero-size, multidimensional and IEEE-754 inputs with zero tolerance and signed-zero checks. Coverage is scoped to forward, out-of-place CPU float32 `Tensor.abs`. `torch.abs`, `abs_`, `absolute`, the built-in `abs()` (`__abs__`), `out=`, other dtypes, devices, noncontiguous layouts and autograd remain unsupported or unverified. NaN payload and sign parity are unverified.

## Unreleased — Tensor true division

- Add native `Tensor::div()` and `__truediv__`, and Python `Tensor.div()` and `/`, for tensor-to-tensor CPU float32 true division through the existing checked broadcast layout and backend dispatch. Results follow IEEE-754 division, including signed zeros, infinities, NaNs and subnormal values.
- Add native integration tests and 34 official PyTorch 2.9.1 differential comparisons for scalar, broadcast, zero-size, IEEE-754 and invalid-shape inputs through both Python entry points, with zero tolerance and signed-zero checks. Coverage is scoped to forward, out-of-place, tensor-to-tensor CPU float32 division. `rounding_mode`, Python scalar operands, `__rtruediv__`, `div_`, `torch.div`, `torch.true_divide`, `out=`, other dtypes and integer promotion, devices, noncontiguous layouts and autograd remain unsupported or unverified. NaN payload and sign parity are unverified.

## Unreleased — Tensor negation

- Add checked native `Tensor::neg()` and Python `Tensor.neg()` and unary `-` for contiguous CPU float32 tensors. Negation allocates independent result storage through backend dispatch, preserves shape, strides and device, and reverses the sign of finite values, infinities and zeros while propagating NaNs.
- Add native integration tests and official PyTorch 2.9.1 differential comparisons for scalar, empty, multidimensional and IEEE-754 inputs through both Python entry points. Coverage is scoped to forward, out-of-place CPU float32 negation. Other dtypes, devices, noncontiguous layouts, autograd, `torch.neg`, `neg_`, aliases and `out=` remain unsupported or unverified. NaN payload and sign parity are unverified. Compatibility status and roadmap completion await independent verification.

## Unreleased — Stage 5

- Independently verify and checkpoint Stage 4. Add exact candidate/target GitHub CI gates, durable archived CI proof, guarded PR merges and atomic dedicated-branch fast-forwards.
- Publish bounded controller-authored engineering and benchmark reports with unchanged full-inventory denominators. Validate report ancestry, historical journals and full private inventory.
- Pin independent macOS/Linux/Windows Actions jobs and guard public standard-runner usage, artifact size, retention and billing approval. Configure optional reviewed private hardware GPU verification with unverified backends blocked.
- Add explicitly authorized empty-remote initialization, Git object-format checking, protected-path review and credential-isolated verification subprocesses.

## Unreleased — Stage 4

- Checkpoint Stage 3 locally and add a persistent autonomous scheduler, independent quota blockers, sequential task selection, and exactly-once verified publication accounting.
- Use trusted controller snapshots, separate Git mirror/worktrees, preserved test baselines, isolated release wheels, official reference comparisons and benchmark regression gates.
- Add portable file locking, Windows process-tree handling and timezone data, host-independent tool configuration, dry-run fixtures, and an independent macOS/Linux/Windows CI matrix.
- Add operator controls and opt-in launchd integration. Production activation and remote publication remain pending maintainer review.

## Unreleased — Stage 3

- Establish persistent, hash-chained local engineering history, sanitized command and agent-event capture, immutable cycle manifests, crash recovery, disk limits, archival and generated daily/README reporting.
- Track deduplicated compatibility snapshots by reference identity, namespace, dtype and physical backend. Preserve Stage 2's versioned inventory and checkpoint.
- Capture matched multi-round benchmark evidence and configurable regression review. A checked, fallible zero-initialized allocation path reduces large zeros initialization time while retaining bounds and allocation-error validation.
- Add targeted allocation and observability regression tests, including controlled failure, duplicate/conflicting records, crash recovery, storage blocking and skipped/empty test results.

## Unreleased — Stage 2

- Review and checkpoint Stage 1 locally; fix pytest collection of historical archive copies. Preserve the previously measured allocation regression.
- Generate full discovered reference symbol, signature/overload and dispatcher inventories from official documentation, installed wheel sources and runtime discovery.
- Map the actual candidate surface and classify every inventory record, with independent numerical, forward, backward, dtype, backend, error and edge-case axes.
- Extract the reusable differential runner while preserving all 98 Stage 1 cases; add ten infrastructure checks.

## Stage 1

- Pin official PyTorch 2.9.1, maturin, pytest and NumPy for reproducible development.
- Add 98 official PyTorch differential cases, a documented API inventory generator, and matched CPU benchmark harness.
- Correct zero-sized contiguous strides, reject overflowing tensor sizes, validate metadata, and implement right-aligned tensor broadcasting.
- Separate backend-owned storage and numerical dispatch from tensor metadata and optional PyO3 binding. Expose CPU device metadata; retain the multi-backend roadmap.
- Use native `TensorError` and fallible Rust constructors; native host access is now `cpu_data()`. The Python constructor, factories, methods, operators and metadata remain available.
- Preserve the three original native test assertions and add native regressions and a doctest.
