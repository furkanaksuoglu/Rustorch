# Changelog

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
