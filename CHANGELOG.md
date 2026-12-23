# Changelog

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
