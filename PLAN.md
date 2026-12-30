# Engineering roadmap

> This file is about the first stages, up to 21 December 2026. The [changelog](CHANGELOG.md) has everything after them, and the [README](README.md) says what works today.

Stage 1 establishes the auditable local baseline, native tensor and backend boundary, pinned PyTorch oracle, and initial parity tests. The reference is PyTorch 2.9.1 (documentation release 2.9).

- [x] Audit and compile the repository; preserve existing Rust tests.
- [x] Add CPU float32 differential cases, repair strides and overflow, implement tensor-to-tensor broadcasting, and eliminate Clippy diagnostics.
- [x] Separate optional Python bindings and backend storage/dispatch. Capture benchmark and parity evidence.
- [x] Stage 2: enumerate the pinned documentation, wheel sources/stubs, runtime exports and dispatcher schemas; generate versioned per-symbol and per-variant coverage and a reusable differential runner.
- [ ] Review dynamic/optional public candidates and complete the behavioral and dtype/device applicability inventory for each planned API.
- [x] Investigate and optimize fallible 256×256 zeros allocation, with repeated matched benchmarks, preserved memory-safety invariants and differential tests. Retain historical regression and timing-drift evidence.
- [x] Stage 3: trusted local telemetry, deduplicated compatibility history, reproducible benchmarks, automatic regression review, daily dashboard, crash recovery and archive verification.
- [ ] Extend tensor storage, dtype, device, views, ownership, strides, indexing, slicing, mutation, comparisons, promotion, and explicit transfer APIs.
- [ ] Add CPU reductions, statistics, linear algebra, random, sorting, FFT, SIMD and parallel optimization.
- [ ] Establish backend capability and dispatch contracts, then native Metal/MPS, NVIDIA CUDA and AMD ROCm/HIP implementations. Use the respective official PyTorch build and actual hardware for every GPU parity claim.
- [ ] Implement reverse-mode autograd, gradient accumulation, no-grad, view/mutation semantics, hooks and higher-order differentiation.
- [ ] Build neural network layers, losses, optimizers, data loading, serialization and reproducibility.
- [ ] Extend advanced operators, attention, sparse/quantized tensors, mixed precision, interoperability and distributed execution.
- [x] Implement the separate autonomous bootstrap, protected controller, persistent scheduling/quota state machine, independent verification and local mock publication workflow.
- [x] Stage 5: define independent macOS/Linux/Windows verification, validate complete private inventory and bounded audit history, require exact candidate and target CI, and simulate authorized atomic publication in isolated repositories.
- [ ] Review the initial publication checkpoint, verify a compatible SHA-256 remote, actual billing guard and branch protection, then execute real hosted CI with explicit publication approval.
- [ ] Verify CPU builds, bindings, and scheduler infrastructure on Linux and Windows via the independent CI matrix. Activate production only after reviewed checkpoint, compatible initialized remote branch and publication approval.

Each roadmap item requires registered differential cases, native tests, applicable build/lint/benchmark gates and a compatibility matrix update. See [Architecture](ARCHITECTURE.md), [Parity matrix](PARITY_MATRIX.md), and the master specification.
