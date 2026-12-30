# Rustorch multi-backend architecture

Rustorch is a device-independent, Rust-native deep learning framework under development. The first implemented backend is dense contiguous CPU float32. Python bindings adapt the native API; official PyTorch is a development oracle.

## Stage 1 implementation

| Layer | Responsibility |
| --- | --- |
| `src/lib.rs` | Tensor metadata, checked shape and stride arithmetic, broadcasting, public tensor API and error propagation |
| `src/backend.rs` | Public device identity, backend-owned private storage, allocation and dispatch of arithmetic kernels |
| `src/python.rs` | Optional PyO3 adapter, exception conversion, Python properties and operator bindings |
| `tests/test_pytorch_parity.py` | Deterministic official PyTorch comparisons and structured per-case evidence |

`Tensor` holds backend-specific storage, a storage offset, shape and strides. Storage sits behind `SharedStorage`, an `Arc<RwLock<Arc<Storage>>>` that a tensor shares with its views: readers take a snapshot and release the lock at once, and writers change the data in place unless a snapshot is still in use. Operations never hold two locks, so they cannot deadlock. Math on a noncontiguous view first gathers its elements into a contiguous copy, so kernels only see contiguous or broadcast data. Device identity comes from the storage. CPU storage is one owned vector per dtype; backend dispatch selects contiguous or broadcast execution. Native Rust exposes `Device::Cpu`, `Tensor::device()` and a fallible host-only copy through `cpu_data()` (an `Option<Vec<f32>>`). The Python adapter exposes `device == "cpu"` and copies CPU data into Python lists. Native Rust has zero runtime dependencies with the default features. PyO3 is opt-in through the `python` feature.

A tensor that requires gradients also holds a node of the autograd graph (`src/autograd.rs`): how it was made, the inputs' nodes, and snapshots of the values its derivative needs. `backward` visits nodes from the newest to the oldest. Operations without a derivative rule must call `autograd::reject`, so gradients are never lost silently.

With `create_graph`, the gradients come from recorded operations, so they have a graph of their own. Rules that only combine such operations do this by themselves; the others have a second formula in `src/higher.rs`. `src/python/autograd.rs` connects the graph to Python: hooks, functions of the user and saved tensors. The public names are in `src/python/gradients.py`, `derivatives.py` and `checkpoint.py`.

Complex numbers (`src/complex.rs`) are pairs of floats, so a view can read the same memory as complex numbers or as their parts. The gradient of a complex number holds the derivatives for its real and its imaginary part, as in PyTorch. Rules that multiply by a derivative in the sense of complex analysis conjugate it. `src/fft.rs` has the Fourier transforms, `src/linalg.rs` the decompositions of matrices for floats and complex numbers, and `src/eig.rs` the eigenvalues of matrices without symmetry.

A sparse tensor (`src/sparse.rs`) holds its positions and its values, which are tensors, in the place of elements. The values are recorded for `backward` like any other tensor, so sparse tensors need no rules of their own. Functions that do not know them fail in `validate`. `src/python/sparse.py` puts the results together from new positions and values. `src/python/dispatch.py` chooses these functions for sparse arguments, and changes the dtypes for `amp.autocast`; it replaces the methods of `Tensor` only when a program uses one of the two.

Metadata is logically device-independent. Stage 1 retains public shape/stride fields for native callers and validates them before execution. Storage is private so future device allocations cannot be mistaken for mutable host memory. Device allocation and transfer APIs will be fallible; a future storage variant must own the corresponding backend buffer and resource lifetime.

## Backend plan

| Backend | Initial target | PyTorch reference device | Current state |
| --- | --- | --- | --- |
| Native CPU | macOS, Linux, Windows on supported Rust/Python architectures | `cpu` | PARTIAL, CPU float32 contiguous cases verified locally on macOS |
| Apple Metal/MPS | Supported Apple Silicon macOS systems | `mps` | NOT_STARTED |
| NVIDIA CUDA | Supported NVIDIA GPUs and Linux CUDA runtime | `cuda:N` | NOT_STARTED |
| AMD ROCm/HIP | Supported AMD GPUs and Linux ROCm runtime | `cuda:N` in a ROCm PyTorch build | NOT_STARTED |

ROCm uses a separate native backend identity and HIP runtime. Its Python-facing device mapping must follow the official PyTorch HIP semantics. [PyTorch HIP semantics](https://docs.pytorch.org/docs/2.9/notes/hip.html)

Planned extensions:

1. Define device ordinal, capabilities, logical dtype/layout, allocator and explicit host/device transfer contracts. Preserve storage ownership and checked size computations.
2. Introduce runtime-specific device storage, dispatch availability and typed errors for unavailable operations, unsupported combinations and mismatched devices. Allocate results on the operand's device according to PyTorch semantics. Direct host access is available only for CPU storage. Explicit transfer and synchronization are required for device memory access.
3. Implement native Metal buffer and command queue execution first on supported Apple hardware, followed by CUDA device buffers and streams, and HIP/ROCm allocations and streams. Keep runtime dependencies feature-gated. Introduce backend traits when multiple real storage variants justify their shared interface.
4. Implement dtype and capability dispatch, explicit stream/event dependencies, execution and allocation failure propagation, synchronization, deterministic settings and asynchronous lifetime handling.
5. Extend shared tensor operations, views and broadcasting, then reductions, linear algebra, autograd and training to each backend. Record capability and fallback policy per operation. A diagnostic or explicit transfer must never silently execute a claimed GPU operation on the CPU.

## GPU acceptance contract

Each new device/API/dtype/shape variant requires native Rust tests and an independent Python differential run on the corresponding supported hardware. Reference execution must use the actual device in the pinned official PyTorch build. Record GPU model, OS, driver/runtime, reference build, backend version, memory and synchronization settings. Validate values, shape, dtype, layout, stride, device, mutation/aliasing, errors and gradients where applicable. Exercise supported and unsupported combinations, device transfers, streams, events, deterministic behavior, and relevant performance with explicit synchronization. Use operation- and dtype-specific tolerances with NaN/Inf rules.

Run Metal/MPS cases on an approved Mac with PyTorch MPS available. CUDA cases require an approved NVIDIA GPU and matching official CUDA PyTorch build. ROCm cases require an approved AMD GPU and matching official ROCm PyTorch build. Missing hardware, unavailable kernels or skipped cases remain unverified. The current Rustorch implementation has no implemented GPU backend.

Official versioned references: [MPS](https://docs.pytorch.org/docs/2.9/notes/mps.html), [CUDA](https://docs.pytorch.org/docs/2.9/notes/cuda.html), [HIP/ROCm](https://docs.pytorch.org/docs/2.9/notes/hip.html), [broadcasting](https://docs.pytorch.org/docs/2.9/notes/broadcasting.html).
## Operating-system portability

Native tensor operations and device dispatch must remain platform-independent
at the API boundary. CPU is the first portable implementation. GPU backends
are conditional capabilities based on vendor runtime, build and supported
hardware. Each future backend is independently compared against its matching
official PyTorch build on real supported hardware.

The explicit verification target is macOS, Linux and Windows for CPU builds,
Python bindings and controller infrastructure. Other Rust-supported operating
systems are candidates where dependency and reference builds exist. Host-specific
service adapters and process-locking primitives belong in the controller layer.
The current local evidence is macOS arm64; the three-host CI matrix is defined
and awaits remote execution.
