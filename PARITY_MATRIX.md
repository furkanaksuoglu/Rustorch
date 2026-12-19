# PyTorch compatibility matrix — reference 2.9.1

Baseline documentation release 2.9. This is initial compatibility evidence, scoped to the implemented tensor surface. The PyTorch wheel is the official macOS arm64 CPython 3.12 build (commit `5811a8d7da873dd699ff6687092c225caffcf1bb`).

| API family | Rustorch mapping | Status | Evidence and remaining surface |
| --- | --- | --- | --- |
| `torch.tensor`, Tensor construction | `Tensor.new(data, shape)` | PARTIAL | Float32 CPU flat inputs; 8 shape cases, invalid data length and invalid dimensions. Python nested inputs, inferred dtype/defaults, copy options and device selection pending. |
| `torch.zeros`, `torch.ones` | `Tensor.zeros/ones(shape)` | PARTIAL | Eight shapes each, overflow and negative dimensions. Dtype/device/layout, requires_grad and out variants pending. |
| `Tensor.add/sub/mul`; operators | `Tensor.add/sub/mul`, `+/-/*` | PARTIAL | 54 shape/broadcast cases, six IEEE-754 cases, six incompatible-shape cases. Scalar Python operands, alpha, in-place/out, noncontiguous views, dtype promotion and backward pending. |
| `shape`, `stride()`, `numel()`, `ndim`, `device` | `shape`, `strides`, `numel()`, `ndim()`, `device` | PARTIAL | Compared on every valid result. Shape/stride lists and device string differ from PyTorch types; CPU float32 only. |
| Data extraction / tensor representation | `data`, `repr()` | PARTIAL | Flat copied CPU data, read-only Python metadata and custom diagnostic repr. Nested list semantics, storage aliases, view semantics, exact repr and device transfers pending. |
| Dtype/device capabilities | Backend-aware `Device` and private storage | PARTIAL | CPU backend exists. Explicit dtype selection and other backends remain pending. |
| Metal/MPS, CUDA, ROCm/HIP | Planned native device backends | NOT_STARTED | Each needs official PyTorch parity evidence on actual supported hardware. |
| Reductions, statistics, linear algebra, views, indexing, random, autograd, NN, training, serialization, distributed, further namespaces | Roadmap | NOT_STARTED | See [PLAN.md](PLAN.md). |

## Evidence counts

- 98 executed differential cases: 98 passed, 0 failed, 0 skipped; 85 numerical/metadata comparisons and 13 equivalent-error cases.
- 85 finite comparison records have maximum absolute and relative error 0 under exact float32 tolerance, with explicit NaN, infinity and signed-zero checks.
- 6,687 documented Python object names enumerated from the official 2.9 Sphinx inventory, 6,389 classified initially as documented public, 24,005 additional loaded runtime exports and 4,400 dispatcher schemas.
- 19 documented symbol mappings are partial. Complete public API verification and unique overload/behavior denominator remain unestablished. Full framework parity percentage is therefore unknown.

Raw per-scenario evidence and inventory are preserved locally in the Stage 1 runtime archive. [Initial per-scenario matrix](parity/torch-2.9.1-stage1.jsonl) and [inventory summary](parity/torch-2.9.1-inventory-summary.json) record scope and evidence. Current workspace evidence is uncommitted; no verified commit SHA is asserted.

Sources: [official torch API](https://docs.pytorch.org/docs/2.9/torch.html), [Tensor API](https://docs.pytorch.org/docs/2.9/tensors.html), [broadcasting semantics](https://docs.pytorch.org/docs/2.9/notes/broadcasting.html).
