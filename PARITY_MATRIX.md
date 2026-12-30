# PyTorch compatibility matrix — reference 2.9.1

> This file is about the first stages, up to 21 December 2026. The [changelog](CHANGELOG.md) has everything after them, and the [README](README.md) says what works today.

## Stage 3 — historical compatibility measurement

The immutable Stage 2 reference is reconciled by unique qualified API identity. Identical repeated records collapse and conflicting duplicates block the measurement. The full discovered symbol, Python variant and dispatcher denominators remain 508,021, 513,943 and 4,439 respectively. Documented/explicit public symbols remain 9,276 and public/candidate symbols remain 307,321. Distinct qualified aliases and unresolved discovery candidates remain visible in their respective scopes.

The Stage 3 allocation change adds one official PyTorch CPU float32 differential case (256×256 zeros), yielding 99 native differential passes with zero failures. All 24 mappings and 17 partial symbol claims remain scoped; no full API claim or GPU backward/device coverage is established. Candidate evidence is tied to an uncommitted workspace fingerprint.

Historical namespace, dtype, backend and status measurements are available in [compatibility history](logs/compatibility_history.jsonl), with the full artifacts in the ignored evidence archive. See the [Stage 3 report](logs/daily_reports/2026-12-21_stage3-20b5543824d3.md).

## Stage 2 — versioned reference and compatibility coverage

Latest local verified checkpoint: `072c79d346bdbcfeaf1cc8f4ff0c7474e7e31492b2bc6bc8c43c16a459b5f778`.

| Inventory scope | Denominator | Mapped candidate | Partial evidence | Fully verified |
| --- | ---: | ---: | ---: | ---: |
| All documented and discovered symbols, including private | 508,021 | 24 | 17 | 0 |
| Public or public-candidate symbols | 307,321 | 24 | 17 | 0 |
| Documented or explicitly exported public symbols | 9,276 | 19 | 13 | 0 |
| Documented public symbols | 6,456 | 19 | 13 | 0 |
| All discovered Python signature/placeholder variants | 513,943 | 24 | 17 | 0 |
| Public or candidate Python variants | 311,952 | 24 | 17 | 0 |
| Registered dispatcher schemas | 4,439 | 5 | 0 | 0 |

Every record has implementation status and independent forward, backward, dtype, numerical, device, signature, error, mutation/aliasing and edge-case fields. The 24 mapped symbols include 7 with unverified related native implementation and 17 with partial scoped evidence. Complete API claims are zero. The 98 passing differential cases are scenario evidence; 619 API/variant/scenario links may share case IDs. Ten additional infrastructure self-tests do not contribute to native coverage.

The official documentation snapshot has 6,687 Python object names. Public candidates include static aliases and inherited runtime members beyond the confirmed documentation/export subset; they remain visible in the conservative denominator. Dynamic/lazy exports, optional namespace runtime availability and the complete overload behavior inventory still need review.

| Backend | Implementation | Reference access | Scoped verification |
| --- | --- | --- | --- |
| CPU | Partial | Available | 98 float32 scenarios |
| Metal/MPS | Missing | Blocked | 0 |
| CUDA | Missing | Blocked | 0 |
| ROCm/HIP | Missing | Blocked | 0 |

[Versioned inventory guide](parity/torch-2.9.1-stage2/README.md) · [Reference summary](parity/torch-2.9.1-stage2/reference-summary.json) · [Implementation map](parity/torch-2.9.1-stage2/implementation-map.json) · [Compatibility metrics](parity/torch-2.9.1-stage2/compatibility-metrics.json) · [Full evidence manifest](parity/torch-2.9.1-stage2/inventory-manifest.json)

## Historical Stage 1 scoped matrix

Stage 6A cross-platform verification identified one safety-related reference discrepancy.
Official PyTorch 2.9.1+cpu on Windows accepted reshaping an empty tensor to
`[4294967296, 4294967296]` and reported zero elements with overflowed shape metadata.
Rustorch rejects the shape. The original differential fixture still executes on every
platform. The exact observed Windows result is recorded as `KNOWN_DIFFERENCE` and
excluded from passing parity and compatibility coverage; any other discrepancy fails
verification. The Linux and macOS references rejected the shape.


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
