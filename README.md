# Rustorch

A Rust-native deep learning framework targeting PyTorch's observable behavior across native CPU, Metal/MPS, CUDA and ROCm backends.

## Local Stage 2 status

| Check | Result |
| --- | --- |
| Native Rust tests | 6 passed, 1 doctest passed |
| Python differential tests | 98 passed, 0 failed, 0 skipped |
| Compatibility infrastructure tests | 10 passed |
| Reference inventory | 6,687 documented Python symbols, 508,021 discovered symbol records |
| Current full API verification | 0 full API claims; 24 mapped symbols, 17 with partial scenario evidence |
| Reference | Official PyTorch 2.9.1, macOS arm64, CPU float32 |
| Formatting, checks, strict Clippy | Pass, native and optional Python |
| GPU implementations | Planned, unverified |

The production implementation currently covers dense contiguous float32 creation, metadata, tensor-to-tensor addition/subtraction/multiplication and broadcasting. Full API, overload, dtype, device and autograd parity remain in development.

## Local development

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace --all-targets
cargo test --locked --doc
cargo test --locked --release
maturin develop --release --locked
python -m pytest -vv
```

For binding-enabled Rust verification, use `--features python` and set `PYO3_PYTHON` to the absolute path of the virtual environment's Python interpreter. Native Rust builds without Python or libtorch.

[Architecture](ARCHITECTURE.md) · [Roadmap](PLAN.md) · [Parity matrix](PARITY_MATRIX.md) · [Stage 2 inventory](parity/torch-2.9.1-stage2/README.md) · [Progress](PROGRESS.md) · [Changelog](CHANGELOG.md) · [Evidence index](logs/README.md)
