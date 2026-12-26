# Rustorch

A Rust-native deep learning framework targeting PyTorch's observable behavior across native CPU, Metal/MPS, CUDA and ROCm backends.

## Getting started

Rustorch is not on PyPI yet. Installing it from source needs Python 3.9 to 3.15 and a current
[Rust toolchain](https://rustup.rs), on Windows with the MSVC C++ build tools. PyTorch is not
needed.

```sh
git clone https://github.com/furkanaksuoglu/Rustorch.git
cd Rustorch
python3 -m venv .venv          # Windows: py -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install .
python examples/classifier.py
```

Most names are the same as in PyTorch. Dtypes are strings, such as `"int64"`:

```python
import rustorch
from rustorch import nn, optim
from rustorch.nn import functional as F
from rustorch.safetensors import load_file, save_file

rustorch.manual_seed(0)
points = rustorch.rand(1000, 2) * 2 - 1
labels = (points.square().sum(dim=1) < 0.6).to("int64")  # Is the point inside a circle?

model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
optimizer = optim.Adam(model.parameters(), lr=0.01)
for step in range(300):
    optimizer.zero_grad()
    loss = F.cross_entropy(model(points), labels)
    loss.backward()
    optimizer.step()
print(f"loss {loss:.3f}")

save_file(model.state_dict(), "classifier.safetensors")
model.load_state_dict(load_file("classifier.safetensors"))
```

[examples/classifier.py](examples/classifier.py) also measures the accuracy on new points. Rustorch
is in early development and runs on the CPU only; the [changelog](CHANGELOG.md) lists what is
missing and what differs from PyTorch.

### Train a small GPT

[examples/gpt.py](examples/gpt.py) trains a GPT with 161,537 weights on Shakespeare, letter by letter,
and lets it write. This takes less than a minute on a recent Mac:

```sh
python examples/gpt.py
```

It has learned English-looking words, names in capitals and the layout of a play from nothing but the text:

```text
SARWICK:
He whence the his rage't hath peother sorn grough the prrile nighter'd
Wind the numb allight havends.

DUMPEY:
I will not speak it your herefore youndery
Wound a gain
```

The first run downloads the text (1 MB) to `shakespeare.txt`. Use `--text my_text.txt` to learn from
your own text, and `--load gpt.safetensors --seed 1` to write something else without training again.

### Train an image model

[examples/cnn.py](examples/cnn.py) trains a small CNN with 12,810 weights on MNIST, 60,000 pictures of
handwritten digits, and then tests it on 10,000 new ones. This takes about 5 seconds on a recent Mac:

```sh
python examples/cnn.py
```

It gets 98.1% of the new pictures right. The first run downloads the pictures (11 MB) to the folder `mnist`.

<!-- RUSTORCH-DASHBOARD:START -->
## Local engineering dashboard

- Latest local cycle: **PASS** (stage5-independent-ci-and-guarded-publication).
- Tests: 177 Python (99 exact PyTorch comparisons; 15 new Stage 5 tests), 8 Rust + 1 doctest.
- Local baseline: `e6cffc0649f4443fe06c5b5cc787af05f2ead0b00b0555ec1ee72f9e6eeb70cadd`.
- Latest matched zeros [256, 256]: 1583 ns → 1458 ns (-7.9%).
- Distinct confirmed published upgrades: 0.
Reference PyTorch 2.9.1.
Discovered public/candidate symbol denominator: 307,321; mapped: 24; fully verified: 0.
Documented/explicit public symbols: 9,276; fully verified: 0.
- cpu: 17 scoped partial records; 0 verified; 0 reference-blocked.
- cuda: 0 scoped partial records; 0 verified; 307,321 reference-blocked.
- mps: 0 scoped partial records; 0 verified; 307,321 reference-blocked.
- rocm: 0 scoped partial records; 0 verified; 307,321 reference-blocked.
- Open performance review cases: 0.
- Retained historical zeros allocation alert: +69.0% in benchmark and regression history.
- [Latest daily development report](logs/daily_reports/2026-12-21_generated_ca47b85268eb.md)
- [Roadmap](PLAN.md) · [Compatibility matrix](PARITY_MATRIX.md) · [Evidence index](logs/README.md)
<!-- RUSTORCH-DASHBOARD:END -->

The production implementation currently covers dense CPU tensors: bool/int64/float32/float64 creation and dtype conversion, broadcasting elementwise arithmetic with PyTorch type promotion (add, sub, mul, div, maximum, minimum, neg, abs, square), including Python number operands; comparisons and bitwise operations; `where`, `masked_fill`, `clamp`, `exp`, `log` and `sqrt`; `arange`, `tril` and `triu`; the activations `relu`, `gelu`, `sigmoid`, `tanh`, `softmax` and `log_softmax`; seeded random numbers with `manual_seed`, `rand`, `randn`, `randint` and `multinomial`, matching PyTorch's (on some systems not for `multinomial`); models with `nn.Module`, `nn.Parameter`, `nn.Linear`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.Flatten`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, `nn.ModuleList`, `nn.Sequential` and the activation layers `ReLU`, `GELU`, `Sigmoid`, `Tanh`, `Softmax` and `LogSoftmax`, and their weights with `state_dict` and `load_state_dict`; saving and loading `safetensors` files; the losses `cross_entropy` and `mse_loss` in `rustorch.nn.functional`; the `SGD`, `Adam` and `AdamW` optimizers in `rustorch.optim`; `cat` and `stack`; reductions over all or selected dimensions with keepdim (sum, mean, prod, amax, amin; argmax and argmin except for bool), matmul with broadcast batches, and reshape/view/flatten/squeeze/unsqueeze/transpose/permute (views that share memory, as in PyTorch), and indexing and indexed assignment with slices, lists, index tensors and bool masks (`t[1:, ..., None]`, `t[t > 0] = 0`, `t[:, [0, 2]]`; integers and slices return views, lists, index tensors and masks return copies), all for every dtype. Reverse-mode autograd (`requires_grad`, `backward`, `no_grad`) covers add, sub, mul, div, neg, matmul, sum, mean, abs, square, exp, log, sqrt, erf, where, masked_fill, tril, triu, clamp, maximum, minimum, prod, amax, amin, cat, stack, views and indexing; assignment and in-place operators raise on tensors that require gradients. Full API, overload, device and autograd parity remain in development.

## Local development

Rustorch targets macOS, Linux and Windows. Native CPU code uses portable Rust.
The Python bindings and official PyTorch oracle use Python 3.12 for development.
CI verifies the CPU implementation on all three operating systems.

On macOS and Linux:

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

On Windows (PowerShell, with the Rust MSVC toolchain and C++ build tools installed):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace --all-targets
cargo test --locked --doc
cargo test --locked --release
.venv\Scripts\python.exe -m maturin build --release --locked --interpreter .venv\Scripts\python.exe --out dist
.venv\Scripts\python.exe -c "import glob,subprocess,sys; wheels=glob.glob('dist/rustorch-*.whl'); assert len(wheels)==1; subprocess.check_call([sys.executable,'-m','pip','install','--no-deps',wheels[0]])"
.venv\Scripts\python.exe -m pytest -vv
```

For binding-enabled Rust verification, use `--features python` and set `PYO3_PYTHON` to the absolute path of the virtual environment's Python interpreter. Native Rust builds without Python or libtorch.

The Stage 4 scheduler supports portable CLI operation, with optional macOS
launchd and documented Linux/Windows service setup. See the [controller manual](scripts/autonomous/README.md) and [Stage 4 report](logs/daily_reports/2026-12-21_stage4-bb9727ab9e3e.md).
Stage 5 adds exact-commit independent CI and two-phase guarded publication,
with [bounded engineering reports](logs/publications/README.md) and a local [Stage 5 engineering report](logs/daily_reports/2026-12-21_stage5-d0586b650b97.md). The production
daemon is inactive and remote publication remains disabled pending review.

[Architecture](ARCHITECTURE.md) · [Roadmap](PLAN.md) · [Parity matrix](PARITY_MATRIX.md) · [Stage 2 inventory](parity/torch-2.9.1-stage2/README.md) · [Progress](PROGRESS.md) · [Changelog](CHANGELOG.md) · [Evidence index](logs/README.md)

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in Rustorch by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
