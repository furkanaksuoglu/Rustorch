# Rustorch

A deep learning library written in Rust, used from Python like PyTorch. It is an early version: it runs on the CPU
only and covers a part of PyTorch, and that part is tested against PyTorch 2.9.1.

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

Most names are the same as in PyTorch, so for many programs it is enough to change the imports:
`import rustorch as torch`, `from rustorch import nn`.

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
runs on the CPU only; [below](#what-works-and-what-is-missing) is what is missing.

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

### Update a GPT after an edit

[examples/edits.rs](examples/edits.rs) is an experiment in Rust. Its GPT has random weights, and each letter looks
back only 16 letters, so an inserted letter can change at most the 45 letters after it. Only those are computed again,
and the result is bit for bit what the same code gives for the whole text. In a text of 10,000 letters this takes
0.6 ms with one thread on a recent Mac, and computing everything after the edit takes 69 ms.

```sh
cargo run --release --example edits
```

## What works and what is missing

| | Works | Missing |
|---|---|---|
| Layers | `Linear`, `Conv1d`, `Conv2d` and `ConvTranspose2d` with all their options, batch, layer, group and instance normalization, pooling, padding, `Upsample`, `Embedding`, `LSTM`, `GRU`, `RNN`, `MultiheadAttention`, `TransformerEncoder`, `Dropout`, the usual activations and containers, your own `Module` classes | `Conv3d`, 3-D pooling, `TransformerDecoder`, packed sequences |
| Training | gradients, `SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adadelta`, `Adamax`, `NAdam`, `RAdam`, learning rate schedules, the usual losses, gradient clipping, `nn.init` | gradients of gradients, `LBFGS`, your own `autograd.Function`, tensor hooks, mixed precision |
| Data | `Dataset`, `DataLoader`, samplers, `random_split`, NumPy arrays | `torchvision`; `num_workers` is accepted, but the samples are loaded in one process |
| Tensors | `bool`, `int64`, `float32`, `float64`; about 250 of the usual operations | other dtypes such as `uint8`, `int32` and `float16`; `linalg` except `norm`, `fft`, `distributions` |
| Files | `rustorch.save` and `rustorch.load` in PyTorch's `.pt` format, for tensors and `state_dict`s; `safetensors` | whole pickled models, `jit`, `onnx` |
| Devices | CPU, with several threads | GPU |

Something that is missing raises an error; it is not left out silently. These things work, but differ from PyTorch:

- `from_numpy`, `numpy()` and `expand` make copies, so later changes to one do not reach the other.
- Layers with `inplace=True` give the right result, but leave their input as it was.
- `x.int()` gives `int64`, the only integer dtype.
- While gradients are recorded, `x += y` works, but changing a part of a tensor through a view, as in `x[0] += y`,
  is an error. `x[0] = x[0] + y` works.
- `print` shows tensors in another form.
- Among equal values, `topk` and `argsort` can choose other positions.

The [changelog](CHANGELOG.md) lists smaller differences.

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

The [controller manual](scripts/autonomous/README.md) describes the scheduler for local engineering tasks, which is
not active.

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

<details>
<summary>Engineering dashboard (generated)</summary>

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

</details>
