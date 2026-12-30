# Rustorch

A deep learning library written in Rust, used from Python like PyTorch. It is an early version: it runs on the CPU
only. It has most of the functions and layers that PyTorch has for the CPU, tested against PyTorch 2.9.1.

## Getting started

```sh
python3 -m venv .venv          # Windows: py -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install rustorch
```

It needs Python 3.9 or later, and neither Rust nor PyTorch. There are ready-made packages for macOS (Apple and Intel),
Linux (Intel/AMD and ARM, but not Alpine) and Windows (Intel/AMD). On other systems and with free-threaded Python, `pip`
builds Rustorch from source, which needs a current [Rust toolchain](https://rustup.rs), on Windows with the MSVC C++
build tools. The Rust crate named `rustorch` on crates.io is a different project.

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

[examples/classifier.py](https://github.com/furkanaksuoglu/Rustorch/blob/main/examples/classifier.py) also measures the accuracy on new points. Rustorch
runs on the CPU only; [below](#what-works-and-what-is-missing) is what is missing.

The examples below are in the repository:

```sh
git clone https://github.com/furkanaksuoglu/Rustorch.git
cd Rustorch
```

### Train a small GPT

[examples/gpt.py](https://github.com/furkanaksuoglu/Rustorch/blob/main/examples/gpt.py) trains a GPT with 161,537 weights on Shakespeare, letter by letter,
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

[examples/cnn.py](https://github.com/furkanaksuoglu/Rustorch/blob/main/examples/cnn.py) trains a small CNN with 12,810 weights on MNIST, 60,000 pictures of
handwritten digits, and then tests it on 10,000 new ones. This takes about 5 seconds on a recent Mac:

```sh
python examples/cnn.py
```

It gets 98.1% of the new pictures right. The first run downloads the pictures (11 MB) to the folder `mnist`.

### Update a GPT after an edit

[examples/edits.rs](https://github.com/furkanaksuoglu/Rustorch/blob/main/examples/edits.rs) is an experiment in Rust. Its GPT has random weights, and each letter looks
back only 16 letters, so an inserted letter can change at most the 45 letters after it. Only those are computed again,
and the result is bit for bit what the same code gives for the whole text. In a text of 10,000 letters this takes
0.6 ms with one thread on a recent Mac, and computing everything after the edit takes 69 ms.

```sh
cargo run --release --example edits
```

## What works and what is missing

| | Works | Missing |
|---|---|---|
| Layers | the layers, losses and functions of `torch.nn`: for example `Linear`, convolutions, pooling and padding in 1 to 3 dimensions, all normalizations, `Embedding`, `LSTM`, `GRU`, `RNN` with packed sequences, `MultiheadAttention`, `Transformer`, lazy layers, `CTCLoss`; `nn.init`; `nn.utils` with pruning and parametrizations; your own `Module` classes with hooks, also for gradients and for all modules at once | |
| Training | gradients, also of gradients; your own `autograd.Function`; hooks of tensors; `func` with `grad`, `vmap`, `jacrev`, `hessian` and others; `gradcheck`; `utils.checkpoint`; `amp.autocast` and `GradScaler` on the CPU; all optimizers of `torch.optim`, such as `SGD`, `AdamW`, `SparseAdam`, `LBFGS` and `Muon`, all learning rate schedules, averages of models (`swa_utils`), gradient clipping; `rustorch.testing` | training on several computers |
| Data | `Dataset`, `DataLoader`, samplers, `random_split`, NumPy arrays | `torchvision`; `num_workers` is accepted, but the samples are loaded in one process |
| Tensors | all number types of PyTorch except the quantized ones: `bool`, `int8` to `int64`, `uint8` to `uint64`, `float16`, `bfloat16`, `float32`, `float64`, `complex32`, `complex64`, `complex128`; more than 560 functions, most of them also as methods and in place; all of `linalg`, `fft`, `special` and `distributions`; `stft`; sparse tensors in the layouts `coo`, `csr`, `csc`, `bsr` and `bsc` | quantized tensors; semi-structured sparse tensors |
| Files | `rustorch.save` and `rustorch.load` in PyTorch's `.pt` format, for tensors and `state_dict`s; `safetensors` | whole pickled models, `jit`, `onnx` |
| Devices | CPU, with several threads | GPU |

Something that is missing raises an error; it is not left out silently. These things work, but differ from PyTorch:

- `from_numpy`, `numpy()` and `expand` make copies, so later changes to one do not reach the other.
- Layers with `inplace=True` give the right result, but leave their input as it was.
- Comparing a tensor of a small integer type with a number that does not fit uses the real number: `rustorch.tensor([44], dtype=rustorch.uint8) == 300` is false. PyTorch cuts 300 down to 44 first.
- Functions with several steps compute `float16` and `bfloat16` in `float32` and round only the result, so the last digit can differ from PyTorch, which rounds in between in some of them.
- While gradients are recorded, `x += y` works, but changing a part of a tensor through a view, as in `x[0] += y`,
  is an error. `x[0] = x[0] + y` works.
- `print` shows tensors in another form.
- The vectors of `svd`, `eigh` and `eig` can have the opposite sign, or another phase if they are complex, and `eig` can return the eigenvalues in another order. This is just as correct.
- `conj()` and `mH` of complex numbers make a copy. In PyTorch they are views, so a later change reaches both.
- Among equal values, `topk` and `argsort` can choose other positions.
- `SGD`, `Adam` and `AdamW` take the learning rate also as a tensor, but their other options only as numbers.
- `as_strided` makes a copy if its elements overlap.
- `func.vmap` calls the function once for each part, so it is as fast as a loop.
- A hook of a tensor that uses this tensor itself, or the model that it belongs to, keeps it in memory until the hook is removed.
- Positions outside of a sparse tensor are always an error. `pow` and division by 0 treat the elements that a sparse tensor leaves out as 0, as in PyTorch.
- `no_grad` inside of a function for `func.jvp`, `jacfwd` or `hessian` is an error.

The [changelog](https://github.com/furkanaksuoglu/Rustorch/blob/main/CHANGELOG.md) lists smaller differences.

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

The [controller manual](https://github.com/furkanaksuoglu/Rustorch/blob/main/scripts/autonomous/README.md) describes the scheduler for local engineering tasks, which is
not active.

[Architecture](https://github.com/furkanaksuoglu/Rustorch/blob/main/ARCHITECTURE.md) · [First roadmap](https://github.com/furkanaksuoglu/Rustorch/blob/main/PLAN.md) · [First parity matrix](https://github.com/furkanaksuoglu/Rustorch/blob/main/PARITY_MATRIX.md) · [Stage 2 inventory](https://github.com/furkanaksuoglu/Rustorch/blob/main/parity/torch-2.9.1-stage2/README.md) · [Progress of the first stages](https://github.com/furkanaksuoglu/Rustorch/blob/main/PROGRESS.md) · [Changelog](https://github.com/furkanaksuoglu/Rustorch/blob/main/CHANGELOG.md) · [Evidence index](https://github.com/furkanaksuoglu/Rustorch/blob/main/logs/README.md)

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/furkanaksuoglu/Rustorch/blob/main/LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](https://github.com/furkanaksuoglu/Rustorch/blob/main/LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in Rustorch by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
