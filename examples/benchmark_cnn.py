"""Compare a CPU training step of the digit CNN with official PyTorch 2.9.1.

Run in the development environment on each machine:
    python examples/benchmark_cnn.py --threads 1
    python examples/benchmark_cnn.py --threads 4
    python examples/benchmark_cnn.py --threads 4 --mnist mnist

The default mode times a fixed synthetic batch after warmup. MNIST mode times all
training steps and measures final accuracy on held-out digits. Each timed step
includes clearing gradients, forward, loss, backward and Adam. Data conversion
and evaluation take place outside the timer.
"""

import argparse
import importlib.metadata
import math
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import rustorch
import torch

from cnn import BATCH, SIZE, load, make_model


def reference_model():
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 5 * 5, 10),
    )


def train_step(lib, model, optimizer, images, labels):
    optimizer.zero_grad()
    loss = lib.nn.functional.cross_entropy(model(images), labels)
    loss.backward()
    optimizer.step()
    return loss


def matched_models(seed):
    torch.manual_seed(seed)
    reference = reference_model()
    candidate = make_model()
    candidate.load_state_dict({
        name: rustorch.tensor(value.tolist(), dtype=rustorch.float32)
        for name, value in reference.state_dict().items()
    })
    return {torch: reference, rustorch: candidate}


def digit_arrays(folder, split, expected):
    pictures = load(folder, split)
    if len(pictures) != expected:
        raise ValueError(f"{split}: expected {expected} MNIST images, found {len(pictures)}")
    pixels, labels = zip(*pictures)
    images = np.frombuffer(b"".join(pixels), dtype=np.uint8).reshape(expected, 1, SIZE, SIZE)
    return images, np.asarray(labels, dtype=np.int64)


def mnist_trial(seed, training, test):
    models = matched_models(seed)
    optimizers = {lib: lib.optim.Adam(model.parameters(), lr=0.001) for lib, model in models.items()}
    order = np.random.default_rng(seed)
    train_seconds = dict.fromkeys(models, 0.0)
    images, labels = training
    for epoch in range(3):
        indices = order.permutation(len(labels))
        for batch, start in enumerate(range(0, len(labels), BATCH)):
            selected = indices[start:start + BATCH]
            pixels = images[selected].astype(np.float32) / np.float32(255)
            targets = labels[selected]
            first = (seed + epoch + batch) % 2
            for lib in ((torch, rustorch) if first else (rustorch, torch)):
                x, y = lib.from_numpy(pixels), lib.from_numpy(targets)
                begin = time.perf_counter()
                loss = train_step(lib, models[lib], optimizers[lib], x, y)
                train_seconds[lib] += time.perf_counter() - begin
                if not math.isfinite(loss.item()):
                    raise ValueError(f"{lib.__name__}: nonfinite loss at epoch {epoch + 1}, batch {batch}")
                del loss

    images, labels = test
    results = {}
    for lib, model in models.items():
        model.eval()
        correct = 0
        with lib.no_grad():
            for start in range(0, len(labels), BATCH):
                x = lib.from_numpy(images[start:start + BATCH].astype(np.float32) / np.float32(255))
                guesses = model(x).argmax(1).tolist()
                correct += int(np.count_nonzero(guesses == labels[start:start + BATCH]))
        results[lib] = (train_seconds[lib], 100 * correct / len(labels))
        print(f"seed {seed}, {lib.__name__}: {train_seconds[lib]:.3f} training seconds, "
              f"{correct}/{len(labels)} correct", flush=True)
    return results


def compare_mnist(folder):
    training = digit_arrays(folder, "train", 60_000)
    test = digit_arrays(folder, "t10k", 10_000)
    print(f"{platform.platform()}, Python {platform.python_version()}, "
          f"Rustorch {importlib.metadata.version('rustorch')}, PyTorch {torch.__version__}, "
          f"{torch.get_num_threads()} threads per library, batch {BATCH}, 3 epochs", flush=True)
    trials = [mnist_trial(seed, training, test) for seed in (0, 1, 2)]
    for lib in (rustorch, torch):
        times, accuracies = zip(*(trial[lib] for trial in trials))
        print(f"{lib.__name__}: median training {statistics.median(times):.3f} s, "
              f"mean test accuracy {statistics.mean(accuracies):.3f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--steps", type=int, help="timed steps on synthetic data (default 20)")
    parser.add_argument("--warmup", type=int, help="untimed steps on synthetic data (default 4)")
    parser.add_argument("--mnist", type=Path, help="compare three full training runs using this MNIST folder")
    args = parser.parse_args()
    if args.mnist is not None and (args.steps is not None or args.warmup is not None):
        parser.error("--steps and --warmup apply only to the synthetic benchmark")
    if args.steps is None:
        args.steps = 20
    if args.warmup is None:
        args.warmup = 4
    if min(args.threads, args.steps) < 1 or args.warmup < 0:
        parser.error("threads and steps must be positive and warmup must be nonnegative")
    if torch.__version__.split("+")[0] != "2.9.1":
        parser.error(f"expected PyTorch 2.9.1, found {torch.__version__}")

    libraries = (rustorch, torch)
    for lib in libraries:
        lib.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    counts = [lib.get_num_threads() for lib in libraries]
    if counts != [args.threads, args.threads]:
        raise RuntimeError(f"requested {args.threads} threads, observed {counts}")

    if args.mnist is not None:
        compare_mnist(args.mnist)
        return

    models = matched_models(0)
    reference, candidate = models[torch], models[rustorch]
    images = torch.rand(64, 1, 28, 28)
    labels = torch.randint(10, (64,))
    runs = {
        torch: (reference, torch.optim.Adam(reference.parameters()), images, labels),
        rustorch: (candidate, rustorch.optim.Adam(candidate.parameters()),
                   rustorch.tensor(images.tolist(), dtype=rustorch.float32),
                   rustorch.tensor(labels.tolist(), dtype=rustorch.int64)),
    }
    timings = {lib: [] for lib in libraries}
    max_error = 0.0
    for step in range(args.warmup + args.steps):
        losses = {}
        for lib in (libraries if step % 2 == 0 else reversed(libraries)):
            start = time.perf_counter_ns()
            loss = train_step(lib, *runs[lib])
            elapsed = time.perf_counter_ns() - start
            losses[lib] = loss.item()
            del loss
            if step >= args.warmup:
                timings[lib].append(elapsed / 1_000_000)
        if not (math.isfinite(losses[torch]) and
                math.isclose(losses[torch], losses[rustorch], rel_tol=1e-5, abs_tol=1e-6)):
            raise ValueError(f"step {step + 1}: torch={losses[torch]}, rustorch={losses[rustorch]}")
        max_error = max(max_error, abs(losses[torch] - losses[rustorch]))

    print(f"{platform.platform()} ({platform.machine()}), Python {platform.python_version()}, "
          f"Rustorch {importlib.metadata.version('rustorch')}, "
          f"PyTorch {torch.__version__}, batch 64, warmup {args.warmup}, timed steps {args.steps}")
    for lib in libraries:
        print(f"{lib.__name__}: {lib.get_num_threads()} thread(s), "
              f"median {statistics.median(timings[lib]):.3f} ms/step")
    print(f"Maximum absolute loss difference: {max_error:.3g}")


if __name__ == "__main__":
    main()
