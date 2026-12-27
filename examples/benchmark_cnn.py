"""Compare a CPU training step of the digit CNN with official PyTorch 2.9.1.

Run in the development environment on each machine:
    python examples/benchmark_cnn.py --threads 1
    python examples/benchmark_cnn.py --threads 4

The fixed synthetic batch has the shape of MNIST images. Each timed step includes
clearing gradients, forward, loss, backward and Adam. Installation, data conversion,
warmup and checking the results are outside the reported timings.
"""

import argparse
import importlib.metadata
import math
import platform
import statistics
import time

import rustorch
import torch

from cnn import make_model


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20, help="timed steps per library")
    parser.add_argument("--warmup", type=int, default=4, help="untimed steps per library")
    args = parser.parse_args()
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

    torch.manual_seed(0)
    reference = reference_model()
    candidate = make_model()
    candidate.load_state_dict({
        name: rustorch.tensor(value.tolist(), dtype=rustorch.float32)
        for name, value in reference.state_dict().items()
    })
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
