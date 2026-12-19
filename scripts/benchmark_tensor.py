"""Matched Python-facing CPU tensor timings; accepts an output file."""

import argparse
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path

import rustorch
import torch

SEED = 20261219


def measure(operation, warmups, repeats):
    for _ in range(warmups):
        operation()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        operation()
        samples.append(time.perf_counter_ns() - start)
    ordered = sorted(samples)
    return {
        "min_ns": ordered[0],
        "median_ns": statistics.median(ordered),
        "p95_ns": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "samples_ns": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be positive and warmups nonnegative")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = random.Random(SEED)
    data = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "rustorch_threads": 1,
        "seed": SEED,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "dtype": "float32",
        "device": "cpu",
        "memory": "unmeasured",
        "cases": [],
    }
    for shape in [(8, 8), (64, 64), (256, 256)]:
        a = [rng.uniform(-10, 10) for _ in range(math.prod(shape))]
        b = [rng.uniform(-10, 10) for _ in a]
        ta, tb = (torch.tensor(v, dtype=torch.float32).reshape(shape) for v in (a, b))
        ra, rb = (rustorch.Tensor(v, list(shape)) for v in (a, b))
        cases = {
            "new": (
                lambda: torch.tensor(a, dtype=torch.float32).reshape(shape),
                lambda: rustorch.Tensor(a, list(shape)),
            ),
            "zeros": (lambda: torch.zeros(shape, dtype=torch.float32),
                      lambda: rustorch.Tensor.zeros(list(shape))),
            "ones": (lambda: torch.ones(shape, dtype=torch.float32),
                     lambda: rustorch.Tensor.ones(list(shape))),
            "add": (lambda: ta.add(tb), lambda: ra.add(rb)),
            "sub": (lambda: ta.sub(tb), lambda: ra.sub(rb)),
            "mul": (lambda: ta.mul(tb), lambda: ra.mul(rb)),
        }
        for name, (reference, candidate) in cases.items():
            data["cases"].append({
                "operation": name,
                "shape": shape,
                "torch": measure(reference, args.warmups, args.repeats),
                "rustorch": measure(candidate, args.warmups, args.repeats),
            })
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2)
    print(f"Recorded {len(data['cases'])} matched benchmark cases in {args.output}")


if __name__ == "__main__":
    main()
