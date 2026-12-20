"""Reproducible matched Python-facing CPU tensor benchmark."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time

import rustorch
import torch

SEED = 20261219
SCHEMA_VERSION = 2


def statistics_for(samples, rounds):
    ordered = sorted(samples)
    median = statistics.median(ordered)
    return {
        "min_ns": ordered[0],
        "median_ns": median,
        "p95_ns": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "mad_ns": statistics.median(abs(value - median) for value in ordered),
        "stdev_ns": statistics.pstdev(ordered),
        "sample_count": len(ordered),
        "round_medians_ns": [statistics.median(round_samples) for round_samples in rounds],
        "samples_ns": samples,
    }


def measure_pair(reference, candidate, warmups, repeats, rounds):
    operations = {"torch": reference, "rustorch": candidate}
    results = {name: [] for name in operations}
    for round_index in range(rounds):
        names = list(operations)
        if round_index % 2:
            names.reverse()
        for name in names:
            operation = operations[name]
            for _ in range(warmups):
                operation()
            samples = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                operation()
                samples.append(time.perf_counter_ns() - start)
            results[name].append(samples)
    return {name: statistics_for([sample for group in groups for sample in group], groups)
            for name, groups in results.items()}


def tool_version(command):
    return subprocess.check_output(command, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100, help="samples per round")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--revision", default="working-tree", help="candidate source provenance")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0 or args.rounds < 1:
        parser.error("repeats and rounds must be positive and warmups nonnegative")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = random.Random(args.seed)
    data = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_kind": "synchronous_python_call_allocation_included",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "machine_fingerprint": hashlib.sha256(
            f"{platform.node()}:{platform.machine()}".encode()).hexdigest(),
        "rustc": tool_version(["rustc", "--version"]),
        "cargo": tool_version(["cargo", "--version"]),
        "rustorch_version": importlib.metadata.version("rustorch"),
        "rustorch_revision": args.revision,
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "torch_build_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "rustorch_threads": 1,
        "seed": args.seed,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "rounds": args.rounds,
        "dtype": "float32",
        "device": "cpu",
        "memory": "unmeasured",
        "timer": "perf_counter_ns",
        "timer_resolution_ns": time.get_clock_info("perf_counter").resolution * 1e9,
        "cases": [],
    }
    for shape in [(8, 8), (64, 64), (256, 256)]:
        a = [rng.uniform(-10, 10) for _ in range(math.prod(shape))]
        b = [rng.uniform(-10, 10) for _ in a]
        ta, tb = (torch.tensor(v, dtype=torch.float32).reshape(shape) for v in (a, b))
        ra, rb = (rustorch.Tensor(v, list(shape)) for v in (a, b))
        cases = {
            "new": (lambda: torch.tensor(a, dtype=torch.float32).reshape(shape),
                    lambda: rustorch.Tensor(a, list(shape))),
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
                "operation": name, "shape": shape,
                **measure_pair(reference, candidate, args.warmups, args.repeats, args.rounds),
            })
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
    print(f"Recorded {len(data['cases'])} matched cases, {args.rounds * args.repeats} samples per implementation")


if __name__ == "__main__":
    main()
