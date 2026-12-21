"""Isolated trusted interpreter entry point; import the freshly built wheel first."""

import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--trusted", type=Path, required=True)
    parser.add_argument("--requires", nargs="*", default=[])
    parser.add_argument("--tests", nargs="*", type=Path)
    parser.add_argument("--junit", type=Path)
    parser.add_argument("--parity", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--revision", default="uncommitted")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(args.wheel.resolve()), str(args.trusted.resolve())]
    import rustorch
    import torch
    if not Path(rustorch.__file__).resolve().is_relative_to(args.wheel.resolve()):
        raise RuntimeError("Rustorch import did not resolve to the isolated candidate wheel")
    if torch.__version__.split("+", 1)[0] != "2.9.1" or Path(torch.__file__).resolve().is_relative_to(args.wheel.resolve()):
        raise RuntimeError("Pinned official PyTorch reference mismatch")
    for name in args.requires:
        if not hasattr(rustorch.Tensor, name):
            raise RuntimeError(f"Required binding member is missing: {name}")
    print(f"Verified imports: Rustorch from candidate wheel; torch {torch.__version__}", flush=True)
    if args.tests is not None:
        if not args.tests or args.junit is None or args.parity is None:
            parser.error("Test roots, JUnit and parity destinations are required")
        os.environ["RUSTORCH_PARITY_LOG"] = str(args.parity)
        os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        os.environ.pop("PYTEST_ADDOPTS", None)
        import pytest
        raise SystemExit(pytest.main(["-vv", "-s", "-p", "no:cacheprovider", "--rootdir", str(args.trusted),
                                      "--import-mode=importlib", f"--junitxml={args.junit}",
                                      *map(str, args.tests)]))
    if args.benchmark is not None:
        sys.argv = ["benchmark_tensor.py", str(args.benchmark), "--rounds", "5", "--repeats", "200",
                    "--warmups", "25", "--revision", args.revision]
        runpy.run_path(str(args.trusted / "scripts/benchmark_tensor.py"), run_name="__main__")


if __name__ == "__main__":
    main()
