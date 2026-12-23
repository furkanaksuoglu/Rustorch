"""Official PyTorch 2.9.1 comparisons for contiguous CPU float32 square."""

import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, snapshot


@pytest.mark.parametrize("scenario,shape,values", [
    ("scalar.positive", (), [2.5]),
    ("scalar.negative", (), [-7.25]),
    ("scalar.negative_zero", (), [-0.0]),
    ("zero_size.vector", (0,), []),
    ("zero_size.leading", (0, 2), []),
    ("zero_size.middle", (2, 0, 3), []),
    ("zero_size.trailing", (2, 3, 0), []),
    ("multidimensional.matrix", (2, 3), [1.0, -2.5, 3.0, -4.0, 0.5, -6.0]),
    ("multidimensional.rank_four", (2, 1, 3, 2), list(range(-6, 6))),
    ("multidimensional.random", (3, 17),
     random.Random(SEED).sample(range(-1000, 1000), 51)),
    ("ieee.extremes", (2, 7), [
        float("nan"), -float("nan"), float("inf"), float("-inf"), 0.0, -0.0,
        3.4028234663852886e38, -3.4028234663852886e38,
        1.1754943508222875e-38, -1.1754943508222875e-38,
        1.401298464324817e-45, -1.401298464324817e-45,
        1.1754942106924411e-38, -1.1754942106924411e-38,
    ]),
    ("ieee.overflow", (6,), [
        1.8446742974197924e19, -1.8446742974197924e19, 1.8446744073709552e19,
        2e19, -2e19, 3.4028234663852886e38,
    ]),
    ("ieee.underflow", (6,), [
        1e-23, -1e-23, 1.0842021724855044e-19, 1.0842022e-19, 1e-30, -1e-45,
    ]),
], ids=lambda value: value if isinstance(value, str) else None)
def test_square(compare, scenario, shape, values):
    reference = torch.tensor(values, dtype=torch.float32, device="cpu").reshape(shape)
    candidate = rustorch.Tensor(values, list(shape))
    before = [snapshot(reference), snapshot(candidate)]

    def unchanged(record):
        after = [snapshot(reference), snapshot(candidate)]
        record["operands_after"] = after
        # repr keeps the sign of zero and treats NaN consistently.
        assert repr(after) == repr(before)

    compare(f"square.{scenario}", {"shape": shape, "data": values},
            lambda: reference.square(), lambda: candidate.square(), postcheck=unchanged)
