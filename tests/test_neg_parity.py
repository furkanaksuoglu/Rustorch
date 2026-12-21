"""Official PyTorch 2.9.1 comparisons for contiguous CPU float32 negation."""

import random
import struct

import pytest
import rustorch
import torch

from scripts.differential import SEED, snapshot


@pytest.mark.parametrize("scenario,shape,values", [
    ("scalar.positive", (), [2.5]),
    ("scalar.negative", (), [-7.25]),
    ("scalar.signed_zero", (), [-0.0]),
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
], ids=lambda value: value if isinstance(value, str) else None)
@pytest.mark.parametrize("syntax", ["method", "operator"])
def test_neg(compare, scenario, shape, values, syntax):
    reference = torch.tensor(values, dtype=torch.float32, device="cpu").reshape(shape)
    candidate = rustorch.Tensor(values, list(shape))
    before = {"reference": snapshot(reference), "candidate": snapshot(candidate)}

    def unchanged(record):
        after = {"reference": snapshot(reference), "candidate": snapshot(candidate)}
        record["operands_before"] = before
        record["operands_after"] = after
        for name in before:
            original = before[name]
            current = after[name]
            for key in ("shape", "strides", "numel", "ndim", "dtype", "device"):
                assert current[key] == original[key]
            # Bitwise comparison also detects changes to signed zeros and NaNs.
            assert [struct.pack("=f", v) for v in current["values"]] == [
                struct.pack("=f", v) for v in original["values"]
            ]

    if syntax == "method":
        compare(f"neg.{scenario}", {"shape": shape, "data": values, "syntax": syntax},
                lambda: reference.neg(), lambda: candidate.neg(), postcheck=unchanged)
    else:
        compare(f"neg.operator.{scenario}", {"shape": shape, "data": values, "syntax": syntax},
                lambda: -reference, lambda: -candidate, postcheck=unchanged)
