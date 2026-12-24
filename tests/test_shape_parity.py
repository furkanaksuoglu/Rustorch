"""Official PyTorch 2.9.1 comparisons for reshape, view, flatten, squeeze, unsqueeze,
transpose, permute, t() and .T on every dtype.

reshape, view, flatten, squeeze and unsqueeze of a contiguous tensor are contiguous
in PyTorch too, so they are compared exactly, including strides. PyTorch returns
transpose, permute, t() and .T as strided views; Rustorch returns contiguous copies
with the same values, so those are compared against a fresh contiguous clone.
"""

import math
import warnings

import pytest
import rustorch
import torch

from scripts.differential import Case, run_case, snapshot

NAN = float("nan")
DTYPES = ["bool", "int64", "float32", "float64"]
POOLS = {
    "bool": [True, False, False, True, True],
    "int64": [3, -2, 0, 2**62 + 7, -(2**63), 9],
    "float32": [1.5, -0.0, NAN, -2.25, 3.4028234663852886e38, 0.1, 7.0],
    "float64": [0.1, -0.0, NAN, 1e300, -5e-324, 2.5],
}


def data(dtype, shape):
    pool = POOLS[dtype]
    return [pool[i % len(pool)] for i in range(math.prod(shape))]


# (operation, shape, arguments)
CASES = [
    ("reshape", (2, 3), (3, 2)), ("reshape", (2, 3), (-1,)), ("reshape", (2, 3), ((3, -1),)),
    ("reshape", (2, 3), ([1, 6],)), ("reshape", (2, 3, 4), (4, -1, 2)), ("reshape", (), ()),
    ("reshape", (), (1, 1)), ("reshape", (), (-1,)), ("reshape", (0, 3), (-1, 3)),
    ("reshape", (0, 3), (5, 0)), ("reshape", (2, 3), (4, 4)), ("reshape", (2, 3), (-1, -1)),
    ("reshape", (2, 3), (-2, 3)), ("reshape", (2, 3), (-1, 0)), ("reshape", (0, 3), (0, -1)),
    ("reshape", (2, 3), (True, 6)), ("reshape", (2, 3), (2.0, 3)),
    ("view", (2, 3), (3, 2)), ("view", (2, 3), (-1,)), ("view", (2, 3, 4), ((6, 4),)),
    ("view", (2, 3), (7,)),
    ("flatten", (2, 3, 4), ()), ("flatten", (2, 3, 4), (0, 1)), ("flatten", (2, 3, 4), (-2,)),
    ("flatten", (2, 3, 4), (1, 1)), ("flatten", (), ()), ("flatten", (0, 3), ()),
    ("flatten", (2, 3, 4), (1, 0)), ("flatten", (2, 3, 4), (3,)),
    ("squeeze", (1, 3, 1, 2), ()), ("squeeze", (1, 3, 1, 2), (0,)), ("squeeze", (1, 3, 1, 2), (1,)),
    ("squeeze", (1, 3, 1, 2), ((0, 2),)), ("squeeze", (1, 3, 1, 2), (-2,)), ("squeeze", (), (0,)),
    ("squeeze", (), ()), ("squeeze", (1, 3, 1, 2), (4,)), ("squeeze", (1, 3, 1, 2), ((0, 0),)),
    ("unsqueeze", (2, 3), (0,)), ("unsqueeze", (2, 3), (2,)), ("unsqueeze", (2, 3), (-1,)),
    ("unsqueeze", (2, 3), (-3,)), ("unsqueeze", (), (0,)), ("unsqueeze", (2, 3), (3,)),
    ("unsqueeze", (2, 3), (-4,)),
    ("transpose", (2, 3), (0, 1)), ("transpose", (2, 3, 4), (0, 2)), ("transpose", (2, 3, 4), (-1, 1)),
    ("transpose", (2, 3), (1, 1)), ("transpose", (), (0, -1)), ("transpose", (2, 3), (0, 2)),
    ("permute", (2, 3), (1, 0)), ("permute", (2, 3, 4), ((2, 0, 1),)), ("permute", (2, 3, 4), (1, 2, 0)),
    ("permute", (2, 3), (-1, 0)), ("permute", (0, 3, 2), (2, 0, 1)), ("permute", (), ()),
    ("permute", (2, 3), (0,)), ("permute", (2, 3), (0, 0)), ("permute", (2, 3), (0, 2)),
    ("t", (2, 3), ()), ("t", (3,), ()), ("t", (), ()), ("t", (2, 3, 4), ()),
    ("T", (2, 3), None), ("T", (3,), None), ("T", (2, 3, 4), None), ("T", (), None),
]
VIEWS = {"transpose", "permute", "t", "T"}


def call(tensor, operation, arguments):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch warns about .T on non-2-D tensors
        if arguments is None:
            return getattr(tensor, operation)
        return getattr(tensor, operation)(*arguments)


def expected_error(function):
    try:
        function()
        return None
    except TypeError:
        return ({"TypeError"}, {"TypeError"})
    except IndexError:
        return ({"IndexError"}, {"ValueError"})
    except RuntimeError:
        return ({"RuntimeError"}, {"ValueError"})


@pytest.mark.parametrize("operation,shape,arguments", CASES,
                         ids=[f"{c[0]}.{c[1]}.{c[2]}" for c in CASES])
@pytest.mark.parametrize("dtype", DTYPES)
def test_shape_operation(request, dtype, operation, shape, arguments):
    values = data(dtype, shape)
    reference_tensor = torch.tensor(values, dtype=getattr(torch, dtype)).reshape(shape)
    candidate_tensor = rustorch.Tensor(values, list(shape), dtype=dtype)

    def reference():
        result = call(reference_tensor, operation, arguments)
        # Rustorch returns contiguous copies where PyTorch returns strided views. A fresh
        # contiguous clone is the reference: `.contiguous()` keeps view strides when empty.
        return result.clone(memory_format=torch.contiguous_format) if operation in VIEWS else result

    errors = expected_error(reference)
    before = [snapshot(reference_tensor), snapshot(candidate_tensor)]

    def unchanged(record):
        after = [snapshot(reference_tensor), snapshot(candidate_tensor)]
        assert repr(after) == repr(before)

    run_case(Case(test_id=request.node.nodeid, api_id=f"{operation}.{dtype}",
                  dtype="float32" if errors else dtype),
             {"data": values, "shape": shape, "arguments": repr(arguments)},
             reference, lambda: call(candidate_tensor, operation, arguments),
             errors=errors, postcheck=None if errors else unchanged)


def test_transpose_is_a_contiguous_copy():
    tensor = rustorch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    transposed = tensor.t()
    assert transposed.strides == [2, 1]  # PyTorch's view would have strides (1, 3)
    assert transposed.data == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    assert tensor.data == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
