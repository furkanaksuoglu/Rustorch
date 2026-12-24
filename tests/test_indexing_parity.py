"""Official PyTorch 2.9.1 comparisons for basic indexing and boolean masks on every dtype.

PyTorch returns basic-indexing results as strided views of the same storage;
Rustorch returns contiguous copies with the same values, shape and dtype, so
results are compared against a fresh contiguous clone. Error classes are compared
directly, because `for row in t` relies on IndexError.

Not compared: several ellipses (PyTorch 2.9.1 accepts them inconsistently, e.g.
`x[..., ..., 1]` fails with "dimension 2 with size 0"; Rustorch rejects them) and
advanced indexing with integer lists or tensors, which Rustorch does not support yet.
"""

import math
import warnings

import numpy as np
import pytest
import rustorch
import torch

from scripts.differential import Case, run_case, snapshot

NAN = float("nan")
DTYPES = ["bool", "int64", "float32", "float64"]
POOLS = {
    "bool": [True, False, False, True, True],
    "int64": [3, -2, 0, 2**62 + 7, -(2**63), 9, 11],
    "float32": [1.5, -0.0, NAN, -2.25, 3.4028234663852886e38, 0.1, 7.0],
    "float64": [0.1, -0.0, NAN, 1e300, -5e-324, 2.5],
}
E = Ellipsis

# (name, shape, key); "mask:<spec>" keys are built per tensor in the test.
CASES = [
    ("int", (2, 3, 4), 1), ("negative_int", (2, 3, 4), -1), ("int_pair", (2, 3, 4), (1, 2)),
    ("int_triple", (2, 3, 4), (1, 2, 3)), ("column", (2, 3, 4), (slice(None), 1)),
    ("ellipsis_last", (2, 3, 4), (E, -1)), ("int_ellipsis_int", (2, 3, 4), (0, E, 2)),
    ("ellipsis_only", (2, 3, 4), E), ("empty_tuple", (2, 3, 4), ()),
    ("slice", (2, 3, 4), (slice(None), slice(1, 3))), ("step", (2, 3, 4), (slice(None), slice(None, None, 2))),
    ("step_offset", (5, 2), slice(1, None, 3)), ("slice_past_end", (2, 3, 4), (slice(None), slice(5, None))),
    ("negative_slice", (2, 3, 4), (slice(None), slice(-2, None))),
    ("reversed_bounds", (2, 3, 4), (slice(None), slice(2, 1))),
    ("clamped_bounds", (2, 3, 4), (slice(None), slice(-10, 10))),
    ("huge_bounds", (2, 3, 4), (slice(None), slice(2**62, None))),
    ("none", (2, 3, 4), None), ("none_middle", (2, 3, 4), (slice(None), None, 1)),
    ("ellipsis_none", (2, 3, 4), (E, None)), ("double_none", (2, 3, 4), (None, None, 0)),
    ("true", (2, 3, 4), True), ("false", (2, 3, 4), False), ("true_int", (2, 3, 4), (True, 1)),
    ("column_true", (2, 3, 4), (slice(None), True)), ("int_false", (2, 3, 4), (0, False)),
    ("vector_int", (5,), 3), ("vector_slice", (5,), slice(1, 4)),
    ("scalar_empty_tuple", (), ()), ("scalar_none", (), None), ("scalar_ellipsis", (), E),
    ("scalar_true", (), True), ("scalar_false", (), False), ("scalar_ellipsis_none", (), (E, None)),
    ("empty_column", (0, 3), (slice(None), 1)), ("empty_slice", (0, 3), slice(1, 2)),
    ("mask_full", (2, 3, 4), "mask:full"), ("mask_leading", (2, 3, 4), "mask:leading"),
    ("mask_two_leading", (2, 3, 4), "mask:two_leading"), ("mask_scalar_true", (2, 3), "mask:scalar_true"),
    ("mask_scalar_false", (2, 3), "mask:scalar_false"), ("mask_all_false", (2, 3), "mask:all_false"),
    ("mask_empty", (0, 3), "mask:empty"), ("mask_on_scalar", (), "mask:scalar_true"),
    ("mask_on_scalar_false", (), "mask:scalar_false"), ("mask_vector_full", (5,), "mask:full"),
    ("mask_empty_inner", (2, 0, 3), "mask:two_leading_empty"),
    ("none_ellipsis_int", (2, 3, 4), (None, E, 1)), ("ellipsis_none_int", (2, 3, 4), (E, None, 1)),
    ("int_none_slice_ellipsis", (2, 3, 4), (1, None, slice(None), E)),
    ("slice_none_ellipsis_int", (2, 3, 4), (slice(None), None, E, 0)),
    ("none_int_none_slice", (2, 3, 4), (None, 0, None, slice(1, 3))),
    ("middle_empty_int", (2, 0, 3), 1), ("middle_empty_ellipsis_int", (2, 0, 3), (E, 0)),
    ("middle_empty_last_int", (2, 0, 3), (slice(None), slice(None), 1)),
    ("middle_empty_step", (2, 0, 3), (slice(None), slice(None, None, 2))),
    ("negative_start_clamped", (2, 3, 4), slice(-10, None)), ("step_and_int", (5, 2), (slice(1, None, 2), -1)),
    ("huge_step", (3, 4), slice(None, None, 2**62)), ("beyond_int64_bounds", (3, 4), slice(-10**40, 10**40)),
    ("numpy_int", (3, 4), np.int64(1)), ("numpy_bounds", (3, 4), (slice(np.int64(1), None), np.int64(-1))),
    # Errors
    ("out_of_range", (2, 3, 4), 2), ("negative_out_of_range", (2, 3, 4), -3),
    ("huge_index", (2, 3, 4), 2**62), ("too_many", (2, 3, 4), (0, 0, 0, 0)),
    ("empty_dim_index", (0, 3), 0), ("negative_step", (2, 3, 4), (slice(None), slice(None, None, -1))),
    ("zero_step", (2, 3, 4), (slice(None), slice(None, None, 0))), ("scalar_int", (), 0),
    ("scalar_slice", (), slice(0, 1)), ("float_index", (2, 3, 4), 1.5),
    ("float_slice_bound", (2, 3, 4), slice(0.0, 1)), ("string", (2, 3, 4), "a"),
    ("mask_wrong_shape", (2, 3, 4), "mask:wrong_shape"),
    ("middle_empty_index", (2, 0, 3), (slice(None), 0)), ("beyond_int64_index", (2, 3, 4), 2**70),
]
# The exception class each error case must raise in both libraries; every other case must succeed.
EXPECTED_ERRORS = {
    "out_of_range": "IndexError", "negative_out_of_range": "IndexError", "huge_index": "IndexError",
    "too_many": "IndexError", "empty_dim_index": "IndexError", "middle_empty_index": "IndexError",
    "scalar_int": "IndexError", "scalar_slice": "IndexError", "float_index": "IndexError",
    "mask_wrong_shape": "IndexError", "negative_step": "ValueError", "zero_step": "ValueError",
    "beyond_int64_index": "ValueError", "float_slice_bound": "TypeError", "string": "TypeError",
}


def data(dtype, shape):
    pool = POOLS[dtype]
    return [pool[i % len(pool)] for i in range(math.prod(shape))]


def mask(spec, shape, library):
    """Bool masks built identically for both libraries."""
    make = (lambda values, mask_shape: torch.tensor(values, dtype=torch.bool).reshape(mask_shape)) \
        if library == "torch" else (lambda values, mask_shape: rustorch.Tensor(values, list(mask_shape), dtype="bool"))
    pattern = lambda n: [i % 3 != 1 for i in range(n)]  # noqa: E731
    if spec == "full":
        return make(pattern(math.prod(shape)), shape)
    if spec == "leading":
        return make([False, True], (2,))
    if spec == "two_leading":
        return make(pattern(6), (2, 3))
    if spec in ("scalar_true", "scalar_false"):
        return make([spec == "scalar_true"], ())
    if spec == "all_false":
        return make([False] * 6, (2, 3))
    if spec == "empty":
        return make([], (0,))
    if spec == "two_leading_empty":
        return make([], (2, 0))
    return make([True, False, True], (3,))  # wrong_shape


def expected_error(function):
    try:
        function()
        return None
    except (IndexError, ValueError, TypeError) as error:
        return ({type(error).__name__}, {type(error).__name__})


@pytest.mark.parametrize("name,shape,key", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("dtype", DTYPES)
def test_getitem(request, dtype, name, shape, key):
    values = data(dtype, shape)
    reference_tensor = torch.tensor(values, dtype=getattr(torch, dtype)).reshape(shape)
    candidate_tensor = rustorch.Tensor(values, list(shape), dtype=dtype)
    if isinstance(key, str) and key.startswith("mask:"):
        spec = key.split(":", 1)[1]
        reference_key, candidate_key = mask(spec, shape, "torch"), mask(spec, shape, "rustorch")
    else:
        reference_key = candidate_key = key

    def reference():
        with warnings.catch_warnings():
            # torch warns that a str key would be a sequence index before raising TypeError.
            warnings.simplefilter("ignore", UserWarning)
            result = reference_tensor[reference_key]
        # Rustorch returns contiguous copies where PyTorch returns strided views.
        return result.clone(memory_format=torch.contiguous_format)

    errors = expected_error(reference)
    raised = next(iter(errors[0])) if errors else None
    assert raised == EXPECTED_ERRORS.get(name), f"PyTorch raised {raised}"
    before = [snapshot(reference_tensor), snapshot(candidate_tensor)]

    def unchanged(record):
        after = [snapshot(reference_tensor), snapshot(candidate_tensor)]
        assert repr(after) == repr(before)

    # The source must be unchanged on error paths too.
    run_case(Case(test_id=request.node.nodeid, api_id=f"getitem.{name}", dtype=dtype),
             {"data": values, "shape": shape, "key": repr(key)},
             reference, lambda: candidate_tensor[candidate_key],
             errors=errors, postcheck=unchanged)


def test_len_and_iteration_match_torch():
    values = [float(v) for v in range(6)]
    reference, candidate = torch.tensor(values).reshape(2, 3), rustorch.Tensor(values, [2, 3])
    assert len(candidate) == len(reference) == 2
    assert [row.data for row in candidate] == [row.tolist() for row in reference]
    with pytest.raises(TypeError, match="len\\(\\) of a 0-d tensor"):
        len(rustorch.Tensor([1.0], []))
    assert [v.data for v in rustorch.Tensor([], [0])] == []


def test_advanced_and_multiple_ellipsis_indexing_are_rejected():
    tensor = rustorch.Tensor([float(v) for v in range(6)], [2, 3])
    with pytest.raises(TypeError, match="advanced"):
        tensor[[0, 1]]
    with pytest.raises(TypeError, match="advanced"):
        tensor[rustorch.Tensor([1, 0], [2], dtype="int64")]
    with pytest.raises(TypeError, match="inside a tuple"):
        tensor[0, rustorch.Tensor([True, False, True], [3], dtype="bool")]
    with pytest.raises(IndexError, match="single ellipsis"):
        tensor[..., ...]
