"""Official PyTorch 2.9.1 comparisons for cat and stack on every dtype, all bit-exact."""

import pytest
import rustorch
import torch

from test_where_clamp_math_parity import DTYPES, check, tensors

FUNCTIONS = ["cat", "stack"]
CAT_LAYOUTS = [
    ([(6,)], 0), ([(2,), (5,), (1,)], 0), ([(2,), (3,)], -1),
    ([(2, 3), (1, 3)], 0), ([(2, 3), (2, 1), (2, 4)], 1), ([(2, 3), (4, 3)], -2),
    ([(2, 1, 3), (2, 4, 3)], 1), ([(2, 2, 1), (2, 2, 3)], -1),
    ([(0, 3), (2, 3)], 0), ([(2, 0), (2, 3)], 1), ([(1, 0), (4, 0)], 0),
    ([(0,), (2, 3)], 1), ([(2, 3), (0,), (2, 2)], -1), ([(0,), (3,)], 0),
    ([(0,), (0,)], 0), ([(0,), (0,)], 7),
]
STACK_LAYOUTS = [
    ([(), ()], 0), ([(), (), ()], -1), ([(3,)], 0), ([(3,), (3,)], 1), ([(3,)] * 3, -2),
    ([(2, 3), (2, 3)], 0), ([(2, 3)] * 3, 1), ([(2, 3), (2, 3)], 2), ([(2, 3), (2, 3)], -3),
    ([(0,), (0,)], 0), ([(0,), (0,)], 1), ([(2, 0), (2, 0)], 1),
]
LAYOUTS = [("cat", *layout) for layout in CAT_LAYOUTS] + [("stack", *layout) for layout in STACK_LAYOUTS]


def join(request, function, dtypes, shapes, dim):
    made = [tensors(dtype, shape, i) for i, (dtype, shape) in enumerate(zip(dtypes, shapes, strict=True))]
    reference, candidate = [t for _, t, _ in made], [r for _, _, r in made]
    check(request, f"{function}.{'_'.join(dtypes)}",
          {"data": [data for data, _, _ in made], "shapes": shapes, "dim": dim},
          lambda: getattr(torch, function)(reference, dim),
          lambda: getattr(rustorch, function)(candidate, dim), watch=(*reference, *candidate))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS, ids=repr)
def test_layouts(request, dtype, layout):
    function, shapes, dim = layout
    join(request, function, [dtype] * len(shapes), shapes, dim)


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("left", DTYPES)
@pytest.mark.parametrize("right", DTYPES)
def test_promotion(request, function, left, right):
    join(request, function, [left, right], [(2, 3), (2, 3)], 1)


@pytest.mark.parametrize("left", DTYPES)
@pytest.mark.parametrize("right", DTYPES)
def test_zero_dim_stack_promotion(request, left, right):
    join(request, "stack", [left, right, "bool"], [(), (), ()], 0)


@pytest.mark.parametrize("skipped", DTYPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_skipped_tensor_sets_dtype(request, skipped, dtype):
    join(request, "cat", [skipped, dtype], [(0,), (2, 3)], 0)


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("form", ["default_dim", "tuple", "keywords", "same_tensor"])
def test_call_forms(request, function, form):
    _, ta, ra = tensors("float32", (2, 3))
    _, tb, rb = tensors("float32", (2, 3), 2)
    call = {
        "default_dim": lambda join, a, b: join([a, b]),
        "tuple": lambda join, a, b: join((a, b), 1),
        "keywords": lambda join, a, b: join(tensors=[a, b], dim=-1),
        "same_tensor": lambda join, a, b: join([a, a, a], 1),
    }[form]
    check(request, f"{function}.form.{form}", {"form": form},
          lambda: call(getattr(torch, function), ta, tb),
          lambda: call(getattr(rustorch, function), ra, rb), watch=(ta, tb, ra, rb))


# IndexError and RuntimeError become ValueError in Rustorch, as in its other functions.
ERRORS = {
    "zero_dim": ("cat", lambda z: ([z(2), z()], 0), RuntimeError, ValueError),
    "all_zero_dim": ("cat", lambda z: ([z(), z()], 0), RuntimeError, ValueError),
    "size": ("cat", lambda z: ([z(2, 3), z(2, 4)], 0), RuntimeError, ValueError),
    "size_empty": ("cat", lambda z: ([z(1, 0), z(2, 3)], 0), RuntimeError, ValueError),
    "size_after_skipped": ("cat", lambda z: ([z(0), z(2, 3), z(2, 4)], 0), RuntimeError, ValueError),
    "rank": ("cat", lambda z: ([z(2, 3), z(3)], 0), RuntimeError, ValueError),
    "unequal": ("stack", lambda z: ([z(2, 3), z(2, 4)], 0), RuntimeError, ValueError),
    "unequal_rank": ("stack", lambda z: ([z(0), z(2, 3)], 0), RuntimeError, ValueError),
    "stack_nothing": ("stack", lambda z: ([], 0), RuntimeError, ValueError),
    "cat_nothing": ("cat", lambda z: ([], 0), ValueError, ValueError),
    "cat_dim": ("cat", lambda z: ([z(2, 3)], 2), IndexError, ValueError),
    "cat_dim_negative": ("cat", lambda z: ([z(0), z(2, 3)], -3), IndexError, ValueError),
    "stack_dim": ("stack", lambda z: ([z(2, 3)], 3), IndexError, ValueError),
    "stack_dim_negative": ("stack", lambda z: ([z(2, 3)], -4), IndexError, ValueError),
    "cat_none_dim": ("cat", lambda z: ([z(2)], None), RuntimeError, TypeError),
    "stack_none_dim": ("stack", lambda z: ([z(2)], None), TypeError, TypeError),
    **{f"{function}_{name}": (function, call, TypeError, TypeError)
       for function in FUNCTIONS
       for name, call in {
           "tensor": lambda z: (z(2, 3), 0), "int": lambda z: (3, 0),
           "generator": lambda z: ((t for t in [z(2)]), 0), "number_item": lambda z: ([z(2), 1], 0),
           "none_item": lambda z: ([z(2), None], 0), "float_dim": lambda z: ([z(2)], 0.0),
           "bool_dim": lambda z: ([z(2, 2)], True)}.items()},
}


@pytest.mark.parametrize("case", ERRORS)
def test_errors(case):
    function, arguments, reference, candidate = ERRORS[case]
    with pytest.raises(reference) as theirs:
        getattr(torch, function)(*arguments(lambda *shape: torch.zeros(shape)))
    with pytest.raises(candidate) as ours:
        getattr(rustorch, function)(*arguments(lambda *shape: rustorch.Tensor.zeros(list(shape))))
    if case.endswith(("float_dim", "bool_dim", "none_dim")):
        assert "'dim': must be int, not" in str(ours.value)
    elif "invalid combination of arguments" not in str(theirs.value):  # That lists torch's overloads.
        assert str(ours.value) == str(theirs.value)
