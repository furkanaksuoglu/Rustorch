"""Official PyTorch 2.9.1 comparisons for arange, tril, triu, masked_fill, zeros and ones."""

import pytest
import rustorch
import torch
from test_autograd_parity import make, numbers
from test_index_assign_parity import compare
from test_nn_parity import dtype_of

INF, NAN = float("inf"), float("nan")
# arguments, dtype; "!" marks an error.
ARANGE = {
    "end": ((5,), None), "float_end": ((5.0,), None), "nothing": ((0,), None), "start": ((2, 5), None),
    "backwards": ((5, 2, -1), None), "backwards_step": ((5, -4, -3), None), "bool": ((True,), None),
    "bools": ((False, True, True), None), "step": ((0, 5, 2), "float64"), "float_step": ((0, 3, 0.5), None),
    "infinite_step": ((0, 1, INF), None), "to_int": ((0.5, 5), "int64"),
    "step_to_int": ((0, 5, 1.5), "int64"), "large": ((2**63 - 3, 2**63 - 1), None), "small": ((-2**63, -2**63 + 5, 2), None),
    "same": ((3, 3, -1), None), "rounded": ((16777210, 16777220), "float32"), "vectorized": ((-7, 50), "float32"),
    "wrong_way!": ((5, 2), None), "negative_end!": ((-3,), None), "zero_step!": ((0, 1, 0), None), "wrong_way_before_rounding!": ((-0.25,), "int64"),
    "zero_float_step!": ((0, 1, 0.0), None), "nan_step!": ((0, 1, NAN), None), "infinite!": ((INF,), None),
    "nan!": ((NAN,), None), "nan_to_int!": ((NAN,), "int64"), "too_many!": ((1e30,), None), "bool_dtype!": ((2,), "bool"),
    "string!": (("3",), None), "none!": ((None,), None),
}


@pytest.mark.parametrize("name", ARANGE)
def test_arange(request, name):
    arguments, dtype = ARANGE[name]

    def run(lib):
        return lib.arange(*arguments, dtype=dtype and dtype_of(lib, dtype))

    compare(request, "arange." + name, {"arguments": repr(arguments), "dtype": dtype}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("dtype,rtol", [("float32", 2e-7), ("float64", 1e-15)])
def test_arange_rounding(request, dtype, rtol):
    """PyTorch rounds some values differently, depending on the vector size of the CPU."""
    compare(request, "arange.uneven", {"dtype": dtype}, lambda: torch.arange(1, 50, 0.3, dtype=dtype_of(torch, dtype)),
            lambda: rustorch.arange(1, 50, 0.3, dtype=dtype), rtol=rtol)


def test_arange_arguments():
    for lib in (torch, rustorch):
        assert lib.arange(end=3).tolist() == lib.arange(0, end=3).tolist() == [0, 1, 2]
        assert lib.arange(start=1, end=6, step=2).tolist() == [1, 3, 5]
        for wrong in ({}, {"start": 0, "step": 1}, {"end": 5, "step": 2}):
            with pytest.raises(TypeError):
                lib.arange(**wrong)


@pytest.mark.parametrize("diagonal", [0, 1, -1, 3, -3, 2**62, -2**62])
@pytest.mark.parametrize("shape", [(3, 3), (2, 4), (4, 2), (2, 2, 3), (2, 0), (0, 3, 3)], ids=str)
@pytest.mark.parametrize("name", ["tril", "triu"])
def test_triangles(request, name, shape, diagonal):
    def run(lib):
        return getattr(lib, name)(make(lib, [value - 9 for value in numbers(shape, 1)], shape, "float32", False), diagonal)

    compare(request, name, {"shape": shape, "diagonal": diagonal}, lambda: run(torch), lambda: run(rustorch))


# The tensor's shape and dtype, the mask's shape, and the value.
FILLS = {
    "number": ((3, 3), "float32", (3, 3), -INF), "rows": ((3, 2), "float64", (3, 1), 2), "mask_is_larger": ((3,), "float32", (2, 3), 1.5),
    "zero_dim": ((), "float32", (3,), 2.0), "to_int": ((4,), "int64", (4,), -2.5), "to_bool": ((4,), "bool", (4,), 2.5),
    "bool_value": ((4,), "int64", (4,), True), "nan": ((4,), "float32", (4,), NAN), "empty": ((0, 3), "float32", (3,), 1),
    "overflow!": ((4,), "float32", (4,), 1e300), "infinity_to_int!": ((4,), "int64", (4,), INF), "shape!": ((3,), "float32", (4,), 1),
    "none!": ((3,), "float32", (3,), None), "string!": ((3,), "float32", (3,), "1"),
}


@pytest.mark.parametrize("name", FILLS)
def test_masked_fill(request, name):
    shape, dtype, mask_shape, value = FILLS[name]
    size = torch.Size(shape).numel()

    def run(lib):
        x = make(lib, list(range(size)), shape, "int64", False).to(dtype_of(lib, dtype))
        mask = make(lib, [i % 3 != 1 for i in range(torch.Size(mask_shape).numel())], mask_shape, "bool", False)
        return x.masked_fill(mask, value)

    compare(request, "masked_fill." + name, {"case": repr(FILLS[name])}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("name", ["tensor", "other_dtype", "one_dim!", "int_mask!"])
def test_masked_fill_with_tensors(request, name):
    def run(lib):
        x = make(lib, [1.0, 2.0, 3.0], (3,), "float32", False)
        mask = make(lib, [1, 0, 1], (3,), "int64", False)
        shape = (1,) if name == "one_dim!" else ()
        value = make(lib, [0.1], shape, "float64" if name == "other_dtype" else "float32", False)
        return x.masked_fill(mask if name == "int_mask!" else mask == 1, value)

    compare(request, "masked_fill.value_" + name, {}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("dtype,value", [("int64", NAN), ("int64", 1e30), ("float32", 1e300), ("float32", INF), ("bool", NAN)])
def test_masked_fill_checks_the_range_of_tensors(request, dtype, value):
    def run(lib):
        x = make(lib, [1, 0], (2,), "int64", False)
        return x.to(dtype_of(lib, dtype)).masked_fill(x == 1, make(lib, [value], (), "float64", False))

    error = "!" if dtype == "int64" or value == 1e300 else ""
    compare(request, "masked_fill.range" + error, {"dtype": dtype, "value": repr(value)}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("result", ["value", "x", "fill"])
def test_mask_gradients(request, result):
    """Causal attention: every position only sees itself and the ones before it."""
    def run(lib):
        x = make(lib, [value + 0.1 for value in numbers((2, 3, 4), 1)], (2, 3, 4), "float64")
        fill = make(lib, [-2.0], (), "float64")
        mask = lib.tril(lib.ones(3, 3)) == 0
        scores = (x @ x.transpose(-2, -1)).masked_fill(mask, fill)
        out = scores.masked_fill(mask, -INF).softmax(-1) @ x + x.tril() + x.triu(1) + scores.sum()
        if result == "value":
            return out.detach()
        (out * out).sum().backward()
        return x.grad if result == "x" else fill.grad

    compare(request, "masks.attention", {"result": result}, lambda: run(torch), lambda: run(rustorch), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("size", [(2, 3), ((2, 0),), ((),), (3,)], ids=str)
@pytest.mark.parametrize("name", ["zeros", "ones"])
def test_zeros_and_ones(request, name, size):
    compare(request, name, {"size": size}, lambda: getattr(torch, name)(*size, dtype=torch.int64),
            lambda: getattr(rustorch, name)(*size, dtype="int64"))


def test_errors():
    x = {lib: make(lib, [1.0] * 4, (2, 2), "float32", False) for lib in (torch, rustorch)}
    for lib in (torch, rustorch):
        for diagonal in (1.0, True, None, "1"):
            with pytest.raises(TypeError, match="'diagonal'.* must be int, not"):
                x[lib].tril(diagonal)
        for name in ("tril", "triu"):
            with pytest.raises((RuntimeError, ValueError), match="at least 2 dimensions"):
                getattr(x[lib][0], name)()
        with pytest.raises((RuntimeError, ValueError), match="negative dimension"):
            lib.ones(2, -1)
    # PyTorch overflows here, and gives zeros.
    assert rustorch.ones(2, 2).tril(2**63 - 1).tolist() == [[1, 1], [1, 1]]
    # The matrices of an empty tensor may be too large for a mask.
    assert rustorch.zeros(0, 2**31, 2**31).tril().shape == [0, 2**31, 2**31]
