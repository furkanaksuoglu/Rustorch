"""Official PyTorch 2.9.1 comparisons for views: results that share memory with their source.

Each write case changes a view, or the source of a view, and compares the source and the
view, including strides.

Not compared: overlapping writes that PyTorch does not detect (`x -= x[:, :1]`), where it reads
values it has already overwritten; Rustorch reads everything first. Also strides of math on noncontiguous tensors. PyTorch often keeps the memory order
of the input (`-x.t()`), as do `clone()` and `to()`; Rustorch results are always contiguous.
"""

import operator

import pytest
import rustorch
import torch

from test_index_assign_parity import compare

ALL = slice(None)


def cube(library):
    """0..23 in shape (2, 3, 4)."""
    values = [float(v) for v in range(24)]
    return torch.tensor(values).reshape(2, 3, 4) if library is torch else rustorch.Tensor(values, [2, 3, 4])


VIEWS = {
    "row": lambda x: x[1], "column": lambda x: x[:, 1], "last": lambda x: x[..., -1], "chained": lambda x: x[1][2],
    "step": lambda x: x[:, ::2, 1::2], "nested_slice": lambda x: x[1:][:, 1:][..., 1:3], "none": lambda x: x[:, None, 1],
    "element": lambda x: x[1, 2, 3], "all": lambda x: x[...], "empty": lambda x: x[2:],
    "transpose": lambda x: x.transpose(0, 2), "permute": lambda x: x.permute(2, 0, 1), "t": lambda x: x[0].t(),
    "T": lambda x: x[1].T, "transpose_slice": lambda x: x.transpose(0, 1)[1:, :, ::3],
    "reshape": lambda x: x.reshape(6, 4), "view": lambda x: x.view(-1), "flatten": lambda x: x.flatten(1),
    "flatten_one": lambda x: x.flatten(1, 1), "unsqueeze": lambda x: x.unsqueeze(1), "squeeze": lambda x: x[:1].squeeze(),
    "squeeze_dim": lambda x: x[:, 1:2].squeeze(1), "view_step": lambda x: x[:, :, ::2].view(6, 2),
    "view_split": lambda x: x.transpose(0, 2).view(2, 2, 3, 2), "reshape_shares": lambda x: x[:, 1].reshape(2, 2, 2),
    "reshape_copies": lambda x: x.transpose(0, 1).reshape(-1), "contiguous_shares": lambda x: x[1].contiguous(),
    "contiguous_copies": lambda x: x[:, 1].contiguous(), "clone": lambda x: x[1].clone(),
    "same_dtype": lambda x: x.to(x.dtype), "list_copies": lambda x: x[[0, 1]], "zero_stride_view": lambda x: x[:, :1, :1],
}


def set_all(view):
    view[...] = -1


def add_in_place(view):
    operator.iadd(view, 100)


def multiply_by_itself(view):
    operator.imul(view, view)


WRITES = {"set": set_all, "iadd": add_in_place, "imul_self": multiply_by_itself}


@pytest.mark.parametrize("result", ["source", "view"])
@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize("name", VIEWS)
def test_write_through_view(request, name, write, result):
    def run(library):
        source = cube(library)
        view = VIEWS[name](source)
        WRITES[write](view)
        return source if result == "source" else view

    compare(request, f"view.{name}.{write}", {"view": name}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("name", VIEWS)
def test_write_to_source(request, name):
    def run(library):
        source = cube(library)
        view = VIEWS[name](source)
        source += 100
        source[1, 1:] = 7
        return view

    compare(request, f"view.{name}.source", {"view": name}, lambda: run(torch), lambda: run(rustorch))


MATH = {
    "neg": lambda x, lib: -x, "add": lambda x, lib: x + x[:1], "sum": lambda x, lib: x.sum(),
    "sum_dim": lambda x, lib: x.sum(0), "compare": lambda x, lib: x > 5, "matmul": lambda x, lib: x @ x.t(),
    "cat": lambda x, lib: lib.cat([x, x], 0), "where": lambda x, lib: lib.where(x > 5, x, x[:1]),
    "mask": lambda x, lib: x[x > 5], "list": lambda x, lib: x[[1, 0]], "to": lambda x, lib: x.to(lib.float64 if lib is torch else "float64"),
}
INPUTS = {"t": lambda x: x[1].t(), "column": lambda x: x[:, 1], "step": lambda x: x[1][:, ::2], "offset": lambda x: x[1][1:]}


@pytest.mark.parametrize("source", INPUTS)
@pytest.mark.parametrize("operation", MATH)
def test_math_on_views(request, operation, source):
    def run(library):
        return MATH[operation](INPUTS[source](cube(library)), library)

    compare(request, f"view.math.{operation}", {"input": source},
            lambda: run(torch).clone(memory_format=torch.contiguous_format), lambda: run(rustorch))


def assign(x, key, value):
    x[key] = value
    return x


# Writing to a tensor while reading an overlapping one. "!" cases raise in PyTorch.
OVERLAPS = {
    "shifted!": lambda x: assign(x.view(-1), slice(1, None), x.view(-1)[:-1]),
    "shifted_iadd!": lambda x: operator.iadd(x.view(-1)[1:], x.view(-1)[:-1]),
    "transposed!": lambda x: assign(x.view(-1)[:9].view(3, 3), ALL, x.view(-1)[:9].view(3, 3).t()),
    "transposed_iadd!": lambda x: operator.iadd(x.view(-1)[:9].view(3, 3), x.view(-1)[:9].view(3, 3).t()),
    "same": lambda x: assign(x, ALL, x), "same_iadd": lambda x: operator.iadd(x, x),
    # The value's size-1 strides decide whether both sides are the same view.
    "size_one_same": lambda x: assign(x[0, 0, :2].view(1, 2, 1).unsqueeze(3), ALL, x[0, 0, :2].view(1, 2, 1).permute(1, 0, 2)),
    "size_one_differs!": lambda x: assign(x[0, 0].view(2, 2, 1).permute(0, 2, 1), ALL,
                                          x[0, 0].view(2, 2, 1).unsqueeze(3).permute(2, 0, 3, 1)),
    "separate": lambda x: assign(x, 0, x[1]), "separate_iadd": lambda x: operator.iadd(x[0], x[1]),
    "one_element": lambda x: assign(x, ALL, x[1, 1, 1]), "cloned": lambda x: assign(x.view(-1), slice(1, None), x.view(-1)[:-1].clone()),
}


@pytest.mark.parametrize("name", OVERLAPS)
def test_overlapping_writes(request, name):
    def candidate():
        source = cube(rustorch)
        try:
            return OVERLAPS[name](source)
        except Exception:
            assert source._values == cube(rustorch)._values, "a failed write must change nothing"
            raise

    compare(request, f"overlap.{name}", {"case": name}, lambda: OVERLAPS[name](cube(torch)), candidate)


def test_overlaps_that_torch_does_not_detect_read_before_writing():
    x = rustorch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    x -= x[:, :1]
    assert x._values == [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]  # PyTorch: [0, 2, 3, 0, 5, 6]


@pytest.mark.parametrize("name", ["step", "transpose"])
def test_incompatible_view(request, name):
    compare(request, f"view.incompatible.{name}!", {"view": name},
            lambda: VIEWS[name](cube(torch)).view(-1), lambda: VIEWS[name](cube(rustorch)).view(-1))


@pytest.mark.parametrize("name", VIEWS)
def test_is_contiguous(name):
    assert VIEWS[name](cube(rustorch)).is_contiguous() == VIEWS[name](cube(torch)).is_contiguous()


def test_views_outlive_their_source():
    row = cube(rustorch)[1]
    assert row._values == [float(v) for v in range(12, 24)]
