"""Numbers of NumPy work like those of Python, as in PyTorch."""

import pickle

import numpy
import pytest
import torch

import rustorch

N, F = numpy.int64(3), numpy.float32(2.5)
CASES = {
    "arange": lambda lib: lib.arange(0, N, numpy.float64(0.5)), "zeros": lambda lib: lib.zeros(N, N), "full": lambda lib: lib.full((2,), F),
    "times": lambda lib: lib.ones(2) * F, "times from the left": lambda lib: F * lib.ones(2), "compared": lambda lib: lib.ones(2) < F, "power": lambda lib: lib.full((2,), 2.0) ** F,
    "reshape": lambda lib: lib.arange(9).reshape(N, -1), "sum": lambda lib: lib.ones(2, 4).sum(numpy.int64(1)), "clamp": lambda lib: lib.arange(5.0).clamp(max=F),
    "fill_": lambda lib: lib.ones(2).fill_(F), "where": lambda lib: lib.where(lib.arange(3) > 1, F, 0.0), "chunk": lambda lib: lib.arange(9).chunk(N)[1],
    "roll": lambda lib: lib.arange(5).roll(N), "quantile": lambda lib: lib.arange(5.0).quantile(numpy.float32(0.5)),
    "longdouble": lambda lib: lib.ones(2) * numpy.longdouble(2),
    "index_fill": lambda lib: lib.zeros(4).index_fill(0, lib.tensor([1]), F), "scatter_": lambda lib: lib.zeros(4).scatter_(0, lib.tensor([1]), F), "pad": lambda lib: lib.nn.functional.pad(lib.ones(2), (1, 1), value=F),
    "full_like": lambda lib: lib.full_like(lib.ones(2), F), "new_full": lambda lib: lib.ones(2).new_full((2,), F),
    "norm": lambda lib: lib.arange(5.0, dtype=lib.float64).norm(F), "fft2": lambda lib: lib.fft.fft2(lib.ones(3, 4), dim=(numpy.int64(0), N - 2)).abs(),
    "softmax": lambda lib: lib.arange(4.0).reshape(2, 2).softmax(numpy.int64(-1)), "eye": lambda lib: lib.eye(N), "conv": lambda lib: lib.ones(1) * lib.nn.Conv2d(N, N, N).weight.ndim,
    "max_pool1d": lambda lib: lib.nn.functional.max_pool1d(lib.arange(9.0).reshape(1, 1, 9), N), "unique": lambda lib: lib.tensor([[1, 1], [1, 1]]).unique(dim=numpy.int64(0)),
}


@pytest.mark.parametrize("name", CASES)
def test_numbers_of_numpy(name):
    want, found = CASES[name](torch), CASES[name](rustorch)
    assert str(found.dtype) == str(want.dtype).removeprefix("torch.")
    numpy.testing.assert_allclose(found.numpy(), want.numpy(), rtol=1e-6)


def test_dates_are_not_numbers():
    for value in (numpy.timedelta64(3, "ns"), numpy.datetime64(5, "ns")):
        with pytest.raises(TypeError):
            rustorch.ones(2) + value


def test_functions_are_pickled_by_name():
    for function in (rustorch.Tensor.norm, rustorch.Tensor.roll, rustorch.linalg.norm, rustorch.roll, rustorch.nn.functional.cross_entropy):
        assert pickle.loads(pickle.dumps(function)) is function


@pytest.mark.parametrize("dim", [numpy.bool_(True), numpy.float64(1.0), numpy.array([1])])
def test_only_whole_numbers_are_dimensions(dim):
    for lib in (torch, rustorch):
        with pytest.raises(TypeError):
            lib.ones(2, 3).softmax(dim)
