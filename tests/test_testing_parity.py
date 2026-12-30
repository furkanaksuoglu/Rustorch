"""`rustorch.testing` and the hooks for all modules, compared with PyTorch."""

import warnings

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
T = lambda lib, values, dtype=None: lib.tensor(values, dtype=None if dtype is None else getattr(lib, dtype))  # noqa: E731
CASES = {
    "equal": lambda lib: (T(lib, [1.0, 2.0]), T(lib, [1.0, 2.0])),
    "close": lambda lib: (T(lib, [1.0, 2.0]), T(lib, [1.0, 2.000001])),
    "far": lambda lib: (T(lib, [1.0, 2.0]), T(lib, [1.0, 2.5])),
    "matrix": lambda lib: (T(lib, [[1.0, 2.0], [3.0, 4.0]]), T(lib, [[1.0, 2.0], [3.5, 8.0]])),
    "shapes": lambda lib: (T(lib, [1.0, 2.0]), T(lib, [1.0, 2.0, 3.0])),
    "dtypes": lambda lib: (T(lib, [1.0]), T(lib, [1.0], "float64")),
    "whole numbers": lambda lib: (T(lib, [1, 2]), T(lib, [1, 3])),
    "truths": lambda lib: (T(lib, [True, False]), T(lib, [True, True])),
    "complex": lambda lib: (T(lib, [1 + 1j]), T(lib, [1 + 2j])),
    "numbers": lambda lib: (1.0, 1.1),
    "same numbers": lambda lib: (3, 3),
    "lists": lambda lib: ([1.0, 2.0], [1.0, 3.0]),
    "long lists": lambda lib: ([1], [1, 2]),
    "names": lambda lib: ({"a": T(lib, [1.0]), "b": 2}, {"a": T(lib, [1.0]), "b": 3}),
    "other names": lambda lib: ({"a": 1}, {"b": 1}),
    "arrays": lambda lib: (numpy.ones(3), numpy.ones(3) * 2),
    "nothing": lambda lib: (None, 1),
    "not a number": lambda lib: (T(lib, [float("nan")]), T(lib, [float("nan")])),
    "sparse": lambda lib: (T(lib, [[0.0, 1.0]]).to_sparse(), T(lib, [[0.0, 2.0]]).to_sparse()),
    "other places": lambda lib: (T(lib, [[0.0, 1.0]]).to_sparse(), T(lib, [[1.0, 0.0]]).to_sparse()),
    "layouts": lambda lib: (T(lib, [[0.0, 1.0]]).to_sparse(), T(lib, [[0.0, 1.0]])),
    "compressed": lambda lib: (T(lib, [[0.0, 1.0]]).to_sparse_csr(), T(lib, [[0.0, 2.0]]).to_sparse_csr()),
}
OPTIONS = ({}, {"rtol": 0.5, "atol": 1.0}, {"equal_nan": True, "check_dtype": False}, {"check_layout": False}, {"msg": "a message"}, {"rtol": 0, "atol": 0, "msg": lambda text: "changed: " + text})


@pytest.mark.parametrize("name", CASES)
def test_assert_close(name):
    for options in OPTIONS:
        texts = []
        for lib in LIBRARIES:
            try:
                texts.append(lib.testing.assert_close(*CASES[name](lib), **options))
            except AssertionError as error:
                texts.append(str(error).replace("rustorch.", "torch."))
        assert texts[0] == texts[1]


def test_wrong_options():
    for lib in LIBRARIES:
        with pytest.raises(ValueError):
            lib.testing.assert_close(1.0, 1.0, rtol=0.1)
        with pytest.raises(TypeError):
            lib.testing.assert_close("a", "a")


@pytest.mark.parametrize("dtype", ("float32", "float64", "bfloat16", "int64", "uint8", "int8", "bool", "complex64"))
def test_make_tensor(dtype):
    options = ({}, {"noncontiguous": True}) if dtype == "bool" else ({}, {"noncontiguous": True}, {"low": 1, "high": 5}, {"exclude_zero": True})
    for option in options:
        want, found = [], []
        for lib, kept in zip(LIBRARIES, (want, found)):
            lib.manual_seed(3)
            made = lib.testing.make_tensor((3, 5), dtype=getattr(lib, dtype), device="cpu", **option)
            wide = made if made.is_complex() else made.double()
            kept += [wide.numpy(), str(made.dtype).split(".")[-1], made.is_contiguous()]
        numpy.testing.assert_allclose(found[0], want[0], rtol=1e-6)
        assert want[1:] == found[1:]
    for lib in LIBRARIES:
        assert lib.testing.make_tensor(2, 3, dtype=lib.float32, device="cpu", requires_grad=True).requires_grad
        with pytest.raises(ValueError):
            lib.testing.make_tensor(2, dtype=lib.float32, device="cpu", low=3, high=1)


def recorded(lib):
    """What the hooks for all modules see, together with those of one module."""
    place, seen = lib.nn.modules.module, []
    lib.manual_seed(0)
    note = lambda *parts: seen.append(parts)  # noqa: E731
    named = lambda kind: lambda module, name, value: note(kind, type(module).__name__, name, None if value is None else type(value).__name__)  # noqa: E731
    handles = [
        place.register_module_parameter_registration_hook(named("parameter")),
        place.register_module_buffer_registration_hook(named("buffer")),
        place.register_module_module_registration_hook(named("module")),
    ]
    try:
        layers = lib.nn.Sequential(lib.nn.Linear(3, 4), lib.nn.BatchNorm1d(4), lib.nn.Linear(4, 2, bias=False))
        layers[0].register_forward_hook(lambda module, inputs, output: note("own hook"))
        layers[0].register_forward_pre_hook(lambda module, inputs: note("own hook before"))
        handles += [
            place.register_module_forward_pre_hook(lambda module, inputs: note("before", type(module).__name__, len(inputs))),
            place.register_module_forward_hook(lambda module, inputs, output: note("after", type(module).__name__, tuple(output.shape))),
            place.register_module_full_backward_pre_hook(lambda module, gradients: note("backward soon", type(module).__name__, len(gradients))),
            place.register_module_full_backward_hook(lambda module, inputs, outputs: note("backward", type(module).__name__, len(inputs), len(outputs))),
        ]
        layers(lib.arange(6.0).reshape(2, 3).requires_grad_()).sum().backward()
        # A hook can change the result.
        handles.append(place.register_module_forward_hook(lambda module, inputs, output: output * 0 + 7))
        note(layers(lib.ones(2, 3)).tolist())
    finally:
        for handle in handles:
            handle.remove()
    count = len(seen)
    layers[2](lib.ones(1, 4))
    assert len(seen) == count
    return seen


def test_hooks_for_all_modules():
    want, found = map(recorded, LIBRARIES)
    assert want == found
    assert len(want) > 30


def test_hooks_that_always_run():
    for lib in LIBRARIES:
        place, seen = lib.nn.modules.module, []

        def broken(module, inputs, output):
            seen.append(output)
            raise ZeroDivisionError("in the hook")

        layer = lib.nn.Linear(3, 4)
        handle = place.register_module_forward_hook(broken, always_call=True)
        try:
            with warnings.catch_warnings(record=True) as shown:
                warnings.simplefilter("always")
                # The error of the module is the one that counts.
                with pytest.raises((RuntimeError, ValueError)) as error:
                    layer(lib.ones(2, 7))
        finally:
            handle.remove()
        assert seen == [None] and "in the hook" not in str(error.value) and "in the hook" in str(shown[-1].message)
