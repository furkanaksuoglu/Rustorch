"""`rustorch.special`, compared with official PyTorch, and with exact values where PyTorch 2.9.1 only knows a few digits."""

import math

import numpy as np
import pytest
import torch

import rustorch

X = [-3.2, -1.1, -0.4, 0.3, 0.9, 1.7, 4.6]
POSITIVE = [0.05, 0.4, 0.9, 1.7, 4.6, 11.0]
SHARES = [0.01, 0.2, 0.5, 0.77, 0.99]
ONE = {
    **dict.fromkeys(("i0", "i0e", "i1", "i1e", "erf", "erfc", "erfcx", "ndtr", "log_ndtr", "expit", "expm1", "exp2", "sinc", "softmax", "log_softmax", "round"), X),
    **dict.fromkeys(("gammaln", "digamma", "psi", "log1p", "entr"), POSITIVE), **dict.fromkeys(("ndtri", "logit", "erfinv"), SHARES),
}
WITHOUT_GRADIENT = {"modified_bessel_i0": X, "modified_bessel_i1": X, **dict.fromkeys(
    ("modified_bessel_k0", "modified_bessel_k1", "scaled_modified_bessel_k0", "scaled_modified_bessel_k1", "spherical_bessel_j0"), POSITIVE)}
POLYNOMIALS = [
    *(f"{shifted}chebyshev_polynomial_{kind}" for shifted in ("", "shifted_") for kind in "tuvw"), "hermite_polynomial_h", "hermite_polynomial_he", "laguerre_polynomial_l",
    "legendre_polynomial_p",
]
# From series with 60 digits. PyTorch is up to 3e-4 away from some of these.
EXACT = {
    "bessel_j0": {0.3: 0.9776262465382961, 2.4: 0.002507683297243859, 7.0: 0.3000792705195556, 25.0: 0.09626678327595811},
    "bessel_j1": {0.3: 0.148318816273104, 3.8: 0.0128210029267317, 12.3: -0.1942588480405914, 25.0: -0.1253502495802899},
    "bessel_y0": {0.01: -3.005455637083646, 0.9: 0.005628306635205559, 7.075: -0.003318918020901854, 25.0: -0.12724943226800614},
    "bessel_y1": {0.01: -63.67859628206065, 2.2: 0.0014877892897633682, 12.3: -0.11894840329926616, 25.0: -0.09882996478323741},
    "airy_ai": {-20.0: -0.1764061270779847, -5.0: 0.35076100902411433, -2.325: 0.009190444473031674, 0.5: 0.23169360648083348, 2.0: 0.03492413042327438, 9.0: 2.47116843087249e-09},
}


def test_all_names_of_pytorch():
    assert [name for name in torch.special.__all__ if not hasattr(rustorch.special, name)] == []


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", [*ONE, *WITHOUT_GRADIENT])
def test_values_and_gradients(name, dtype):
    results = []
    for lib in (torch, rustorch):
        x = lib.tensor({**ONE, **WITHOUT_GRADIENT}[name], dtype=getattr(lib, dtype), requires_grad=True)
        y = getattr(lib.special, name)(x, *([0] if "softmax" in name else []))
        assert y.requires_grad == (name in ONE)
        if y.requires_grad:
            (y * y).sum().backward()
        results.append((y.detach().numpy(), x.grad.numpy() if y.requires_grad else np.zeros(1)))
    for expected, actual in zip(*results):
        assert expected.dtype == actual.dtype
        tolerance = 1e-4 if dtype == "float32" else 1e-8 if name in ("digamma", "psi") else 1e-10  # PyTorch's trigamma has fewer digits.
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("name", ["zeta", "xlog1py", "xlogy", "gammainc", "gammaincc"])
def test_functions_of_two_numbers(name):
    results = []
    for lib in (torch, rustorch):
        x, y = lib.tensor([1.5, 2.0, 7.5], dtype=lib.float64), lib.tensor([[0.4], [3.0]], dtype=lib.float64, requires_grad=name.startswith(("x", "g")))
        z = getattr(lib.special, name)(x, y)
        if y.requires_grad:
            z.sum().backward()
        results.append((z.detach().numpy(), y.grad.numpy() if y.requires_grad else np.zeros(1)))
    for expected, actual in zip(*results):
        np.testing.assert_allclose(actual, expected, rtol=1e-11)


@pytest.mark.parametrize("name", POLYNOMIALS)
def test_polynomials(name):
    x, n = np.array([[-1.3], [-1.0], [-0.4], [0.2], [1.0], [1.8]]), np.array([-1.0, 0.0, 1.0, 2.0, 5.0, 9.0])
    expected, actual = (getattr(lib.special, name)(lib.tensor(x), lib.tensor(n)).numpy() for lib in (torch, rustorch))
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(getattr(rustorch.special, name)(rustorch.tensor(x), 5).numpy(), expected[:, 4:5], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("name", [name for name in POLYNOMIALS if "chebyshev" in name])
def test_large_degrees(name):
    """From degree 100 on, a formula replaces the steps. One by one, the last one here would take hours."""
    x = np.array([-1.0, -0.9, -0.5, 0.3, 0.77, 1.0, 1.001])
    x = (x + 1) / 2 if "shifted" in name else x
    for degree in (99.0, 100.0, 101.0, 2500.0):
        expected, actual = (getattr(lib.special, name)(lib.tensor(x), degree).numpy() for lib in (torch, rustorch))
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    assert abs(getattr(rustorch.special, name)(rustorch.tensor(0.6), 1e12).item()) < 10


@pytest.mark.parametrize("name", EXACT)
def test_exact_values(name):
    x = rustorch.tensor(list(EXACT[name]), dtype=rustorch.float64)
    limit = 2e-14 if name == "bessel_y0" else 1e-15  # Next to a zero, `y0` of the Windows math library is 6e-15 away.
    np.testing.assert_allclose(getattr(rustorch.special, name)(x).numpy(), list(EXACT[name].values()), rtol=1e-12, atol=limit)


def test_unusual_degrees():
    special = rustorch.special
    x = rustorch.tensor([0.5], dtype=rustorch.float64)
    np.testing.assert_allclose([special.legendre_polynomial_p(x, n).item() for n in (-0.4, 2.9)], [1, -0.125])  # Cut to 0 and 2, as in PyTorch.
    for n in (math.inf, math.nan):  # Not an endless loop.
        assert math.isnan(special.legendre_polynomial_p(x, n).item())
    huge = rustorch.tensor([-1001.2, 5.0], dtype=rustorch.float64)
    assert special.zeta(rustorch.tensor(1e20, dtype=rustorch.float64), huge).tolist() == [math.inf, 0]


def test_limits():
    """Without PyTorch, because such numbers can differ between systems there."""
    special, inf, nan = rustorch.special, math.inf, math.nan
    for function, values in {
        special.erfcx: {-inf: inf, inf: 0, nan: nan}, special.ndtr: {-inf: 0, inf: 1, nan: nan}, special.log_ndtr: {-inf: -inf, inf: 0, nan: nan},
        special.ndtri: {0.0: -inf, 1.0: inf, -0.1: nan, 1.1: nan, nan: nan}, special.i0e: {inf: 0, nan: nan}, special.i1e: {inf: 0, nan: nan},
        special.modified_bessel_k0: {0.0: inf, -1.0: nan, inf: 0, nan: nan}, special.bessel_y0: {0.0: -inf, -1.0: nan}, special.spherical_bessel_j0: {0.0: 1, inf: 0},
        special.entr: {-1.0: -inf, 0.0: 0, nan: nan}, special.airy_ai: {nan: nan},
    }.items():
        np.testing.assert_array_equal(function(rustorch.tensor(list(values), dtype=rustorch.float64)).numpy(), list(values.values()), err_msg=function.__name__)


def test_names_of_arguments():
    x = rustorch.tensor([0.5])
    for name in ("airy_ai", "spherical_bessel_j0", "scaled_modified_bessel_k0", "scaled_modified_bessel_k1"):
        assert getattr(rustorch.special, name)(x=x).item() == getattr(rustorch.special, name)(x).item()
    assert rustorch.special.bessel_j0(input=x).item() == rustorch.special.bessel_j0(x).item()


def test_missing_derivatives():
    for lib in (torch, rustorch):
        a, one = lib.tensor(0.5, requires_grad=True), lib.tensor(1.0)
        with pytest.raises(NotImplementedError, match="igamma: input"):
            lib.special.gammainc(a, one).backward()
        with pytest.raises(NotImplementedError, match="igamma: input"):
            lib.autograd.grad(lib.special.gammainc(a, one), [a])


def test_softplus_of_negative_numbers():
    x = [-100.0, -30.0, -1.0, 5.0]
    expected, actual = (lib.nn.functional.softplus(lib.tensor(x, dtype=lib.float64)).numpy() for lib in (torch, rustorch))
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
