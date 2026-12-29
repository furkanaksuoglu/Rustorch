"""`rustorch.special`: special functions that Rust computes, and other names for functions that are also in `rustorch`."""

import math

import rustorch._native as rt
from rustorch._functions import pair, with_out, with_slopes
from rustorch._tensors import floating, in_single, submodule

SPECIAL = {}


def smooth(name, slope):
    """A function of one number, as in `_functions`."""

    def compute(input):
        return with_slopes(f"special_{name}", compute, input.detach()._special(name), [input], lambda y, x: [lambda: slope(x, y)])

    SPECIAL[name] = compute


def ratio(x, y):
    """`y / x`, and its limit 1/2 at 0."""
    # Not divided by 0, where the derivative of this would be nan.
    return (y / x.masked_fill(x == 0, 1)).masked_fill(x == 0, 0.5)


smooth("i0e", lambda x, y: SPECIAL["i1e"](x) - x.sign() * y)
smooth("i1", lambda x, y: x.i0() - ratio(x, y))
smooth("i1e", lambda x, y: SPECIAL["i0e"](x) - x.sign() * y - ratio(x, y))
smooth("erfcx", lambda x, y: 2 * x * y - 2 / math.sqrt(math.pi))
smooth("ndtr", lambda x, y: (-x * x / 2).exp() / math.sqrt(2 * math.pi))
smooth("log_ndtr", lambda x, y: math.sqrt(2 / math.pi) / SPECIAL["erfcx"](-x / math.sqrt(2)))
smooth("ndtri", lambda x, y: math.sqrt(2 * math.pi) * (y * y / 2).exp())


def constant(name, function):
    """A function whose result has no gradient, as in PyTorch."""

    def compute(input):
        return input.detach()._special(function)

    SPECIAL[name] = compute if name not in CALLED_X else lambda x: compute(x)


CALLED_X = {"airy_ai", "spherical_bessel_j0", "scaled_modified_bessel_k0", "scaled_modified_bessel_k1"}


WITHOUT_SLOPE = """airy_ai bessel_j0 bessel_j1 bessel_y0 bessel_y1 modified_bessel_k0 modified_bessel_k1 scaled_modified_bessel_k0
scaled_modified_bessel_k1 spherical_bessel_j0"""
for name in WITHOUT_SLOPE.split():
    constant(name, name)
constant("modified_bessel_i0", "i0")
constant("modified_bessel_i1", "i1")


def polynomial(name):
    def compute(x, n):
        x, n = pair(name, x, n)
        return x.detach()._special_with(n.detach(), name)

    SPECIAL[name] = compute


POLYNOMIALS = """chebyshev_polynomial_t chebyshev_polynomial_u chebyshev_polynomial_v chebyshev_polynomial_w shifted_chebyshev_polynomial_t
shifted_chebyshev_polynomial_u shifted_chebyshev_polynomial_v shifted_chebyshev_polynomial_w hermite_polynomial_h hermite_polynomial_he
laguerre_polynomial_l legendre_polynomial_p"""
for name in POLYNOMIALS.split():
    polynomial(name)


def zeta(input, other):
    input, other = pair("special_zeta", input, other)
    result = input.detach()._special_with(other.detach(), "zeta")
    return with_slopes("special_zeta", zeta, result, [input, other], lambda y, x, q: ("special_zeta", lambda: -x * zeta(x + 1, q)))


@in_single
def xlog1py(input, other):
    """`input * log(1 + other)`, and 0 where `input` is 0."""
    input, other = pair("special_xlog1py", input, other)
    x, y = floating(input.detach()), floating(other.detach())
    result = (x * y.log1p()).masked_fill((x == 0) & (y == y), 0)

    def slopes(_, x, y):
        return lambda: y.log1p().masked_fill((x == 0) & (y <= -1), 0), lambda: x / (1 + y)

    return with_slopes("special_xlog1py", xlog1py, result, [input, other], slopes)


@in_single
def entr(input):
    """`-input * log(input)`"""
    x = floating(input.detach())
    return with_slopes("special_entr", entr, -rt.xlogy(x, x).masked_fill(x < 0, math.inf), [input], lambda y, x: [lambda: -x.log() - 1])


def install():
    same = """digamma erf erfc erfinv exp2 expm1 i0 log1p log_softmax logit logsumexp polygamma round sinc softmax xlogy"""
    others = {"expit": "sigmoid", "gammainc": "igamma", "gammaincc": "igammac", "gammaln": "lgamma", "multigammaln": "mvlgamma", "psi": "digamma"}
    others.update((name, name) for name in same.split())
    names = {**SPECIAL, "zeta": zeta, "xlog1py": xlog1py, "entr": entr}
    for name, function in names.items():
        function.__name__ = name
    submodule("special", **{name: with_out(function) for name, function in names.items()}, **{name: getattr(rt, other) for name, other in others.items()})
