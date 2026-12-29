"""`rustorch.special`: special functions that Rust computes, and other names for functions that are also in `rustorch`."""

import math

import rustorch._native as rt
from rustorch._functions import pair, with_out, with_slopes
from rustorch._tensors import floating, in_single, submodule

SPECIAL = {}


def smooth(name, slope):
    """A function of one number, as in `_functions`."""

    def compute(input):
        x = input.detach()
        result = x._special(name)
        return with_slopes(result, (input, lambda: slope(x, result)))

    SPECIAL[name] = compute


def ratio(x, y):
    """`y / x`, and its limit 1/2 at 0."""
    return (y / x).masked_fill(x == 0, 0.5)


smooth("i0e", lambda x, y: x._special("i1e") - x.sign() * y)
smooth("i1", lambda x, y: x._special("i0") - ratio(x, y))
smooth("i1e", lambda x, y: x._special("i0e") - x.sign() * y - ratio(x, y))
smooth("erfcx", lambda x, y: 2 * x * y - 2 / math.sqrt(math.pi))
smooth("ndtr", lambda x, y: (-x * x / 2).exp() / math.sqrt(2 * math.pi))
smooth("log_ndtr", lambda x, y: math.sqrt(2 / math.pi) / (-x / math.sqrt(2))._special("erfcx"))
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
    x, q = input.detach(), other.detach()
    result = x._special_with(q, "zeta")
    return with_slopes(result, (input, "special_zeta"), (other, lambda: -x * (x + 1)._special_with(q, "zeta")))


@in_single
def xlog1py(input, other):
    """`input * log(1 + other)`, and 0 where `input` is 0."""
    input, other = pair("special_xlog1py", input, other)
    x, y = floating(input.detach()), floating(other.detach())
    result = (x * y.log1p()).masked_fill((x == 0) & (y == y), 0)
    return with_slopes(result, (input, lambda: y.log1p().masked_fill((x == 0) & (y <= -1), 0)), (other, lambda: x / (1 + y)))


@in_single
def entr(input):
    """`-input * log(input)`"""
    x = floating(input.detach())
    return with_slopes(-rt.xlogy(x, x).masked_fill(x < 0, math.inf), (input, lambda: -x.log() - 1))


def install():
    same = """digamma erf erfc erfinv exp2 expm1 i0 log1p log_softmax logit logsumexp polygamma round sinc softmax xlogy"""
    others = {"expit": "sigmoid", "gammainc": "igamma", "gammaincc": "igammac", "gammaln": "lgamma", "multigammaln": "mvlgamma", "psi": "digamma"}
    others.update((name, name) for name in same.split())
    names = {**SPECIAL, "zeta": zeta, "xlog1py": xlog1py, "entr": entr}
    for name, function in names.items():
        function.__name__ = name
    submodule("special", **{name: with_out(function) for name, function in names.items()}, **{name: getattr(rt, other) for name, other in others.items()})
