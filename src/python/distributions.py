"""`rustorch.distributions`: random numbers of many kinds, with their probabilities. Constraints and transforms are in `_transforms`."""

import itertools
import math
import warnings

import rustorch._native as rt
from rustorch import _transforms
from rustorch._operations import broadcast_shapes, tracked
from rustorch._tensors import Size, Tensor, enable_grad, no_grad, submodule, tensor
from rustorch._transforms import (
    CONSTRAINTS, AbsTransform, AffineTransform, ComposeTransform, ExpTransform, PowerTransform, SigmoidTransform, StickBreakingTransform, Transform,
    broadcast_all, clamp_probs, clamp_tiny, is_dependent, lazy_property, logits_to_probs, probs_to_logits, softplus, standard_normal, sum_rightmost, widened,
)

EULER = 0.57721566490153286060  # Euler's constant
real, positive, nonnegative, unit_interval, simplex = (CONSTRAINTS[name] for name in ("real", "positive", "nonnegative", "unit_interval", "simplex"))
boolean, nonnegative_integer, one_hot, real_vector = (CONSTRAINTS[name] for name in ("boolean", "nonnegative_integer", "one_hot", "real_vector"))
dependent, dependent_property, interval, independent = (CONSTRAINTS[name] for name in ("dependent", "dependent_property", "interval", "independent"))
greater_than, greater_than_eq, less_than = CONSTRAINTS["greater_than"], CONSTRAINTS["greater_than_eq"], CONSTRAINTS["less_than"]


def shown(value):
    """A number, or the shape of several ones."""
    return value.item() if value.numel() == 1 and not value.ndim else value if value.numel() == 1 else value.shape


def where(condition, value, other):
    """`value`, and `other` where the condition is false."""
    return value.masked_fill(~condition, other)


def normal_cdf(x):
    return 0.5 * (1 + (x / math.sqrt(2)).erf())


# The base of all


class Distribution:
    """`batch_shape` counts independent distributions, `event_shape` is the shape of one sample."""

    has_rsample = has_enumerate_support = False
    _validate_args = __debug__

    @staticmethod
    def set_default_validate_args(value):
        if value not in (True, False):
            raise ValueError
        Distribution._validate_args = value

    def __init__(self, batch_shape=(), event_shape=(), validate_args=None):
        self._batch_shape, self._event_shape = Size(batch_shape), Size(event_shape)
        if validate_args is not None:
            self._validate_args = validate_args
        if self._validate_args:
            self.check_parameters()
        super().__init__()

    def check_parameters(self):
        try:
            constraints = self.arg_constraints
        except NotImplementedError:
            constraints = {}
            warnings.warn(f"{type(self)} does not define `arg_constraints`. Please set `arg_constraints = {{}}` or initialize the distribution with `validate_args=False` to turn off validation.")
        for name, constraint in constraints.items():
            if is_dependent(constraint) or name not in vars(self) and isinstance(getattr(type(self), name, None), lazy_property):
                continue
            value = getattr(self, name)
            if not bool(constraint.check(value).all()):
                raise ValueError(
                    f"Expected parameter {name} ({type(value).__name__} of shape {tuple(value.shape)}) of distribution {self!r} "
                    f"to satisfy the constraint {constraint!r}, but found invalid values:\n{shown(value) if not value.ndim else value}"
                )

    def expand(self, batch_shape, _instance=None):
        """The same with a larger batch: all parameters are expanded, and the distributions inside."""
        new = self._get_checked_instance(Distribution, _instance)
        batch_shape, old = Size(batch_shape), len(self._batch_shape)
        for name, value in vars(self).items():
            if isinstance(value, Tensor):
                value = value.expand((*batch_shape, *value.shape[old:]))
            elif isinstance(value, Distribution):
                value = value.expand((*batch_shape, *value.batch_shape[old:]))
            setattr(new, name, value)
        new._batch_shape = batch_shape
        return new

    def _get_checked_instance(self, cls, _instance=None):
        """An empty object of the same class. A subclass that is not from here and has its own way to be created needs its own `expand`."""
        own = type(self)
        known = next(base for base in own.__mro__ if base.__module__ == __name__)
        if _instance is None and own.__init__ is not known.__init__ and own.expand is known.expand:
            raise NotImplementedError(f"Subclass {own.__name__} of {known.__name__} that defines a custom __init__ method must also define a custom .expand() method.")
        return own.__new__(own) if _instance is None else _instance

    batch_shape = property(lambda self: self._batch_shape)
    event_shape = property(lambda self: self._event_shape)

    @property
    def arg_constraints(self):
        raise NotImplementedError

    @property
    def support(self):
        raise NotImplementedError

    @property
    def mean(self):
        raise NotImplementedError

    @property
    def mode(self):
        raise NotImplementedError(f"{type(self)} does not implement mode")

    @property
    def variance(self):
        raise NotImplementedError

    stddev = property(lambda self: self.variance.sqrt())

    def sample(self, sample_shape=()):
        """Random numbers without a gradient."""
        with no_grad():
            return self.rsample(sample_shape)

    def rsample(self, sample_shape=()):
        """Random numbers whose gradient says how they change with the parameters."""
        raise NotImplementedError

    def sample_n(self, n):
        warnings.warn("`sample_n(n)` will be deprecated. Use `sample((n,))` instead.", FutureWarning, stacklevel=2)
        return self.sample(Size((n,)))

    def log_prob(self, value):
        raise NotImplementedError

    def cdf(self, value):
        """The probability of a sample that is not larger."""
        raise NotImplementedError

    def icdf(self, value):
        raise NotImplementedError

    def enumerate_support(self, expand=True):
        raise NotImplementedError

    def entropy(self):
        raise NotImplementedError

    def perplexity(self):
        return self.entropy().exp()

    def _extended_shape(self, sample_shape=()):
        return Size((*sample_shape, *self._batch_shape, *self._event_shape))

    def _validate_sample(self, value):
        if not isinstance(value, Tensor):
            raise ValueError("The value argument to log_prob must be a Tensor")
        dims = len(self._event_shape)
        if tuple(value.shape[max(value.ndim - dims, 0) :]) != tuple(self._event_shape):
            raise ValueError(f"The right-most size of value must match event_shape: {value.shape} vs {self._event_shape}.")
        expected = Size((*self._batch_shape, *self._event_shape))
        for size, other in zip(reversed(value.shape), reversed(expected)):
            if size != 1 and other != 1 and size != other:
                raise ValueError(f"Value is not broadcastable with batch_shape+event_shape: {value.shape} vs {expected}.")
        try:
            support = self.support
        except NotImplementedError:
            warnings.warn(f"{type(self)} does not define `support` to enable sample validation. Please initialize the distribution with `validate_args=False` to turn off validation.")
            return
        if not bool(support.check(value).all()):
            raise ValueError(
                f"Expected value argument ({type(value).__name__} of shape {tuple(value.shape)}) to be within the support ({support!r}) of the distribution {self!r}, "
                f"but found invalid values:\n{shown(value) if not value.ndim else value}"
            )

    def checked(self, value):
        if self._validate_args:
            self._validate_sample(value)
        return value

    def __repr__(self):
        names = [name for name in self.arg_constraints if name in vars(self)]
        return f"{type(self).__name__}({', '.join(f'{name}: {shown(getattr(self, name))}' for name in names)})"


class ExponentialFamily(Distribution):
    """Distributions whose density is `exp(<natural parameters, statistics of x> - log normalizer)`, for your own classes."""

    @property
    def _natural_params(self):
        raise NotImplementedError

    def _log_normalizer(self, *natural_params):
        raise NotImplementedError

    @property
    def _mean_carrier_measure(self):
        raise NotImplementedError

    def normalizer_slopes(self):
        """The natural parameters, the logarithm of the normalizer, and its derivatives."""
        with enable_grad():
            params = [param.detach().clone().requires_grad_() for param in self._natural_params]
            total = self._log_normalizer(*params)
            slopes = rt.autograd.grad(total.sum(), params)
        return [param.detach() for param in params], total.detach(), slopes

    def without_slope(self, result, name):
        """An error in `backward` for the parameters here, because that needs gradients of gradients, which are missing."""
        parameter = next((param for param in self._natural_params if tracked(param)), None)
        return result if parameter is None else result._without_derivative(parameter, name)

    def entropy(self):
        params, total, slopes = self.normalizer_slopes()
        parts = sum(sum_rightmost(param * slope, len(self.event_shape)) for param, slope in zip(params, slopes))
        return self.without_slope(total - self._mean_carrier_measure - parts, "ExponentialFamily.entropy")


# Numbers with a place and a size


class Normal(ExponentialFamily):
    arg_constraints = {"loc": real, "scale": positive}
    support, has_rsample, _mean_carrier_measure = real, True, 0
    mean = mode = property(lambda self: self.loc)
    stddev = property(lambda self: self.scale)
    variance = property(lambda self: self.scale**2)

    def __init__(self, loc, scale, validate_args=None):
        self.loc, self.scale = broadcast_all(loc, scale)
        super().__init__(self.loc.shape, validate_args=validate_args)

    def sample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        with no_grad():
            return rt.normal(self.loc.expand(shape), self.scale.expand(shape))

    def rsample(self, sample_shape=()):
        return self.loc + standard_normal(self._extended_shape(sample_shape), self.loc.dtype) * self.scale

    def log_prob(self, value):
        self.checked(value)
        return -((value - self.loc) ** 2) / (2 * self.scale**2) - self.scale.log() - math.log(math.sqrt(2 * math.pi))

    def cdf(self, value):
        return normal_cdf((self.checked(value) - self.loc) / self.scale)

    def icdf(self, value):
        return self.loc + self.scale * (2 * value - 1).erfinv() * math.sqrt(2)

    def entropy(self):
        return 0.5 + 0.5 * math.log(2 * math.pi) + self.scale.log()

    @property
    def _natural_params(self):
        return self.loc / self.scale**2, -0.5 / self.scale**2

    def _log_normalizer(self, x, y):
        return -0.25 * x**2 / y + 0.5 * (-math.pi / y).log()


class Cauchy(Distribution):
    arg_constraints = {"loc": real, "scale": positive}
    support, has_rsample = real, True
    mean = property(lambda self: rt.full_like(self.loc, math.nan))
    mode = property(lambda self: self.loc)
    variance = property(lambda self: rt.full_like(self.loc, math.inf))

    def __init__(self, loc, scale, validate_args=None):
        self.loc, self.scale = broadcast_all(loc, scale)
        super().__init__(self.loc.shape, validate_args=validate_args)

    def rsample(self, sample_shape=()):
        return self.loc + rt.zeros(self._extended_shape(sample_shape), dtype=self.loc.dtype).cauchy_() * self.scale

    def log_prob(self, value):
        self.checked(value)
        return -math.log(math.pi) - self.scale.log() - (((value - self.loc) / self.scale) ** 2).log1p()

    def cdf(self, value):
        return ((self.checked(value) - self.loc) / self.scale).atan() / math.pi + 0.5

    def icdf(self, value):
        return (math.pi * (value - 0.5)).tan() * self.scale + self.loc

    def entropy(self):
        return math.log(4 * math.pi) + self.scale.log()


class Laplace(Distribution):
    arg_constraints = {"loc": real, "scale": positive}
    support, has_rsample = real, True
    mean = mode = property(lambda self: self.loc)
    variance = property(lambda self: 2 * self.scale**2)
    stddev = property(lambda self: math.sqrt(2) * self.scale)

    def __init__(self, loc, scale, validate_args=None):
        self.loc, self.scale = broadcast_all(loc, scale)
        super().__init__(self.loc.shape, validate_args=validate_args)

    def rsample(self, sample_shape=()):
        u = rt.zeros(self._extended_shape(sample_shape), dtype=self.loc.dtype).uniform_(rt.finfo(self.loc.dtype).eps - 1, 1)
        return self.loc - self.scale * u.sign() * (-u.abs()).log1p()

    def log_prob(self, value):
        self.checked(value)
        return -(2 * self.scale).log() - (value - self.loc).abs() / self.scale

    def cdf(self, value):
        self.checked(value)
        return 0.5 - 0.5 * (value - self.loc).sign() * (-(value - self.loc).abs() / self.scale).expm1()

    def icdf(self, value):
        term = value - 0.5
        return self.loc - self.scale * term.sign() * (-2 * term.abs()).log1p()

    def entropy(self):
        return 1 + (2 * self.scale).log()


class Uniform(Distribution):
    has_rsample = True
    mean = property(lambda self: (self.high + self.low) / 2)
    mode = property(lambda self: math.nan * self.high)
    stddev = property(lambda self: (self.high - self.low) / math.sqrt(12))
    variance = property(lambda self: (self.high - self.low) ** 2 / 12)

    def __init__(self, low, high, validate_args=None):
        self.low, self.high = broadcast_all(low, high)
        super().__init__(self.low.shape, validate_args=validate_args)

    @property
    def arg_constraints(self):
        return {"low": less_than(self.high), "high": greater_than(self.low)}

    @dependent_property(is_discrete=False, event_dim=0)
    def support(self):
        return interval(self.low, self.high)

    def rsample(self, sample_shape=()):
        return self.low + rt.rand(self._extended_shape(sample_shape), dtype=self.low.dtype) * (self.high - self.low)

    def log_prob(self, value):
        self.checked(value)
        inside = (self.low <= value) & (self.high > value)
        return inside.to(self.low.dtype).log() - (self.high - self.low).log()

    def cdf(self, value):
        return ((self.checked(value) - self.low) / (self.high - self.low)).clamp(0, 1)

    def icdf(self, value):
        return value * (self.high - self.low) + self.low

    def entropy(self):
        return (self.high - self.low).log()


class StudentT(Distribution):
    arg_constraints = {"df": positive, "loc": real, "scale": positive}
    support, has_rsample = real, True
    mode = property(lambda self: self.loc)

    def __init__(self, df, loc=0.0, scale=1.0, validate_args=None):
        self.df, self.loc, self.scale = broadcast_all(df, loc, scale)
        self._chi2 = Chi2(self.df)
        super().__init__(self.df.shape, validate_args=validate_args)

    @property
    def mean(self):
        return where(self.df > 1, self.loc, math.nan)

    @property
    def variance(self):
        large = self.df > 2
        spread = self.scale**2 * self.df / where(large, self.df - 2, 1)
        return where(self.df > 1, where(large, spread, math.inf), math.nan)

    def rsample(self, sample_shape=()):
        x = standard_normal(self._extended_shape(sample_shape), self.df.dtype)
        return self.loc + self.scale * (x * (self._chi2.rsample(sample_shape) / self.df).rsqrt())

    def log_normalizer(self):
        return self.scale.log() + 0.5 * self.df.log() + 0.5 * math.log(math.pi) + (0.5 * self.df).lgamma() - (0.5 * (self.df + 1)).lgamma()

    def log_prob(self, value):
        y = (self.checked(value) - self.loc) / self.scale
        return -0.5 * (self.df + 1) * (y**2 / self.df).log1p() - self.log_normalizer()

    def entropy(self):
        half = 0.5 * (self.df + 1)
        return half * (half.digamma() - (0.5 * self.df).digamma()) + self.log_normalizer()


class VonMises(Distribution):
    """A normal distribution on a circle, from -pi to pi."""

    arg_constraints = {"loc": real, "concentration": positive}
    support = real
    mean = mode = property(lambda self: self.loc)

    def __init__(self, loc, concentration, validate_args=None):
        self.loc, self.concentration = broadcast_all(loc, concentration)
        super().__init__(self.loc.shape, validate_args=validate_args)

    @property
    def variance(self):
        """That of a circle: 1 minus the length of the mean direction."""
        return 1 - rt.special.i1e(self.concentration) / rt.special.i0e(self.concentration)

    def log_prob(self, value):
        self.checked(value)
        k = self.concentration
        return k * ((value - self.loc).cos() - 1) - math.log(2 * math.pi) - rt.special.i0e(k).log()

    @no_grad()
    def sample(self, sample_shape=()):
        """Best and Fisher's rejection sampling, in float64."""
        shape = self._extended_shape(sample_shape)
        loc, k = self.loc.double().expand(shape), self.concentration.double().expand(shape)
        tau = 1 + (1 + 4 * k**2).sqrt()
        rho = (tau - (2 * tau).sqrt()) / (2 * k)
        r = rt.where(k < 1e-5, 1 / k + k, (1 + rho**2) / (2 * rho))
        result, done = rt.zeros(shape, dtype="float64"), rt.zeros(shape, dtype="bool")
        while not bool(done.all()):
            u, height, side = rt.rand((3, *shape), dtype="float64").unbind()
            z = (math.pi * u).cos()
            f = (1 + r * z) / (r + z)
            c = k * (r - f)
            accepted = (c * (2 - c) - height > 0) | ((c / height).log() + 1 - c >= 0)
            result = rt.where(accepted, (side - 0.5).sign() * f.acos(), result)
            done = done | accepted
        return ((result + math.pi + loc) % (2 * math.pi) - math.pi).to(self.loc.dtype)


# Positive numbers


class Exponential(ExponentialFamily):
    arg_constraints = {"rate": positive}
    support, has_rsample, _mean_carrier_measure = nonnegative, True, 0
    mean = stddev = property(lambda self: 1 / self.rate)
    mode = property(lambda self: rt.zeros_like(self.rate))
    variance = property(lambda self: self.rate**-2)

    def __init__(self, rate, validate_args=None):
        (self.rate,) = broadcast_all(rate)
        super().__init__(self.rate.shape, validate_args=validate_args)

    def rsample(self, sample_shape=()):
        return rt.zeros(self._extended_shape(sample_shape), dtype=self.rate.dtype).exponential_() / self.rate

    def log_prob(self, value):
        return self.rate.log() - self.rate * self.checked(value)

    def cdf(self, value):
        return -(-self.rate * self.checked(value)).expm1()

    def icdf(self, value):
        return -(-value).log1p() / self.rate

    def entropy(self):
        return 1 - self.rate.log()

    @property
    def _natural_params(self):
        return (-self.rate,)

    def _log_normalizer(self, x):
        return -(-x).log()


class Gamma(ExponentialFamily):
    arg_constraints = {"concentration": positive, "rate": positive}
    support, has_rsample, _mean_carrier_measure = nonnegative, True, 0
    mean = property(lambda self: self.concentration / self.rate)
    mode = property(lambda self: ((self.concentration - 1) / self.rate).clamp(min=0))
    variance = property(lambda self: self.concentration / self.rate**2)

    def __init__(self, concentration, rate, validate_args=None):
        self.concentration, self.rate = broadcast_all(concentration, rate)
        super().__init__(self.concentration.shape, validate_args=validate_args)

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        return clamp_tiny(rt._standard_gamma(self.concentration.expand(shape)) / self.rate.expand(shape))

    def log_prob(self, value):
        value = rt.as_tensor(value, dtype=self.rate.dtype)
        self.checked(value)
        return rt.xlogy(self.concentration, self.rate) + rt.xlogy(self.concentration - 1, value) - self.rate * value - self.concentration.lgamma()

    def cdf(self, value):
        return rt.special.gammainc(self.concentration, self.rate * self.checked(value))

    def entropy(self):
        a = self.concentration
        return a - self.rate.log() + a.lgamma() + (1 - a) * a.digamma()

    @property
    def _natural_params(self):
        return self.concentration - 1, -self.rate

    def _log_normalizer(self, x, y):
        return (x + 1).lgamma() - (x + 1) * (-y).log()


class Chi2(Gamma):
    arg_constraints = {"df": positive}
    df = property(lambda self: self.concentration * 2)

    def __init__(self, df, validate_args=None):
        super().__init__(0.5 * df, 0.5, validate_args=validate_args)


class FisherSnedecor(Distribution):
    arg_constraints = {"df1": positive, "df2": positive}
    support, has_rsample = positive, True

    def __init__(self, df1, df2, validate_args=None):
        self.df1, self.df2 = broadcast_all(df1, df2)
        self._gamma1, self._gamma2 = Gamma(self.df1 * 0.5, self.df1), Gamma(self.df2 * 0.5, self.df2)
        super().__init__(self.df1.shape, validate_args=validate_args)

    @property
    def mean(self):
        return where(self.df2 > 2, self.df2 / where(self.df2 > 2, self.df2 - 2, 1), math.nan)

    @property
    def mode(self):
        return where(self.df1 > 2, (self.df1 - 2) / self.df1 * self.df2 / (self.df2 + 2), math.nan)

    @property
    def variance(self):
        large = self.df2 > 4
        n = where(large, self.df2, 5)
        return where(large, 2 * n**2 * (self.df1 + n - 2) / (self.df1 * (n - 2) ** 2 * (n - 4)), math.nan)

    def rsample(self, sample_shape=()):
        return clamp_tiny(self._gamma1.rsample(sample_shape) / clamp_tiny(self._gamma2.rsample(sample_shape)))

    def log_prob(self, value):
        self.checked(value)
        a, b, ratio = self.df1 * 0.5, self.df2 * 0.5, self.df1 / self.df2
        return (a + b).lgamma() - a.lgamma() - b.lgamma() + a * ratio.log() + (a - 1) * value.log() - (a + b) * (ratio * value).log1p()


# Shares


class Dirichlet(ExponentialFamily):
    """Positive numbers with the sum 1."""

    arg_constraints = {"concentration": independent(positive, 1)}
    support, has_rsample = simplex, True

    def __init__(self, concentration, validate_args=None):
        if concentration.ndim < 1:
            raise ValueError("`concentration` parameter must be at least one-dimensional.")
        self.concentration = concentration
        super().__init__(concentration.shape[:-1], concentration.shape[-1:], validate_args=validate_args)

    def rsample(self, sample_shape=()):
        return rt._sample_dirichlet(self.concentration.expand(self._extended_shape(sample_shape)))

    def log_prob(self, value):
        self.checked(value)
        a = self.concentration
        return rt.xlogy(a - 1, value).sum(-1) + a.sum(-1).lgamma() - a.lgamma().sum(-1)

    @property
    def mean(self):
        return self.concentration / self.concentration.sum(-1, True)

    @property
    def mode(self):
        rest = (self.concentration - 1).clamp(min=0)
        result = rest / rest.sum(-1, True)
        # Without a peak inside, all corners are infinitely likely. This is the first one.
        flat = (self.concentration < 1).all(-1, True)
        return rt.where(flat, rt.eye(self.concentration.shape[-1], dtype=result.dtype)[0], result)

    @property
    def variance(self):
        total = self.concentration.sum(-1, True)
        return self.concentration * (total - self.concentration) / (total**2 * (total + 1))

    def entropy(self):
        a, k = self.concentration, self.concentration.shape[-1]
        total = a.sum(-1)
        return a.lgamma().sum(-1) - total.lgamma() - (k - total) * total.digamma() - ((a - 1) * a.digamma()).sum(-1)

    @property
    def _natural_params(self):
        return (self.concentration,)

    def _log_normalizer(self, x):
        return x.lgamma().sum(-1) - x.sum(-1).lgamma()


class Beta(ExponentialFamily):
    arg_constraints = {"concentration1": positive, "concentration0": positive}
    support, has_rsample = unit_interval, True
    concentration1 = property(lambda self: self._dirichlet.concentration[..., 0])
    concentration0 = property(lambda self: self._dirichlet.concentration[..., 1])

    def __init__(self, concentration1, concentration0, validate_args=None):
        self._dirichlet = Dirichlet(rt.stack(broadcast_all(concentration1, concentration0), -1), validate_args=validate_args)
        super().__init__(self._dirichlet.batch_shape, validate_args=validate_args)

    @property
    def mean(self):
        return self.concentration1 / (self.concentration1 + self.concentration0)

    mode = property(lambda self: self._dirichlet.mode[..., 0])

    @property
    def variance(self):
        a, b = self.concentration1, self.concentration0
        return a * b / ((a + b) ** 2 * (a + b + 1))

    def rsample(self, sample_shape=()):
        return self._dirichlet.rsample(sample_shape)[..., 0]

    def log_prob(self, value):
        self.checked(value)
        return self._dirichlet.log_prob(rt.stack([value, 1.0 - value], -1))

    def entropy(self):
        return self._dirichlet.entropy()

    @property
    def _natural_params(self):
        return self.concentration1, self.concentration0

    def _log_normalizer(self, x, y):
        return x.lgamma() + y.lgamma() - (x + y).lgamma()


def one_of(probs, logits):
    if (probs is None) == (logits is None):
        raise ValueError("Either `probs` or `logits` must be specified, but not both.")


class ByProbability(Distribution):
    """With the parameter `probs`, or instead of it `logits`. The other one is computed when it is needed."""

    is_binary = True

    @lazy_property
    def logits(self):
        return probs_to_logits(self.probs, self.is_binary)

    @lazy_property
    def probs(self):
        return logits_to_probs(self.logits, self.is_binary)

    given = property(lambda self: self.probs if "probs" in vars(self) else self.logits)
    param_shape = property(lambda self: self.given.shape)

    def take(self, probs, logits, *others):
        """Sets the given parameter, with the shape that it shares with `others`, and returns these."""
        one_of(probs, logits)
        name = "logits" if probs is None else "probs"
        value, *others = broadcast_all(logits if probs is None else probs, *others)
        setattr(self, name, value)
        return others


class ContinuousBernoulli(ByProbability, ExponentialFamily):
    """Numbers from 0 to 1 with the density `probs ** x * (1 - probs) ** (1 - x)`, up to a factor."""

    arg_constraints = {"probs": unit_interval, "logits": real}
    support, has_rsample, _mean_carrier_measure = unit_interval, True, 0

    def __init__(self, probs=None, logits=None, lims=(0.499, 0.501), validate_args=None):
        self.take(probs, logits)
        if probs is not None:
            if validate_args and not bool(unit_interval.check(self.probs).all()):
                raise ValueError("The parameter probs has invalid values")
            self.probs = clamp_probs(self.probs)
        self._lims = lims
        super().__init__(self.param_shape, validate_args=validate_args)

    def parts(self):
        """Where the formulas do not divide by almost 0, `probs` with another number at the other places, and the distance to 1/2."""
        outside = (self.probs <= self._lims[0]) | (self.probs > self._lims[1])
        return outside, where(outside, self.probs, self._lims[0]), self.probs - 0.5

    def _cont_bern_log_norm(self):
        outside, cut, x = self.parts()
        low = cut <= 0.5
        size = rt.where(low, (-2 * where(low, cut, 0)).log1p(), (2 * where(~low, cut, 1) - 1).log())
        norm = ((-cut).log1p() - cut.log()).abs().log() - size
        return rt.where(outside, norm, math.log(2) + (4 / 3 + 104 / 45 * x**2) * x**2)

    @property
    def mean(self):
        outside, cut, x = self.parts()
        return rt.where(outside, cut / (2 * cut - 1) + 1 / ((-cut).log1p() - cut.log()), 0.5 + (1 / 3 + 16 / 45 * x**2) * x)

    @property
    def variance(self):
        outside, cut, x = self.parts()
        exact = cut * (cut - 1) / (1 - 2 * cut) ** 2 + 1 / ((-cut).log1p() - cut.log()) ** 2
        return rt.where(outside, exact, 1 / 12 - (1 / 15 - 128 / 945 * x**2) * x**2)

    def rsample(self, sample_shape=()):
        return self.icdf(rt.rand(self._extended_shape(sample_shape), dtype=self.probs.dtype))

    def log_prob(self, value):
        self.checked(value)
        logits, value = broadcast_all(self.logits, value)
        return value * logits - softplus(logits) + self._cont_bern_log_norm()

    def cdf(self, value):
        self.checked(value)
        outside, cut, _ = self.parts()
        share = (cut**value * (1 - cut) ** (1 - value) + cut - 1) / (2 * cut - 1)
        return rt.where(outside, share, value).clamp(0, 1)

    def icdf(self, value):
        outside, cut, _ = self.parts()
        other = (-cut).log1p()
        return rt.where(outside, ((-cut + value * (2 * cut - 1)).log1p() - other) / (cut.log() - other), value)

    def entropy(self):
        return -self.mean * self.logits - self._cont_bern_log_norm() - (-self.probs).log1p()

    @property
    def _natural_params(self):
        return (self.logits,)

    def _log_normalizer(self, x):
        near = (x - 0.5).abs() <= 1e-3
        x = where(~near, x, 0.499)
        return ((x.exp() - 1).abs().log() - x.abs().log())


# Whole numbers


class Bernoulli(ByProbability, ExponentialFamily):
    arg_constraints = {"probs": unit_interval, "logits": real}
    support, has_enumerate_support, _mean_carrier_measure = boolean, True, 0
    mean = property(lambda self: self.probs)
    variance = property(lambda self: self.probs * (1 - self.probs))

    def __init__(self, probs=None, logits=None, validate_args=None):
        self.take(probs, logits)
        super().__init__(self.param_shape, validate_args=validate_args)

    @property
    def mode(self):
        return (self.probs >= 0.5).to(self.probs.dtype).masked_fill(self.probs == 0.5, math.nan)

    def sample(self, sample_shape=()):
        with no_grad():
            return rt.bernoulli(self.probs.expand(self._extended_shape(sample_shape)))

    def log_prob(self, value):
        self.checked(value)
        logits, value = broadcast_all(self.logits, value)
        return -rt.nn.functional.binary_cross_entropy_with_logits(logits, value, reduction="none")

    def entropy(self):
        return rt.nn.functional.binary_cross_entropy_with_logits(self.logits, self.probs, reduction="none")

    def enumerate_support(self, expand=True):
        return every_value(self, 2, self.given.dtype, expand)

    @property
    def _natural_params(self):
        return (self.logits,)

    def _log_normalizer(self, x):
        return softplus(x)


def every_value(distribution, count, dtype, expand):
    """The numbers below `count` in a new first dimension."""
    batch = distribution.batch_shape
    values = rt.arange(count, dtype=dtype).reshape((-1, *[1] * len(batch)))
    return values.expand((-1, *batch)) if expand else values


class Geometric(ByProbability):
    """How many tries fail before the first success."""

    arg_constraints = {"probs": unit_interval, "logits": real}
    support = nonnegative_integer
    mean = property(lambda self: 1 / self.probs - 1)
    mode = property(lambda self: rt.zeros_like(self.probs))
    variance = property(lambda self: (1 / self.probs - 1) / self.probs)

    def __init__(self, probs=None, logits=None, validate_args=None):
        self.take(probs, logits)
        super().__init__(self.param_shape, validate_args=validate_args)
        if self._validate_args and probs is not None and not bool((self.probs > 0).all()):
            wrong = self.probs[~(self.probs > 0)]
            raise ValueError(
                f"Expected parameter probs (Tensor of shape {tuple(self.probs.shape)}) of distribution {self!r} to be positive but found invalid values:\n{wrong}"
            )

    def sample(self, sample_shape=()):
        with no_grad():
            u = rt.zeros(self._extended_shape(sample_shape), dtype=self.probs.dtype).uniform_(rt.finfo(self.probs.dtype).tiny, 1)
            return (u.log() / (-self.probs).log1p()).floor()

    def log_prob(self, value):
        value, probs = broadcast_all(self.checked(value), self.probs)
        # With the probability 1, no try fails.
        probs = probs.masked_fill((probs == 1) & (value == 0), 0)
        return value * (-probs).log1p() + self.probs.log()

    def entropy(self):
        return rt.nn.functional.binary_cross_entropy_with_logits(self.logits, self.probs, reduction="none") / self.probs


class Binomial(ByProbability):
    """How many of `total_count` tries succeed."""

    arg_constraints = {"total_count": nonnegative_integer, "probs": unit_interval, "logits": real}
    has_enumerate_support = True
    mean = property(lambda self: self.total_count * self.probs)
    mode = property(lambda self: ((self.total_count + 1) * self.probs).floor().clamp(max=self.total_count))
    variance = property(lambda self: self.total_count * self.probs * (1 - self.probs))

    def __init__(self, total_count=1, probs=None, logits=None, validate_args=None):
        (self.total_count,) = self.take(probs, logits, total_count)
        self.total_count = self.total_count.to(self.given.dtype)
        super().__init__(self.param_shape, validate_args=validate_args)

    @dependent_property(is_discrete=True, event_dim=0)
    def support(self):
        return CONSTRAINTS["integer_interval"](0, self.total_count)

    def sample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        with no_grad():
            return rt.binomial(self.total_count.expand(shape), self.probs.expand(shape))

    def log_prob(self, value):
        self.checked(value)
        n = self.total_count
        ways = (n + 1).lgamma() - (value + 1).lgamma() - (n - value + 1).lgamma()
        return value * self.logits - n * softplus(self.logits) + ways

    def total(self, name):
        total = int(self.total_count.max())
        if int(self.total_count.min()) != total:
            raise NotImplementedError(f"Inhomogeneous total count not supported by `{name}`.")
        return total

    def entropy(self):
        self.total("entropy")
        values = self.log_prob(self.enumerate_support(False))
        return -(values.exp() * values).sum(0)

    def enumerate_support(self, expand=True):
        return every_value(self, self.total("enumerate_support") + 1, self.given.dtype, expand)


class NegativeBinomial(ByProbability):
    """How many tries succeed before `total_count` of them fail."""

    arg_constraints = {"total_count": greater_than_eq(0), "probs": CONSTRAINTS["half_open_interval"](0.0, 1.0), "logits": real}
    support = nonnegative_integer
    mean = property(lambda self: self.total_count * self.logits.exp())
    variance = property(lambda self: self.mean / rt.sigmoid(-self.logits))

    def __init__(self, total_count, probs=None, logits=None, validate_args=None):
        (self.total_count,) = self.take(probs, logits, total_count)
        self.total_count = self.total_count.to(self.given.dtype)
        super().__init__(self.param_shape, validate_args=validate_args)

    @property
    def mode(self):
        return where(self.total_count > 1, ((self.total_count - 1) * self.logits.exp()).floor(), 0.0)

    @lazy_property
    def _gamma(self):
        return Gamma(self.total_count, (-self.logits).exp(), validate_args=False)

    def sample(self, sample_shape=()):
        with no_grad():
            return rt.poisson(self._gamma.sample(sample_shape))

    def log_prob(self, value):
        self.checked(value)
        n = self.total_count
        likely = n * rt.nn.functional.logsigmoid(-self.logits) + value * rt.nn.functional.logsigmoid(self.logits)
        ways = (n + value).lgamma() - (1.0 + value).lgamma() - n.lgamma()
        return likely + ways.masked_fill(n + value == 0, 0.0)


class Poisson(ExponentialFamily):
    arg_constraints = {"rate": nonnegative}
    support = nonnegative_integer
    mean = variance = property(lambda self: self.rate)
    mode = property(lambda self: self.rate.floor())

    def __init__(self, rate, validate_args=None):
        (self.rate,) = broadcast_all(rate)
        super().__init__(self.rate.shape, validate_args=validate_args)

    def sample(self, sample_shape=()):
        with no_grad():
            return rt.poisson(self.rate.expand(self._extended_shape(sample_shape)))

    def log_prob(self, value):
        rate, value = broadcast_all(self.rate, self.checked(value))
        return rt.xlogy(value, rate) - rate - (value + 1).lgamma()

    @property
    def _natural_params(self):
        return (self.rate.log(),)

    def _log_normalizer(self, x):
        return x.exp()


# One of several


class Categorical(ByProbability):
    """The position of one of several choices."""

    arg_constraints = {"probs": simplex, "logits": real_vector}
    has_enumerate_support, is_binary = True, False
    mean = variance = property(lambda self: rt.full(self._batch_shape, math.nan, dtype=self.probs.dtype))
    mode = property(lambda self: self.probs.argmax(-1))

    def __init__(self, probs=None, logits=None, validate_args=None):
        one_of(probs, logits)
        name, value = ("logits", logits) if probs is None else ("probs", probs)
        if value.ndim < 1:
            raise ValueError(f"`{name}` parameter must be at least one-dimensional.")
        if probs is None:
            self.logits = logits - logits.logsumexp(-1, True)
        else:
            self.probs = probs / probs.sum(-1, True)
        self._num_events = value.shape[-1]
        super().__init__(value.shape[:-1], validate_args=validate_args)

    @dependent_property(is_discrete=True, event_dim=0)
    def support(self):
        return CONSTRAINTS["integer_interval"](0, self._num_events - 1)

    def sample(self, sample_shape=()):
        with no_grad():
            chosen = rt.multinomial(self.probs.reshape(-1, self._num_events), math.prod(sample_shape), True)
        return chosen.T.reshape(self._extended_shape(sample_shape))

    def log_prob(self, value):
        value = self.checked(value).long().unsqueeze(-1)
        shape = broadcast_shapes(value.shape, (*self.logits.shape[:-1], 1))
        return self.logits.expand((*shape[:-1], self._num_events)).gather(-1, value.expand(shape)).squeeze(-1)

    def entropy(self):
        return -(self.logits.clamp(min=rt.finfo(self.logits.dtype).min) * self.probs).sum(-1)

    def enumerate_support(self, expand=True):
        return every_value(self, self._num_events, "int64", expand)


class WithCategorical(Distribution):
    """A distribution of vectors that has its probabilities in `_categorical`."""

    arg_constraints = {"probs": simplex, "logits": real_vector}
    probs = property(lambda self: self._categorical.probs)
    logits = property(lambda self: self._categorical.logits)
    param_shape = property(lambda self: self._categorical.param_shape)


class Multinomial(WithCategorical):
    """How often each choice comes up in `total_count` tries."""

    mean = property(lambda self: self.probs * self.total_count)
    variance = property(lambda self: self.total_count * self.probs * (1 - self.probs))

    def __init__(self, total_count=1, probs=None, logits=None, validate_args=None):
        if not isinstance(total_count, int):
            raise NotImplementedError("inhomogeneous total_count is not supported")
        self.total_count = total_count
        self._categorical = Categorical(probs=probs, logits=logits)
        super().__init__(self._categorical.batch_shape, self._categorical.param_shape[-1:], validate_args=validate_args)

    @dependent_property(is_discrete=True, event_dim=1)
    def support(self):
        return CONSTRAINTS["multinomial"](self.total_count)

    def sample(self, sample_shape=()):
        chosen = self._categorical.sample((self.total_count, *sample_shape)).movedim(0, -1)
        counts = rt.zeros(self._extended_shape(sample_shape), dtype="int64").scatter_add_(-1, chosen, rt.ones_like(chosen))
        return counts.to(self.probs.dtype)

    def entropy(self):
        n = tensor(self.total_count, dtype=self.probs.dtype)
        counts = Binomial(self.total_count, probs=self.probs)
        values = counts.enumerate_support()[1:]
        return n * self._categorical.entropy() - (n + 1).lgamma() + (counts.log_prob(values).exp() * (values + 1).lgamma()).sum((0, -1))

    def log_prob(self, value):
        self.checked(value)
        logits, value = broadcast_all(self.logits, value)
        logits = logits.masked_fill((value == 0) & (logits == -math.inf), 0)
        return (value.sum(-1) + 1).lgamma() - (value + 1).lgamma().sum(-1) + (logits * value).sum(-1)


class OneHotCategorical(WithCategorical):
    """A vector with a 1 at the chosen position."""

    support, has_enumerate_support = one_hot, True
    mean = property(lambda self: self.probs)
    variance = property(lambda self: self.probs * (1 - self.probs))
    mode = property(lambda self: self.vectors(self._categorical.mode))

    def __init__(self, probs=None, logits=None, validate_args=None):
        self._categorical = Categorical(probs, logits)
        super().__init__(self._categorical.batch_shape, self._categorical.param_shape[-1:], validate_args=validate_args)

    def vectors(self, positions):
        return rt.nn.functional.one_hot(positions, self._event_shape[0]).to(self._categorical.given.dtype)

    def sample(self, sample_shape=()):
        return self.vectors(self._categorical.sample(sample_shape))

    def log_prob(self, value):
        return self._categorical.log_prob(self.checked(value).max(-1)[1])

    def entropy(self):
        return self._categorical.entropy()

    def enumerate_support(self, expand=True):
        n = self._event_shape[0]
        values = rt.eye(n, dtype=self._categorical.given.dtype).reshape((n, *[1] * len(self._batch_shape), n))
        return values.expand((n, *self._batch_shape, n)) if expand else values


class OneHotCategoricalStraightThrough(OneHotCategorical):
    """Its samples have the gradient of the probabilities."""

    has_rsample = True

    def rsample(self, sample_shape=()):
        return self.sample(sample_shape) + (self.probs - self.probs.detach())

    def sample(self, sample_shape=()):
        return OneHotCategorical.sample(self, sample_shape)


# Vectors and matrices


def times_vector(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def squared_length(lower, difference):
    """The square of the length of `inverse(lower) @ difference`."""
    if lower.ndim == 2:  # One matrix for all: much faster than each vector alone.
        columns = difference.reshape(-1, difference.shape[-1]).T
        return (rt.linalg.solve_triangular(lower, columns, upper=False) ** 2).sum(0).reshape(difference.shape[:-1])
    shape = broadcast_shapes(lower.shape[:-1], difference.shape)
    solved = rt.linalg.solve_triangular(lower.expand((*shape, shape[-1])), difference.expand(shape).unsqueeze(-1), upper=False)
    return (solved.squeeze(-1) ** 2).sum(-1)


def log_diagonal(matrix):
    return matrix.diagonal(dim1=-2, dim2=-1).log().sum(-1)


def lower_from_precision(precision):
    """The Cholesky factor of the inverse."""
    flipped = rt.linalg.cholesky(precision.flip(-2, -1))
    upper = flipped.flip(-2, -1).mT
    return rt.linalg.solve_triangular(upper, rt.eye(precision.shape[-1], dtype=precision.dtype), upper=False)


class ByMatrix(Distribution):
    """With one of three matrices, of which the others follow. `_lower` is the Cholesky factor of the covariance."""

    def take(self, others, error, **matrices):
        """Sets the one given matrix, with the batch shape that it shares with `others`. Returns that shape, the matrix, and how to get `_lower`."""
        given = {name: value for name, value in matrices.items() if value is not None}
        if len(given) != 1:
            raise error("Exactly one of covariance_matrix or precision_matrix or scale_tril may be specified.")
        ((name, matrix),) = given.items()
        if matrix.ndim < 2:
            raise ValueError(f"{name} must be at least two-dimensional, with optional leading batch dimensions")
        batch = broadcast_shapes(matrix.shape[:-2], others)
        lower = {"scale_tril": lambda value: value, "covariance_matrix": rt.linalg.cholesky, "precision_matrix": lower_from_precision}[name]
        setattr(self, name, matrix.expand((*batch, -1, -1)))
        return batch, matrix, lambda: lower(matrix).expand((*batch, -1, -1))

    @lazy_property
    def scale_tril(self):
        return self._lower

    @lazy_property
    def covariance_matrix(self):
        return self._lower @ self._lower.mT

    @lazy_property
    def precision_matrix(self):
        return rt.cholesky_inverse(self._lower)


class MultivariateNormal(ByMatrix):
    arg_constraints = {
        "loc": real_vector, "covariance_matrix": CONSTRAINTS["positive_definite"], "precision_matrix": CONSTRAINTS["positive_definite"],
        "scale_tril": CONSTRAINTS["lower_cholesky"],
    }
    support, has_rsample = real_vector, True
    mean = mode = property(lambda self: self.loc)
    variance = property(lambda self: (self._lower**2).sum(-1))

    def __init__(self, loc, covariance_matrix=None, precision_matrix=None, scale_tril=None, validate_args=None):
        if loc.ndim < 1:
            raise ValueError("loc must be at least one-dimensional.")
        batch, _, lower = self.take(loc.shape[:-1], ValueError, covariance_matrix=covariance_matrix, scale_tril=scale_tril, precision_matrix=precision_matrix)
        self.loc = loc.expand((*batch, -1))
        super().__init__(batch, self.loc.shape[-1:], validate_args=validate_args)
        self._lower = lower()

    def rsample(self, sample_shape=()):
        return self.loc + times_vector(self._lower, standard_normal(self._extended_shape(sample_shape), self.loc.dtype))

    def log_prob(self, value):
        self.checked(value)
        return -0.5 * (self._event_shape[0] * math.log(2 * math.pi) + squared_length(self._lower, value - self.loc)) - log_diagonal(self._lower)

    def entropy(self):
        return 0.5 * self._event_shape[0] * (1 + math.log(2 * math.pi)) + log_diagonal(self._lower)


class LowRankMultivariateNormal(Distribution):
    """With the covariance `cov_factor @ cov_factor.T + diag(cov_diag)`, whose large matrix is not needed for samples and probabilities."""

    arg_constraints = {"loc": real_vector, "cov_factor": independent(real, 2), "cov_diag": independent(positive, 1)}
    support, has_rsample = real_vector, True
    mean = mode = property(lambda self: self.loc)

    def __init__(self, loc, cov_factor, cov_diag, validate_args=None):
        if loc.ndim < 1:
            raise ValueError("loc must be at least one-dimensional.")
        event = loc.shape[-1:]
        if cov_factor.ndim < 2:
            raise ValueError("cov_factor must be at least two-dimensional, with optional leading batch dimensions")
        if cov_factor.shape[-2:-1] != event:
            raise ValueError(f"cov_factor must be a batch of matrices with shape {event[0]} x m")
        if cov_diag.shape[-1:] != event:
            raise ValueError(f"cov_diag must be a batch of vectors with shape {event}")
        try:
            batch = broadcast_shapes(loc.shape[:-1], cov_factor.shape[:-2], cov_diag.shape[:-1])
        except RuntimeError as error:
            raise ValueError(f"Incompatible batch shapes: loc {loc.shape}, cov_factor {cov_factor.shape}, cov_diag {cov_diag.shape}") from error
        self.loc, self.cov_factor, self.cov_diag = loc.expand((*batch, -1)), cov_factor.expand((*batch, -1, -1)), cov_diag.expand((*batch, -1))
        super().__init__(batch, event, validate_args=validate_args)

    @lazy_property
    def _capacitance_tril(self):
        """The Cholesky factor of the small matrix `1 + W.T @ inverse(D) @ W`."""
        scaled = self.cov_factor.mT / self.cov_diag.unsqueeze(-2)
        return rt.linalg.cholesky(scaled @ self.cov_factor + rt.eye(self.cov_factor.shape[-1], dtype=self.loc.dtype))

    @lazy_property
    def variance(self):
        return (self.cov_factor**2).sum(-1) + self.cov_diag

    @lazy_property
    def covariance_matrix(self):
        return self.cov_factor @ self.cov_factor.mT + self.cov_diag.diag_embed()

    @lazy_property
    def scale_tril(self):
        return rt.linalg.cholesky(self.covariance_matrix)

    @lazy_property
    def precision_matrix(self):
        scaled = self.cov_factor.mT / self.cov_diag.unsqueeze(-2)
        part = rt.linalg.solve_triangular(self._capacitance_tril, scaled, upper=False)
        return (1 / self.cov_diag).diag_embed() - part.mT @ part

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        few = standard_normal((*shape[:-1], self.cov_factor.shape[-1]), self.loc.dtype)
        return self.loc + times_vector(self.cov_factor, few) + self.cov_diag.sqrt() * standard_normal(shape, self.loc.dtype)

    def half_log_determinant(self):
        return log_diagonal(self._capacitance_tril) + 0.5 * self.cov_diag.log().sum(-1)

    def log_prob(self, value):
        difference = self.checked(value) - self.loc
        scaled = difference / self.cov_diag
        length = (difference * scaled).sum(-1) - squared_length(self._capacitance_tril, times_vector(self.cov_factor.mT, scaled))
        return -0.5 * (self._event_shape[0] * math.log(2 * math.pi) + length) - self.half_log_determinant()

    def entropy(self):
        return 0.5 * self._event_shape[0] * (1 + math.log(2 * math.pi)) + self.half_log_determinant()


class Wishart(ByMatrix):
    """Matrices like `x.T @ x` for `df` rows of a normal distribution."""

    arg_constraints = {
        "covariance_matrix": CONSTRAINTS["positive_definite"], "precision_matrix": CONSTRAINTS["positive_definite"], "scale_tril": CONSTRAINTS["lower_cholesky"],
        "df": greater_than(0),
    }
    support, has_rsample = CONSTRAINTS["positive_definite"], True

    def __init__(self, df, covariance_matrix=None, precision_matrix=None, scale_tril=None, validate_args=None):
        shape = df.shape if isinstance(df, Tensor) else ()
        batch, matrix, lower = self.take(shape, AssertionError, covariance_matrix=covariance_matrix, scale_tril=scale_tril, precision_matrix=precision_matrix)
        event, dtype = matrix.shape[-2:], matrix.dtype
        df = df if isinstance(df, Tensor) else tensor(df, dtype=dtype)
        self.df = df.expand(batch)
        if bool((self.df <= event[-1] - 1).any()):
            raise ValueError(f"Value of df={shown(df)} expected to be greater than ndim - 1 = {event[-1] - 1}.")
        self.arg_constraints = {**type(self).arg_constraints, "df": greater_than(event[-1] - 1)}
        if bool((self.df < event[-1]).any()):
            warnings.warn("Low df values detected. Singular samples are highly likely to occur for ndim - 1 < df < ndim.")
        super().__init__(batch, event, validate_args=validate_args)
        self._lower = lower()
        self._dist_chi2 = Chi2(self.df.unsqueeze(-1) - rt.arange(event[-1], dtype=dtype))

    mean = property(lambda self: self.df[..., None, None] * self.covariance_matrix)

    @property
    def mode(self):
        factor = self.df - self._event_shape[-1] - 1
        return where(factor > 0, factor, math.nan)[..., None, None] * self.covariance_matrix

    @property
    def variance(self):
        diagonal = self.covariance_matrix.diagonal(dim1=-2, dim2=-1)
        return self.df[..., None, None] * (self.covariance_matrix**2 + diagonal.unsqueeze(-1) * diagonal.unsqueeze(-2))

    def rsample(self, sample_shape=(), max_try_correction=None):
        """Bartlett's method. Matrices without full rank are drawn again some times."""
        n = self._event_shape[-1]
        rows, columns = rt.tril_indices(n, n, -1)

        def draw():
            noise = self._dist_chi2.rsample(sample_shape).sqrt().diag_embed()
            if len(rows):
                noise = noise.clone()
                noise[..., rows, columns] = rt.randn((*sample_shape, *self._batch_shape, len(rows)), dtype=noise.dtype)
            factor = self._lower @ noise
            return factor @ factor.mT

        result = draw()
        for _ in range((3 if self._batch_shape else 10) if max_try_correction is None else max_try_correction):
            wrong = ~self.support.check(result.detach())
            if not bool(wrong.any()):
                break
            warnings.warn("Singular sample detected.")
            result = rt.where(wrong[..., None, None], draw(), result)
        return result

    def log_prob(self, value):
        self.checked(value)
        n, df = self._event_shape[-1], self.df
        solved = rt.cholesky_solve(value, self._lower.expand((*broadcast_shapes(value.shape[:-2], self._batch_shape), n, n)))
        return (
            -df * (0.5 * n * math.log(2) + log_diagonal(self._lower)) - rt.mvlgamma(df / 2, n)
            + 0.5 * (df - n - 1) * rt.linalg.slogdet(value).logabsdet - 0.5 * solved.diagonal(dim1=-2, dim2=-1).sum(-1)
        )

    def entropy(self):
        n, df = self._event_shape[-1], self.df
        return (
            (n + 1) * (0.5 * n * math.log(2) + log_diagonal(self._lower)) + rt.mvlgamma(df / 2, n)
            - 0.5 * (df - n - 1) * digamma_of_matrix(df / 2, n) + 0.5 * df * n
        )


def digamma_of_matrix(x, n):
    """The derivative of `mvlgamma`."""
    return (x.unsqueeze(-1) - 0.5 * rt.arange(n, dtype=x.dtype)).digamma().sum(-1)


class LKJCholesky(Distribution):
    """Cholesky factors of random matrices of correlations. With the concentration 1, all matrices are equally likely."""

    arg_constraints = {"concentration": positive}
    support = CONSTRAINTS["corr_cholesky"]

    def __init__(self, dim, concentration=1.0, validate_args=None):
        if dim < 2:
            raise ValueError(f"Expected dim to be an integer greater than or equal to 2. Found dim={dim}.")
        self.dim = dim
        (self.concentration,) = broadcast_all(concentration)
        marginal = self.concentration + 0.5 * (dim - 2)
        offset = rt.cat([rt.zeros(1, dtype=marginal.dtype), rt.arange(dim - 1, dtype=marginal.dtype)])
        self._beta = Beta(offset + 0.5, marginal.unsqueeze(-1) - 0.5 * offset)
        super().__init__(self.concentration.shape, (dim, dim), validate_args=validate_args)

    def sample(self, sample_shape=()):
        with no_grad():
            y = self._beta.sample(sample_shape).unsqueeze(-1)
            w = rt.randn(self._extended_shape(sample_shape), dtype=y.dtype).tril(-1)
            w = (w / w.norm(dim=-1, keepdim=True)).masked_fill(rt.arange(self.dim).unsqueeze(-1) == 0, 0.0) * y.sqrt()
            return w + (1 - (w**2).sum(-1)).clamp(min=rt.finfo(w.dtype).tiny).sqrt().diag_embed()

    def log_prob(self, value):
        diagonal = self.checked(value).diagonal(dim1=-1, dim2=-2)[..., 1:]
        n = self.dim
        order = 2 * (self.concentration - 1).unsqueeze(-1) + n - rt.arange(2, n + 1)
        a = self.concentration + 0.5 * (n - 1)
        norm = 0.5 * (n - 1) * math.log(math.pi) + rt.mvlgamma(a - 0.5, n - 1) - a.lgamma() * (n - 1)
        return (order * diagonal.log()).sum(-1) - norm


# Of other distributions


class Independent(Distribution):
    """`base_distribution`, whose last batch dimensions belong to one event."""

    arg_constraints = {}
    has_rsample = property(lambda self: self.base_dist.has_rsample)
    mean = property(lambda self: self.base_dist.mean)
    mode = property(lambda self: self.base_dist.mode)
    variance = property(lambda self: self.base_dist.variance)

    def __init__(self, base_distribution, reinterpreted_batch_ndims, validate_args=None):
        batch = base_distribution.batch_shape
        if reinterpreted_batch_ndims > len(batch):
            raise ValueError(f"Expected reinterpreted_batch_ndims <= len(base_distribution.batch_shape), actual {reinterpreted_batch_ndims} vs {len(batch)}")
        cut = len(batch) - reinterpreted_batch_ndims
        self.base_dist, self.reinterpreted_batch_ndims = base_distribution, reinterpreted_batch_ndims
        super().__init__(batch[:cut], (*batch[cut:], *base_distribution.event_shape), validate_args=validate_args)

    @property
    def has_enumerate_support(self):
        return self.base_dist.has_enumerate_support if self.reinterpreted_batch_ndims == 0 else False

    @dependent_property
    def support(self):
        support = self.base_dist.support
        return independent(support, self.reinterpreted_batch_ndims) if self.reinterpreted_batch_ndims else support

    def sample(self, sample_shape=()):
        return self.base_dist.sample(sample_shape)

    def rsample(self, sample_shape=()):
        return self.base_dist.rsample(sample_shape)

    def log_prob(self, value):
        return sum_rightmost(self.base_dist.log_prob(value), self.reinterpreted_batch_ndims)

    def entropy(self):
        return sum_rightmost(self.base_dist.entropy(), self.reinterpreted_batch_ndims)

    def enumerate_support(self, expand=True):
        if self.reinterpreted_batch_ndims > 0:
            raise NotImplementedError("Enumeration over cartesian product is not implemented")
        return self.base_dist.enumerate_support(expand)

    def __repr__(self):
        return f"{type(self).__name__}({self.base_dist}, {self.reinterpreted_batch_ndims})"


class MixtureSameFamily(Distribution):
    """Chooses one of the last batch dimension of `component_distribution` with `mixture_distribution`."""

    arg_constraints = {}
    mixture_distribution = property(lambda self: self._mixture_distribution)
    component_distribution = property(lambda self: self._component_distribution)

    def __init__(self, mixture_distribution, component_distribution, validate_args=None):
        if not isinstance(mixture_distribution, Categorical):
            raise ValueError(" The Mixture distribution needs to be an  instance of torch.distributions.Categorical")
        if not isinstance(component_distribution, Distribution):
            raise ValueError("The Component distribution need to be an instance of torch.distributions.Distribution")
        mixed, batch = mixture_distribution.batch_shape, component_distribution.batch_shape[:-1]
        if any(a != 1 and b != 1 and a != b for a, b in zip(mixed, batch)):
            raise ValueError(f"`mixture_distribution.batch_shape` ({mixed}) is not compatible with `component_distribution.batch_shape`({batch})")
        choices, components = mixture_distribution.param_shape[-1], component_distribution.batch_shape[-1]
        if choices != components:
            raise ValueError(f"`mixture_distribution component` ({choices}) does not equal `component_distribution.batch_shape[-1]` ({components})")
        self._mixture_distribution, self._component_distribution, self._num_component = mixture_distribution, component_distribution, components
        event = component_distribution.event_shape
        self._event_ndims = len(event)
        super().__init__(batch, event, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        self._get_checked_instance(MixtureSameFamily, _instance)
        return type(self)(
            self._mixture_distribution.expand(batch_shape), self._component_distribution.expand((*batch_shape, self._num_component)), validate_args=self._validate_args
        )

    @dependent_property
    def support(self):
        return CONSTRAINTS["MixtureSameFamilyConstraint"](self._component_distribution.support)

    def weights(self):
        """The probabilities, with dimensions of size 1 for the events."""
        probs = self._mixture_distribution.probs
        return probs.reshape((*probs.shape, *[1] * self._event_ndims))

    @property
    def mean(self):
        return (self.weights() * self._component_distribution.mean).sum(-1 - self._event_ndims)

    @property
    def variance(self):
        dim, parts = -1 - self._event_ndims, self._component_distribution
        return (self.weights() * (parts.variance + (parts.mean - self.mean.unsqueeze(dim)) ** 2)).sum(dim)

    def cdf(self, x):
        return (self._component_distribution.cdf(self.pad(x)) * self._mixture_distribution.probs).sum(-1)

    def log_prob(self, x):
        x = self.pad(self.checked(x))
        return (self._component_distribution.log_prob(x) + rt.log_softmax(self._mixture_distribution.logits, -1)).logsumexp(-1)

    def pad(self, x):
        return x.unsqueeze(-1 - self._event_ndims)

    def sample(self, sample_shape=()):
        with no_grad():
            chosen, dim = self._mixture_distribution.sample(sample_shape), len(sample_shape) + len(self._batch_shape)
            parts = self._component_distribution.sample(sample_shape)
            chosen = chosen.reshape((*chosen.shape, *[1] * (self._event_ndims + 1)))
            return parts.gather(dim, chosen.expand((*parts.shape[:dim], 1, *self._event_shape))).squeeze(dim)

    def __repr__(self):
        return f"MixtureSameFamily(\n  {self._mixture_distribution},\n  {self._component_distribution})"


class TransformedDistribution(Distribution):
    """Samples of `base_distribution` that go through `transforms`."""

    arg_constraints = {}
    has_rsample = property(lambda self: self.base_dist.has_rsample)

    def __init__(self, base_distribution, transforms, validate_args=None):
        if isinstance(transforms, Transform):
            transforms = [transforms]
        elif not isinstance(transforms, list):
            raise ValueError(f"transforms must be a Transform or list, but was {transforms}")
        elif not all(isinstance(part, Transform) for part in transforms):
            raise ValueError("transforms must be a Transform or a list of Transforms")
        self.transforms = transforms
        shape = Size((*base_distribution.batch_shape, *base_distribution.event_shape))
        base_dims, whole = len(base_distribution.event_shape), ComposeTransform(transforms)
        before, after = whole.domain.event_dim, whole.codomain.event_dim
        if len(shape) < before:
            raise ValueError(f"base_distribution needs to have shape with size at least {before}, but got {shape}.")
        # The transforms can have parameters with more dimensions.
        result_shape = whole.forward_shape(shape)
        full_shape = whole.inverse_shape(result_shape)
        if full_shape != shape:
            base_distribution = base_distribution.expand(full_shape[: len(full_shape) - base_dims])
        if before > base_dims:
            base_distribution = Independent(base_distribution, before - base_dims)
        self.base_dist = base_distribution
        cut = len(result_shape) - max(after, base_dims + after - before)
        super().__init__(result_shape[:cut], result_shape[cut:], validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(TransformedDistribution, _instance)
        shape = Size((*batch_shape, *self._event_shape))
        for part in reversed(self.transforms):
            shape = part.inverse_shape(shape)
        vars(new).update({name: value for name, value in vars(self).items() if name not in ("base_dist", "_batch_shape")})
        new.base_dist = self.base_dist.expand(shape[: len(shape) - len(self.base_dist.event_shape)])
        new._batch_shape = Size(batch_shape)
        return new

    @dependent_property(is_discrete=False)
    def support(self):
        if not self.transforms:
            return self.base_dist.support
        support = self.transforms[-1].codomain
        return widened(support, max(len(self._event_shape), support.event_dim))

    def moved(self, x):
        for part in self.transforms:
            x = part(x)
        return x

    def sample(self, sample_shape=()):
        with no_grad():
            return self.moved(self.base_dist.sample(sample_shape))

    def rsample(self, sample_shape=()):
        return self.moved(self.base_dist.rsample(sample_shape))

    def log_prob(self, value):
        self.checked(value)
        dims, result = len(self._event_shape), 0.0
        for part in reversed(self.transforms):
            x = part.inv(value)
            dims += part.domain.event_dim - part.codomain.event_dim
            result = result - sum_rightmost(part.log_abs_det_jacobian(x, value), dims - part.domain.event_dim)
            value = x
        return result + sum_rightmost(self.base_dist.log_prob(value), dims - len(self.base_dist.event_shape))

    def in_order(self, share):
        """The share from the other side, if the transforms turn the numbers around."""
        sign = ComposeTransform(self.transforms).sign
        return share if isinstance(sign, int) and sign == 1 else sign * (share - 0.5) + 0.5

    def cdf(self, value):
        for part in reversed(self.transforms):
            value = part.inv(value)
        self.base_dist.checked(value)
        return self.in_order(self.base_dist.cdf(value))

    def icdf(self, value):
        return self.moved(self.base_dist.icdf(self.in_order(value)))


class Gumbel(TransformedDistribution):
    """The largest of many numbers."""

    arg_constraints = {"loc": real, "scale": positive}
    support = real
    mean = property(lambda self: self.loc + self.scale * EULER)
    mode = property(lambda self: self.loc)
    stddev = property(lambda self: math.pi / math.sqrt(6) * self.scale)
    variance = property(lambda self: self.stddev**2)

    def __init__(self, loc, scale, validate_args=None):
        self.loc, self.scale = broadcast_all(loc, scale)
        limits = rt.finfo(self.loc.dtype)
        base = Uniform(rt.full_like(self.loc, limits.tiny), rt.full_like(self.loc, 1 - limits.eps), validate_args=validate_args)
        steps = [ExpTransform().inv, AffineTransform(0, -rt.ones_like(self.scale)), ExpTransform().inv, AffineTransform(self.loc, -self.scale)]
        super().__init__(base, steps, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        self._get_checked_instance(Gumbel, _instance)
        return type(self)(self.loc.expand(batch_shape), self.scale.expand(batch_shape), validate_args=self._validate_args)

    def log_prob(self, value):
        y = (self.loc - self.checked(value)) / self.scale
        return y - y.exp() - self.scale.log()

    def entropy(self):
        return self.scale.log() + (1 + EULER)


class Half(TransformedDistribution):
    """The positive half of a distribution `Base` around 0."""

    arg_constraints = {"scale": positive}
    support = nonnegative
    scale = property(lambda self: self.base_dist.scale)
    mode = property(lambda self: rt.zeros_like(self.scale))

    def __init__(self, scale, validate_args=None):
        super().__init__(self.Base(0, scale, validate_args=False), AbsTransform(), validate_args=validate_args)

    def log_prob(self, value):
        self.checked(value)
        return where(value >= 0, self.base_dist.log_prob(value) + math.log(2), -math.inf)

    def cdf(self, value):
        return 2 * self.base_dist.cdf(self.checked(value)) - 1

    def icdf(self, prob):
        return self.base_dist.icdf((prob + 1) / 2)

    def entropy(self):
        return self.base_dist.entropy() - math.log(2)


class HalfNormal(Half):
    mean = property(lambda self: self.scale * math.sqrt(2 / math.pi))
    variance = property(lambda self: self.scale**2 * (1 - 2 / math.pi))
    Base = Normal


class HalfCauchy(Half):
    mean = property(lambda self: rt.full(self._extended_shape(), math.inf, dtype=self.scale.dtype))
    variance = property(lambda self: self.base_dist.variance)
    Base = Cauchy


class LogNormal(TransformedDistribution):
    """The exponential of a normal distribution."""

    arg_constraints = {"loc": real, "scale": positive}
    support = positive
    loc = property(lambda self: self.base_dist.loc)
    scale = property(lambda self: self.base_dist.scale)
    mean = property(lambda self: (self.loc + self.scale**2 / 2).exp())
    mode = property(lambda self: (self.loc - self.scale**2).exp())
    variance = property(lambda self: (self.scale**2).expm1() * (2 * self.loc + self.scale**2).exp())

    def __init__(self, loc, scale, validate_args=None):
        super().__init__(Normal(loc, scale, validate_args=validate_args), ExpTransform(), validate_args=validate_args)

    def entropy(self):
        return self.base_dist.entropy() + self.loc


class LogisticNormal(TransformedDistribution):
    """Shares from a normal distribution, with one more number than that has."""

    arg_constraints = {"loc": real, "scale": positive}
    support = simplex
    loc = property(lambda self: self.base_dist.base_dist.loc)
    scale = property(lambda self: self.base_dist.base_dist.scale)

    def __init__(self, loc, scale, validate_args=None):
        base = Normal(loc, scale, validate_args=validate_args)
        super().__init__(base if base.batch_shape else base.expand((1,)), StickBreakingTransform(), validate_args=validate_args)


class Pareto(TransformedDistribution):
    arg_constraints = {"alpha": positive, "scale": positive}
    mode = property(lambda self: self.scale)

    def __init__(self, scale, alpha, validate_args=None):
        self.scale, self.alpha = broadcast_all(scale, alpha)
        super().__init__(Exponential(self.alpha, validate_args=validate_args), [ExpTransform(), AffineTransform(0, self.scale)], validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        self._get_checked_instance(Pareto, _instance)
        return type(self)(self.scale.expand(batch_shape), self.alpha.expand(batch_shape), validate_args=self._validate_args)

    @dependent_property(is_discrete=False, event_dim=0)
    def support(self):
        return greater_than_eq(self.scale)

    @property
    def mean(self):
        a = self.alpha.clamp(min=1)
        return a * self.scale / (a - 1)

    @property
    def variance(self):
        a = self.alpha.clamp(min=2)
        return self.scale**2 * a / ((a - 1) ** 2 * (a - 2))

    def entropy(self):
        return (self.scale / self.alpha).log() + (1 + 1 / self.alpha)


class Weibull(TransformedDistribution):
    arg_constraints = {"scale": positive, "concentration": positive}
    support = positive

    def __init__(self, scale, concentration, validate_args=None):
        self.scale, self.concentration = broadcast_all(scale, concentration)
        self.concentration_reciprocal = 1 / self.concentration
        base = Exponential(rt.ones_like(self.scale), validate_args=validate_args)
        super().__init__(base, [PowerTransform(self.concentration_reciprocal), AffineTransform(0, self.scale)], validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        self._get_checked_instance(Weibull, _instance)
        return type(self)(self.scale.expand(batch_shape), self.concentration.expand(batch_shape), validate_args=self._validate_args)

    @property
    def mean(self):
        return self.scale * (1 + self.concentration_reciprocal).lgamma().exp()

    @property
    def mode(self):
        k = self.concentration
        return self.scale * ((k - 1).clamp(min=0) / k) ** self.concentration_reciprocal

    @property
    def variance(self):
        inverse = self.concentration_reciprocal
        return self.scale**2 * ((1 + 2 * inverse).lgamma().exp() - (2 * (1 + inverse).lgamma()).exp())

    def entropy(self):
        inverse = self.concentration_reciprocal
        return EULER * (1 - inverse) + (self.scale * inverse).log() + 1


class InverseGamma(TransformedDistribution):
    """1 divided by a number of a gamma distribution."""

    arg_constraints = {"concentration": positive, "rate": positive}
    support = positive
    concentration = property(lambda self: self.base_dist.concentration)
    rate = property(lambda self: self.base_dist.rate)
    mode = property(lambda self: self.rate / (self.concentration + 1))

    def __init__(self, concentration, rate, validate_args=None):
        base = Gamma(concentration, rate, validate_args=validate_args)
        super().__init__(base, PowerTransform(-base.rate.new_ones(())), validate_args=validate_args)

    @property
    def mean(self):
        large = self.concentration > 1
        return where(large, self.rate / where(large, self.concentration - 1, 1), math.inf)

    @property
    def variance(self):
        large = self.concentration > 2
        a = where(large, self.concentration, 3)
        return where(large, self.rate**2 / ((a - 1) ** 2 * (a - 2)), math.inf)

    def entropy(self):
        a = self.concentration
        return a + self.rate.log() + a.lgamma() - (1 + a) * a.digamma()


class Kumaraswamy(TransformedDistribution):
    """Similar to `Beta`, but with simple formulas."""

    arg_constraints = {"concentration1": positive, "concentration0": positive}
    support = unit_interval

    def __init__(self, concentration1, concentration0, validate_args=None):
        self.concentration1, self.concentration0 = broadcast_all(concentration1, concentration0)
        a, b = self.concentration1, self.concentration0
        base = Uniform(rt.zeros_like(b), rt.ones_like(b), validate_args=validate_args)
        super().__init__(base, [PowerTransform(1 / b), AffineTransform(1, -1), PowerTransform(1 / a)], validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        self._get_checked_instance(Kumaraswamy, _instance)
        return type(self)(self.concentration1.expand(batch_shape), self.concentration0.expand(batch_shape), validate_args=self._validate_args)

    def moment(self, n):
        """The mean of the power `n`."""
        a, b = self.concentration1, self.concentration0
        x = 1 + n / a
        return b * (x.lgamma() + b.lgamma() - (x + b).lgamma()).exp()

    mean = property(lambda self: self.moment(1))
    variance = property(lambda self: self.moment(2) - self.moment(1) ** 2)

    @property
    def mode(self):
        a, b = self.concentration1, self.concentration0
        peaked = (a >= 1) & (b >= 1) & (a * b > 1)
        return where(peaked, ((a - 1) / where(peaked, a * b - 1, 1)).clamp(min=0) ** (1 / a), math.nan)

    def entropy(self):
        a, b = self.concentration1, self.concentration0
        return (1 - 1 / b) + (1 - 1 / a) * ((b + 1).digamma() + EULER) - a.log() - b.log()


class GeneralizedPareto(Distribution):
    """What is above a high limit."""

    arg_constraints = {"loc": real, "scale": positive, "concentration": real}
    has_rsample = True
    mode = property(lambda self: self.loc)

    def __init__(self, loc, scale, concentration, validate_args=None):
        self.loc, self.scale, self.concentration = broadcast_all(loc, scale, concentration)
        super().__init__(self.loc.shape, validate_args=validate_args)

    def parts(self):
        """Where the concentration is 0, and the concentration with a 1 there."""
        zero = self.concentration.isclose(rt.zeros_like(self.concentration))
        return zero, self.concentration.masked_fill(zero, 1)

    @dependent_property(is_discrete=False, event_dim=0)
    def support(self):
        negative = self.concentration < 0
        return interval(self.loc, where(negative, self.loc - self.scale / where(negative, self.concentration, -1), math.inf))

    @property
    def mean(self):
        known = self.concentration < 1
        return where(known, self.loc + self.scale / where(known, 1 - self.concentration, 1), math.nan)

    @property
    def variance(self):
        known = self.concentration < 0.5
        c = where(known, self.concentration, 0)
        return where(known, self.scale**2 / ((1 - c) ** 2 * (1 - 2 * c)), math.nan)

    def rsample(self, sample_shape=()):
        return self.icdf(rt.rand(self._extended_shape(sample_shape), dtype=self.loc.dtype))

    def log_prob(self, value):
        z = (self.checked(value) - self.loc) / self.scale
        zero, c = self.parts()
        return rt.where(zero, -z, -(1 / c + 1) * (c * z).log1p()) - self.scale.log()

    def log_survival_function(self, value):
        z = (self.checked(value) - self.loc) / self.scale
        zero, c = self.parts()
        return rt.where(zero, -z, -(c * z).log1p() / c)

    def log_cdf(self, value):
        return (-self.log_survival_function(value).exp()).log1p()

    def cdf(self, value):
        return -self.log_survival_function(value).expm1()

    def icdf(self, value):
        rest = (-value).log1p()
        zero, c = self.parts()
        return self.loc + self.scale * rt.where(zero, -rest, (-c * rest).expm1() / c)

    def entropy(self):
        return self.scale.log() + self.concentration + 1


# Soft choices, whose samples have a gradient


class LogitRelaxedBernoulli(ByProbability):
    arg_constraints = {"probs": unit_interval, "logits": real}
    support, has_rsample = real, True

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        self.temperature = temperature
        self.take(probs, logits)
        super().__init__(self.param_shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(LogitRelaxedBernoulli, _instance)
        parameters = {name: vars(self)[name].expand(batch_shape) for name in ("probs", "logits") if name in vars(self)}
        vars(new).update({**vars(self), **parameters, "_batch_shape": Size(batch_shape)})
        return new

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        probs, u = clamp_probs(self.probs.expand(shape)), clamp_probs(rt.rand(shape, dtype=self.probs.dtype))
        return (u.log() - (-u).log1p() + probs.log() - (-probs).log1p()) / self.temperature

    def log_prob(self, value):
        self.checked(value)
        logits, value = broadcast_all(self.logits, value)
        difference = logits - value * self.temperature
        return log_of(self.temperature) + difference - 2 * softplus(difference)


def log_of(value):
    return value.log() if isinstance(value, Tensor) else math.log(value)


class RelaxedBernoulli(TransformedDistribution):
    arg_constraints = {"probs": unit_interval, "logits": real}
    support, has_rsample = unit_interval, True
    temperature = property(lambda self: self.base_dist.temperature)
    logits = property(lambda self: self.base_dist.logits)
    probs = property(lambda self: self.base_dist.probs)

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        super().__init__(LogitRelaxedBernoulli(temperature, probs, logits), SigmoidTransform(), validate_args=validate_args)


class ExpRelaxedCategorical(WithCategorical):
    support, has_rsample = real_vector, True

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        self._categorical, self.temperature = Categorical(probs, logits), temperature
        super().__init__(self._categorical.batch_shape, self._categorical.param_shape[-1:], validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(ExpRelaxedCategorical, _instance)
        vars(new).update(vars(self))
        new._categorical, new._batch_shape = self._categorical.expand(batch_shape), Size(batch_shape)
        return new

    def rsample(self, sample_shape=()):
        shape = self._extended_shape(sample_shape)
        noise = -(-clamp_probs(rt.rand(shape, dtype=self.logits.dtype)).log()).log()
        scores = (self.logits.expand(shape) + noise) / self.temperature
        return scores - scores.logsumexp(-1, True)

    def log_prob(self, value):
        n = self._categorical._num_events
        self.checked(value)
        logits, value = broadcast_all(self.logits, value)
        score = logits - value * self.temperature
        return (score - score.logsumexp(-1, True)).sum(-1) + math.lgamma(n) + (n - 1) * log_of(self.temperature)


class RelaxedOneHotCategorical(TransformedDistribution):
    arg_constraints = {"probs": simplex, "logits": real_vector}
    support, has_rsample = simplex, True
    temperature = property(lambda self: self.base_dist.temperature)
    logits = property(lambda self: self.base_dist.logits)
    probs = property(lambda self: self.base_dist.probs)

    def __init__(self, temperature, probs=None, logits=None, validate_args=None):
        super().__init__(ExpRelaxedCategorical(temperature, probs, logits, validate_args=validate_args), ExpTransform(), validate_args=validate_args)


# The Kullback-Leibler divergence

DIVERGENCES = {}


def register_kl(type_p, type_q):
    """Decorates a function of two distributions of these classes, or of subclasses of them."""
    for kind, name in ((type_p, "type_p"), (type_q, "type_q")):
        if not isinstance(kind, type) or name == "type_q" and not issubclass(kind, Distribution):
            raise TypeError(f"Expected {name} to be a Distribution subclass but got {kind}")

    def decorator(function):
        DIVERGENCES[type_p, type_q] = function
        return function

    return decorator


def find_divergence(type_p, type_q):
    """The function for the closest classes."""
    found = [(type_p.__mro__.index(p), type_q.__mro__.index(q), function) for (p, q), function in DIVERGENCES.items() if issubclass(type_p, p) and issubclass(type_q, q)]
    if not found:
        return None
    by_p, by_q = min(found, key=lambda item: item[:2])[2], min(found, key=lambda item: item[1::-1])[2]
    if by_p is not by_q:
        warnings.warn(f"Ambiguous kl_divergence({type_p.__name__}, {type_q.__name__}). Please register_kl for this pair", RuntimeWarning)
    return by_p


def kl_divergence(p, q):
    """How many more digits a code for `q` needs for samples of `p`, in natural logarithms."""
    function = find_divergence(type(p), type(q))
    if function is None:
        raise NotImplementedError(f"No KL(p || q) is implemented for p type {type(p).__name__} and q type {type(q).__name__}")
    return function(p, q)


def infinite(p, q):
    """Where `p` has samples that `q` never has."""
    parameter = p.given if isinstance(p, ByProbability) else next(getattr(p, name) for name in ("concentration1", "low", "alpha", "rate", "loc") if hasattr(p, name))
    return rt.full_like(parameter, math.inf)


for kinds, others in (
    ((Beta,), (Pareto,)), ((ContinuousBernoulli,), (Pareto,)), ((Exponential, Gamma), (Beta, ContinuousBernoulli, Pareto, Uniform)),
    ((Gumbel, Laplace, Normal), (Beta, ContinuousBernoulli, Exponential, Gamma, Pareto, Uniform)), ((Pareto,), (Beta, ContinuousBernoulli, Uniform)),
    ((Poisson,), (Bernoulli, Binomial)),
):
    for pair in itertools.product(kinds, others):
        register_kl(*pair)(infinite)


def mean_log(p):
    """The mean of the logarithm of a sample."""
    if isinstance(p, Beta):
        return p.concentration1.digamma() - (p.concentration1 + p.concentration0).digamma()
    if isinstance(p, Exponential):
        return -p.rate.log() - EULER
    if isinstance(p, Gamma):
        return p.concentration.digamma() - p.rate.log()
    if isinstance(p, Pareto):
        return p.scale.log() + 1 / p.alpha
    return (rt.xlogy(p.high, p.high) - rt.xlogy(p.low, p.low)) / (p.high - p.low) - 1


def mean_exponential(p, t):
    """The mean of `exp(-t x)` for a sample x."""
    if isinstance(p, Normal):
        return (-t * p.loc + (t * p.scale) ** 2 / 2).exp()
    if isinstance(p, Gumbel):
        return (-t * p.loc + (1 + t * p.scale).lgamma()).exp()
    if isinstance(p, Exponential):
        return p.rate / (p.rate + t)
    if isinstance(p, Gamma):
        return (1 + t / p.rate) ** -p.concentration
    return ((-t * p.low).exp() - (-t * p.high).exp()) / (t * (p.high - p.low))


def outside(result, wrong):
    return result.masked_fill(wrong, math.inf)


def unless_infinite(limit):
    """The result is infinite for samples below 0, and for a `Pareto` distribution up to this `alpha`, which has no mean or variance there."""

    def decorator(function):
        def divergence(p, q):
            if isinstance(p, Pareto):
                wrong = p.alpha <= limit
                return outside(function(Pareto(p.scale, where(~wrong, p.alpha, limit + 1), validate_args=False), q), wrong)
            result = function(p, q)
            return outside(result, p.low < 0) if isinstance(p, Uniform) and not isinstance(q, Normal) else result

        return divergence

    return decorator


# All of these are the mean of `-log q(x)` for samples of `p`, minus the entropy of `p`.


@unless_infinite(2)
def to_normal(p, q):
    return -p.entropy() + 0.5 * math.log(2 * math.pi) + q.scale.log() + (p.variance + (p.mean - q.loc) ** 2) / (2 * q.scale**2)


@unless_infinite(1)
def to_exponential(p, q):
    return -p.entropy() - q.rate.log() + q.rate * p.mean


@unless_infinite(1)
def to_gamma(p, q):
    a, rate = q.concentration, q.rate
    return -p.entropy() - a * rate.log() + a.lgamma() - (a - 1) * mean_log(p) + rate * p.mean


def to_gumbel(p, q):
    return -p.entropy() + q.scale.log() + (p.mean - q.loc) / q.scale + (q.loc / q.scale).exp() * mean_exponential(p, 1 / q.scale)


for function, target, kinds in (
    (to_normal, Normal, (Beta, ContinuousBernoulli, Exponential, Gamma, Gumbel, Laplace, Pareto, Uniform)),
    (to_exponential, Exponential, (Beta, ContinuousBernoulli, Gamma, Pareto, Uniform)), (to_gamma, Gamma, (Beta, Exponential, Pareto, Uniform)),
    (to_gumbel, Gumbel, (Exponential, Gamma, Gumbel, Normal, Uniform)),
):
    for kind in kinds:
        register_kl(kind, target)(function)


@register_kl(Normal, Normal)
def kl_normal(p, q):
    ratio = (p.scale / q.scale) ** 2
    return 0.5 * (ratio + ((p.loc - q.loc) / q.scale) ** 2 - 1 - ratio.log())


@register_kl(HalfNormal, HalfNormal)
def kl_half_normal(p, q):
    return kl_normal(p.base_dist, q.base_dist)


@register_kl(Normal, Laplace)
def kl_normal_laplace(p, q):
    apart = (p.loc - q.loc) / p.scale
    distance = p.scale * (math.sqrt(2 / math.pi) * (-0.5 * apart**2).exp() + apart * (math.sqrt(0.5) * apart).erf())
    return -p.entropy() + (2 * q.scale).log() + distance / q.scale


@register_kl(Laplace, Laplace)
def kl_laplace(p, q):
    ratio, apart = p.scale / q.scale, (p.loc - q.loc).abs()
    return -ratio.log() + apart / q.scale + ratio * (-apart / p.scale).exp() - 1


@register_kl(Cauchy, Cauchy)
def kl_cauchy(p, q):
    return ((p.scale + q.scale) ** 2 + (p.loc - q.loc) ** 2).log() - (4 * p.scale * q.scale).log()


@register_kl(Exponential, Exponential)
def kl_exponential(p, q):
    ratio = q.rate / p.rate
    return ratio - ratio.log() - 1


@register_kl(Gamma, Gamma)
def kl_gamma(p, q):
    a, b = p.concentration, q.concentration
    return b * (p.rate / q.rate).log() + b.lgamma() - a.lgamma() + (a - b) * a.digamma() + (q.rate - p.rate) * (a / p.rate)


@register_kl(Pareto, Pareto)
def kl_pareto(p, q):
    ratio = q.alpha / p.alpha
    return outside(q.alpha * (p.scale / q.scale).log() - ratio.log() + ratio - 1, p.scale < q.scale)


@register_kl(Uniform, Uniform)
def kl_uniform(p, q):
    return outside(((q.high - q.low) / (p.high - p.low)).log(), (q.low > p.low) | (q.high < p.high))


@register_kl(Uniform, Pareto)
def kl_uniform_pareto(p, q):
    result = -p.entropy() - (q.alpha * q.scale**q.alpha).log() + (q.alpha + 1) * mean_log(p)
    return outside(result, p.low < q.scale)


@register_kl(Uniform, Beta)
def kl_uniform_beta(p, q):
    a, b, turned = q.concentration1, q.concentration0, Uniform(1 - p.high, 1 - p.low, validate_args=False)
    result = -p.entropy() - (a - 1) * mean_log(p) - (b - 1) * mean_log(turned) + a.lgamma() + b.lgamma() - (a + b).lgamma()
    return outside(result, (p.high > 1) | (p.low < 0))


def in_continuous(p, q):
    """The mean of `-log q(x)` for a continuous Bernoulli distribution."""
    return -p.mean * q.logits - (-q.probs).log1p() - q._cont_bern_log_norm()


@register_kl(Uniform, ContinuousBernoulli)
def kl_uniform_continuous(p, q):
    return outside(-p.entropy() + in_continuous(p, q), (p.high > 1) | (p.low < 0))


@register_kl(Beta, ContinuousBernoulli)
def kl_beta_continuous(p, q):
    return -p.entropy() + in_continuous(p, q)


@register_kl(ContinuousBernoulli, ContinuousBernoulli)
def kl_continuous(p, q):
    return p.mean * (p.logits - q.logits) + p._cont_bern_log_norm() + (-p.probs).log1p() - q._cont_bern_log_norm() - (-q.probs).log1p()


@register_kl(Beta, Uniform)
@register_kl(ContinuousBernoulli, Uniform)
def kl_share_uniform(p, q):
    return outside(-p.entropy() + (q.high - q.low).log(), (q.low > 0) | (q.high < 1))


@register_kl(Beta, Beta)
def kl_beta(p, q):
    return kl_dirichlet(p._dirichlet, q._dirichlet)


@register_kl(Dirichlet, Dirichlet)
def kl_dirichlet(p, q):
    a, b = p.concentration, q.concentration
    total = a.sum(-1)
    norms = total.lgamma() - b.sum(-1).lgamma() + (b.lgamma() - a.lgamma()).sum(-1)
    return norms + ((a - b) * (a.digamma() - total.digamma().unsqueeze(-1))).sum(-1)


@register_kl(Bernoulli, Bernoulli)
def kl_bernoulli(p, q):
    ones = outside(p.probs * (softplus(-q.logits) - softplus(-p.logits)), q.probs == 0).masked_fill(p.probs == 0, 0)
    zeros = outside((1 - p.probs) * (softplus(q.logits) - softplus(p.logits)), q.probs == 1).masked_fill(p.probs == 1, 0)
    return ones + zeros


@register_kl(Bernoulli, Poisson)
def kl_bernoulli_poisson(p, q):
    return -p.entropy() - (p.probs * q.rate.log() - q.rate)


@register_kl(Binomial, Binomial)
def kl_binomial(p, q):
    if bool((q.total_count > p.total_count).any()):
        raise NotImplementedError("KL between Binomials where q.total_count > p.total_count is not implemented")
    result = p.total_count * (p.probs * (p.logits - q.logits) + (-p.probs).log1p() - (-q.probs).log1p())
    return outside(result, q.total_count < p.total_count)


@register_kl(Geometric, Geometric)
def kl_geometric(p, q):
    return -p.entropy() - (-q.probs).log1p() / p.probs - q.logits


@register_kl(Poisson, Poisson)
def kl_poisson(p, q):
    return p.rate * (p.rate.log() - q.rate.log()) - (p.rate - q.rate)


@register_kl(Categorical, Categorical)
def kl_categorical(p, q):
    parts = p.probs * (p.logits - q.logits)
    return outside(parts, (q.probs == 0).expand_as(parts)).masked_fill((p.probs == 0).expand_as(parts), 0).sum(-1)


@register_kl(OneHotCategorical, OneHotCategorical)
def kl_one_hot(p, q):
    return kl_categorical(p._categorical, q._categorical)


# shortcut: also computes the whole matrix of a covariance with low rank; worth a change for thousands of dimensions.
@register_kl(MultivariateNormal, MultivariateNormal)
@register_kl(MultivariateNormal, LowRankMultivariateNormal)
@register_kl(LowRankMultivariateNormal, MultivariateNormal)
@register_kl(LowRankMultivariateNormal, LowRankMultivariateNormal)
def kl_multivariate_normal(p, q):
    if p.event_shape != q.event_shape:
        raise ValueError("KL-divergence between two Multivariate Normals with different event shapes cannot be computed")
    shape = (*broadcast_shapes(p.batch_shape, q.batch_shape), *[p.event_shape[0]] * 2)
    parts = rt.linalg.solve_triangular(q.scale_tril.expand(shape), p.scale_tril.expand(shape), upper=False)
    return log_diagonal(q.scale_tril) - log_diagonal(p.scale_tril) + 0.5 * ((parts**2).sum((-2, -1)) + squared_length(q.scale_tril, q.loc - p.loc) - shape[-1])


@register_kl(Wishart, Wishart)
def kl_wishart(p, q):
    n = p.event_shape[-1]
    shape = (*broadcast_shapes(p.batch_shape, q.batch_shape), n, n)
    parts = rt.linalg.solve_triangular(q.scale_tril.expand(shape), p.scale_tril.expand(shape), upper=False)
    return (
        q.df * (log_diagonal(q.scale_tril) - log_diagonal(p.scale_tril)) + 0.5 * p.df * ((parts**2).sum((-2, -1)) - n)
        + rt.mvlgamma(q.df / 2, n) - rt.mvlgamma(p.df / 2, n) + 0.5 * (p.df - q.df) * digamma_of_matrix(p.df / 2, n)
    )


@register_kl(Independent, Independent)
def kl_independent(p, q):
    if p.reinterpreted_batch_ndims != q.reinterpreted_batch_ndims:
        raise NotImplementedError
    return sum_rightmost(kl_divergence(p.base_dist, q.base_dist), p.reinterpreted_batch_ndims)


@register_kl(TransformedDistribution, TransformedDistribution)
def kl_transformed(p, q):
    if p.transforms != q.transforms or p.event_shape != q.event_shape:
        raise NotImplementedError
    return kl_divergence(p.base_dist, q.base_dist)


@register_kl(ExponentialFamily, ExponentialFamily)
def kl_exponential_family(p, q):
    if type(p) is not type(q):
        raise NotImplementedError("The cross KL-divergence between different exponential families cannot be computed using Bregman divergences")
    params, total, slopes = p.normalizer_slopes()
    others = q._natural_params
    parts = sum(sum_rightmost((other - param) * slope, len(q.event_shape)) for param, other, slope in zip(params, others, slopes))
    return p.without_slope(q._log_normalizer(*others) - total - parts, "kl_divergence")


# Names

MODULES = {
    "bernoulli": Bernoulli, "beta": Beta, "binomial": Binomial, "categorical": Categorical, "cauchy": Cauchy, "chi2": Chi2, "continuous_bernoulli": ContinuousBernoulli,
    "dirichlet": Dirichlet, "distribution": Distribution, "exp_family": ExponentialFamily, "exponential": Exponential, "fishersnedecor": FisherSnedecor, "gamma": Gamma,
    "generalized_pareto": GeneralizedPareto, "geometric": Geometric, "gumbel": Gumbel, "half_cauchy": HalfCauchy, "half_normal": HalfNormal, "independent": Independent,
    "inverse_gamma": InverseGamma, "kumaraswamy": Kumaraswamy, "laplace": Laplace, "lkj_cholesky": LKJCholesky, "log_normal": LogNormal, "logistic_normal": LogisticNormal,
    "lowrank_multivariate_normal": LowRankMultivariateNormal, "mixture_same_family": MixtureSameFamily, "multinomial": Multinomial, "multivariate_normal": MultivariateNormal,
    "negative_binomial": NegativeBinomial, "normal": Normal, "one_hot_categorical": OneHotCategorical, "pareto": Pareto, "poisson": Poisson,
    "relaxed_bernoulli": RelaxedBernoulli, "relaxed_categorical": RelaxedOneHotCategorical, "studentT": StudentT, "transformed_distribution": TransformedDistribution,
    "uniform": Uniform, "von_mises": VonMises, "weibull": Weibull, "wishart": Wishart,
}


def install():
    names = {kind.__name__: kind for kind in MODULES.values()}
    names["OneHotCategoricalStraightThrough"] = OneHotCategoricalStraightThrough
    registry = {"biject_to": _transforms.biject_to, "transform_to": _transforms.transform_to}
    divergence = {"kl_divergence": kl_divergence, "register_kl": register_kl}
    submodule("distributions", **names, **registry, **divergence, **_transforms.TRANSFORMS)
    for name, kind in MODULES.items():
        submodule(f"distributions.{name}", **{kind.__name__: kind})
    rt.distributions.one_hot_categorical.OneHotCategoricalStraightThrough = OneHotCategoricalStraightThrough
    rt.distributions.relaxed_bernoulli.LogitRelaxedBernoulli = LogitRelaxedBernoulli
    rt.distributions.relaxed_categorical.ExpRelaxedCategorical = ExpRelaxedCategorical
    submodule("distributions.constraints", **CONSTRAINTS)
    submodule("distributions.transforms", **_transforms.TRANSFORMS)
    submodule("distributions.constraint_registry", ConstraintRegistry=_transforms.ConstraintRegistry, **registry)
    submodule("distributions.kl", **divergence)
    helpers = ("broadcast_all", "logits_to_probs", "clamp_probs", "probs_to_logits", "lazy_property", "tril_matrix_to_vec", "vec_to_tril_matrix")
    private = {"_standard_normal": standard_normal, "_sum_rightmost": sum_rightmost}
    submodule("distributions.utils", **{name: getattr(_transforms, name) for name in helpers}, **private)
