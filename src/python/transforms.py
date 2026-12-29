"""The parts of `rustorch.distributions` that are not distributions: constraints for numbers, and transforms between them."""

import functools
import math
import numbers
import operator
import weakref

import rustorch._native as rt
from rustorch._operations import broadcast_shapes
from rustorch._tensors import Size, Tensor, enable_grad, tensor

# Helpers


def broadcast_all(*values):
    """Numbers and tensors as tensors of one shape. Numbers get the dtype of the first tensor."""
    if not all(isinstance(value, (Tensor, numbers.Number)) for value in values):
        raise ValueError("Input arguments must all be instances of Number, torch.Tensor or objects implementing __torch_function__.")
    dtype = next((value.dtype for value in values if isinstance(value, Tensor)), rt.get_default_dtype())
    return tuple(rt.broadcast_tensors(*(value if isinstance(value, Tensor) else tensor(value, dtype=dtype) for value in values)))


def plain(value):
    """A tensor with one number and no dimensions as this number."""
    return value.item() if isinstance(value, Tensor) and not value.ndim else value


def sum_rightmost(value, count):
    """The sum over the last `count` dimensions."""
    return value.reshape((*value.shape[: value.ndim - count], -1)).sum(-1) if count else value


def standard_normal(shape, dtype, device=None):
    return rt.randn(tuple(shape), dtype=dtype)


def clamp_probs(probs):
    """Probabilities without 0 and 1, whose logarithms would be infinite."""
    eps = rt.finfo(probs.dtype).eps
    return probs.clamp(eps, 1 - eps)


def clamp_tiny(value):
    """Positive numbers in place of those that were rounded to 0. The gradient stays as it is."""
    tiny, known = rt.finfo(value.dtype).tiny, value.detach()
    return value + (tiny - known).masked_fill(known >= tiny, 0) if bool((known < tiny).any()) else value


def logits_to_probs(logits, is_binary=False):
    return rt.sigmoid(logits) if is_binary else rt.softmax(logits, -1)


def probs_to_logits(probs, is_binary=False):
    probs = clamp_probs(probs)
    return probs.log() - (-probs).log1p() if is_binary else probs.log()


def tril_matrix_to_vec(mat, diag=0):
    """The numbers of the lower triangle, row by row."""
    n = mat.shape[-1]
    if not -n <= diag < n:
        raise ValueError(f"diag ({diag}) provided is outside [{-n}, {n - 1}].")
    rows, columns = rt.tril_indices(n, n, diag)
    return mat[..., rows, columns]


def vec_to_tril_matrix(vec, diag=0):
    count = vec.shape[-1]
    n = (-(1 + 2 * diag) + math.sqrt((1 + 2 * diag) ** 2 + 8 * count + 4 * abs(diag) * (diag + 1))) / 2
    if round(n) - n > rt.finfo(vec.dtype).eps:
        raise ValueError(f"The size of last dimension is {count} which cannot be expressed as the lower triangular part of a square D x D matrix.")
    n = round(n)
    rows, columns = rt.tril_indices(n, n, diag)
    # Each place of the matrix reads one number of the vector, or the 0 after them.
    places = rt.full((n, n), count, dtype="int64")
    places[rows, columns] = rt.arange(count)
    return rt.cat([vec, vec.new_zeros(*vec.shape[:-1], 1)], -1)[..., places]


class lazy_property:
    """A property that is computed when it is first read, and then is an attribute."""

    def __init__(self, wrapped):
        self.wrapped = wrapped
        functools.update_wrapper(self, wrapped)

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        with enable_grad():
            value = self.wrapped(instance)
        setattr(instance, self.wrapped.__name__, value)
        return value


# Constraints


class Constraint:
    """What numbers a parameter can have, or a sample. `check` tells it for each event of `event_dim` dimensions."""

    is_discrete = False
    event_dim = 0
    shown = ()

    def check(self, value):
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__.lstrip('_')}({', '.join(f'{name}={plain(getattr(self, name))}' for name in self.shown)})"


class _Dependent(Constraint):
    """Depends on other values, so that nothing can check it alone."""

    def __init__(self, *, is_discrete=NotImplemented, event_dim=NotImplemented):
        self._is_discrete, self._event_dim = is_discrete, event_dim

    @property
    def is_discrete(self):
        if self._is_discrete is NotImplemented:
            raise NotImplementedError(".is_discrete cannot be determined statically")
        return self._is_discrete

    @property
    def event_dim(self):
        if self._event_dim is NotImplemented:
            raise NotImplementedError(".event_dim cannot be determined statically")
        return self._event_dim

    def __call__(self, *, is_discrete=NotImplemented, event_dim=NotImplemented):
        """With more knowledge about it."""
        return _Dependent(
            is_discrete=self._is_discrete if is_discrete is NotImplemented else is_discrete, event_dim=self._event_dim if event_dim is NotImplemented else event_dim
        )

    def check(self, x):
        raise ValueError("Cannot determine validity of dependent constraint")


def is_dependent(constraint):
    return isinstance(constraint, _Dependent)


class _DependentProperty(property, _Dependent):
    """A property of a class that is a constraint of its objects."""

    def __init__(self, fn=None, *, is_discrete=NotImplemented, event_dim=NotImplemented):
        super().__init__(fn)
        self._is_discrete, self._event_dim = is_discrete, event_dim

    def __call__(self, fn):
        return _DependentProperty(fn, is_discrete=self._is_discrete, event_dim=self._event_dim)


def rule(name, check, discrete=False, dims=0):
    """A constraint without settings."""
    return type(name, (Constraint,), {"is_discrete": discrete, "event_dim": dims, "check": lambda self, value: check(value)})


def bounded(name, settings, check, discrete=False):
    """A constraint with the bounds `settings`."""
    settings = settings.split()

    def create(self, *args, **named):
        named.update(zip(settings, args))
        if sorted(named) != sorted(settings):
            raise TypeError(f"{name} takes the arguments {', '.join(settings)}")
        vars(self).update(named)

    return type(name, (Constraint,), {"__init__": create, "is_discrete": discrete, "shown": settings, "check": lambda self, value: check(value, *(getattr(self, bound) for bound in settings))})


def whole(value):
    return value % 1 == 0


def is_symmetric(value):
    return value.isclose(value.mT, atol=1e-6).all(-2).all(-1)


def is_square(value):
    return rt.full(tuple(value.shape[:-2]), value.shape[-2] == value.shape[-1], dtype="bool")


def is_lower(value):
    return (value.tril() == value).flatten(-2).all(-1)


def is_cholesky(value):
    return is_lower(value) & (value.diagonal(dim1=-2, dim2=-1) > 0).all(-1)


def is_correlation(value):
    limit = rt.finfo(value.dtype).eps * value.shape[-1] * 10
    return ((value.norm(dim=-1) - 1).abs() <= limit).all(-1) & is_cholesky(value)


def symmetric_with(test):
    def check(value):
        right = is_square(value)
        right = right & is_symmetric(value) if bool(right.all()) else right
        return right & test(value) if bool(right.all()) else right

    return check


_Boolean = rule("_Boolean", lambda x: (x == 0) | (x == 1), True)
_OneHot = rule("_OneHot", lambda x: ((x == 0) | (x == 1)).all(-1) & (x.sum(-1) == 1), True, 1)
_Real = rule("_Real", lambda x: x == x)
_Simplex = rule("_Simplex", lambda x: (x >= 0).all(-1) & ((x.sum(-1) - 1).abs() < 1e-6), dims=1)
_LowerTriangular = rule("_LowerTriangular", is_lower, dims=2)
_LowerCholesky = rule("_LowerCholesky", is_cholesky, dims=2)
_CorrCholesky = rule("_CorrCholesky", is_correlation, dims=2)
_Square = rule("_Square", is_square, dims=2)
_Symmetric = rule("_Symmetric", symmetric_with(lambda x: rt.ones(tuple(x.shape[:-2]), dtype="bool")), dims=2)
_PositiveSemidefinite = rule("_PositiveSemidefinite", symmetric_with(lambda x: (rt.linalg.eigvalsh(x) >= 0).all(-1)), dims=2)
_PositiveDefinite = rule("_PositiveDefinite", symmetric_with(lambda x: rt.linalg.cholesky_ex(x).info == 0), dims=2)
_IntegerInterval = bounded("_IntegerInterval", "lower_bound upper_bound", lambda x, low, high: whole(x) & (low <= x) & (x <= high), True)
_IntegerLessThan = bounded("_IntegerLessThan", "upper_bound", lambda x, high: whole(x) & (x <= high), True)
_IntegerGreaterThan = bounded("_IntegerGreaterThan", "lower_bound", lambda x, low: whole(x) & (x >= low), True)
_GreaterThan = bounded("_GreaterThan", "lower_bound", lambda x, low: low < x)
_GreaterThanEq = bounded("_GreaterThanEq", "lower_bound", lambda x, low: low <= x)
_LessThan = bounded("_LessThan", "upper_bound", lambda x, high: x < high)
_Interval = bounded("_Interval", "lower_bound upper_bound", lambda x, low, high: (low <= x) & (x <= high))
_HalfOpenInterval = bounded("_HalfOpenInterval", "lower_bound upper_bound", lambda x, low, high: (low <= x) & (x < high))


class _Multinomial(Constraint):
    is_discrete, event_dim = True, 1

    def __init__(self, upper_bound):
        self.upper_bound = upper_bound

    def check(self, x):
        return (x >= 0).all(-1) & (x.sum(-1) <= self.upper_bound)


class _IndependentConstraint(Constraint):
    """`base_constraint` for all numbers of the last `reinterpreted_batch_ndims` dimensions together."""

    def __init__(self, base_constraint, reinterpreted_batch_ndims):
        self.base_constraint, self.reinterpreted_batch_ndims = base_constraint, reinterpreted_batch_ndims

    is_discrete = property(lambda self: self.base_constraint.is_discrete)
    event_dim = property(lambda self: self.base_constraint.event_dim + self.reinterpreted_batch_ndims)

    def check(self, value):
        result = self.base_constraint.check(value)
        if result.ndim < self.reinterpreted_batch_ndims:
            expected = self.base_constraint.event_dim + self.reinterpreted_batch_ndims
            raise ValueError(f"Expected value.dim() >= {expected} but got {value.ndim}")
        return result.reshape((*result.shape[: result.ndim - self.reinterpreted_batch_ndims], -1)).all(-1)

    def __repr__(self):
        return f"IndependentConstraint({self.base_constraint!r}, {self.reinterpreted_batch_ndims})"


class MixtureSameFamilyConstraint(Constraint):
    """`base_constraint` for each component of a mixture, whose dimension the value does not have."""

    def __init__(self, base_constraint):
        self.base_constraint = base_constraint

    is_discrete = property(lambda self: self.base_constraint.is_discrete)
    event_dim = property(lambda self: self.base_constraint.event_dim)

    def check(self, value):
        result = self.base_constraint.check(value.unsqueeze(-1 - self.event_dim))
        if value.ndim < self.event_dim:
            raise ValueError(f"Expected value.dim() >= {self.event_dim} but got {value.ndim}")
        return result.all(-1)

    def __repr__(self):
        return f"MixtureSameFamilyConstraint({self.base_constraint!r})"


class _Cat(Constraint):
    """Another constraint for each part along `dim`."""

    def __init__(self, cseq, dim=0, lengths=None):
        self.cseq, self.dim = list(cseq), dim
        self.lengths = [1] * len(self.cseq) if lengths is None else list(lengths)

    is_discrete = property(lambda self: any(part.is_discrete for part in self.cseq))
    event_dim = property(lambda self: max(part.event_dim for part in self.cseq))

    def check(self, value):
        return rt.cat([part.check(piece) for part, piece in zip(self.cseq, value.split(self.lengths, self.dim))], self.dim)


class _Stack(Constraint):
    """Another constraint for each position of `dim`."""

    def __init__(self, cseq, dim=0):
        self.cseq, self.dim = list(cseq), dim

    is_discrete = property(lambda self: any(part.is_discrete for part in self.cseq))

    @property
    def event_dim(self):
        largest = max(part.event_dim for part in self.cseq)
        return largest + 1 if self.dim + largest < 0 else largest

    def check(self, value):
        return rt.stack([part.check(piece) for part, piece in zip(self.cseq, value.unbind(self.dim))], self.dim)


real, positive, unit_interval = _Real(), _GreaterThan(0.0), _Interval(0.0, 1.0)
real_vector = _IndependentConstraint(real, 1)
CONSTRAINTS = {
    "Constraint": Constraint, "boolean": _Boolean(), "cat": _Cat, "corr_cholesky": _CorrCholesky(), "dependent": _Dependent(), "dependent_property": _DependentProperty,
    "greater_than": _GreaterThan, "greater_than_eq": _GreaterThanEq, "independent": _IndependentConstraint, "integer_interval": _IntegerInterval, "interval": _Interval,
    "half_open_interval": _HalfOpenInterval, "is_dependent": is_dependent, "less_than": _LessThan, "lower_cholesky": _LowerCholesky(), "lower_triangular": _LowerTriangular(),
    "MixtureSameFamilyConstraint": MixtureSameFamilyConstraint, "multinomial": _Multinomial, "nonnegative": _GreaterThanEq(0.0), "nonnegative_integer": _IntegerGreaterThan(0),
    "one_hot": _OneHot(), "positive": positive, "positive_semidefinite": _PositiveSemidefinite(), "positive_definite": _PositiveDefinite(),
    "positive_integer": _IntegerGreaterThan(1), "real": real, "real_vector": real_vector, "simplex": _Simplex(), "square": _Square(), "stack": _Stack,
    "symmetric": _Symmetric(), "unit_interval": unit_interval,
}


# Transforms


class Transform:
    """A function of tensors that knows its inverse and by how much it stretches the space.

    With `cache_size=1`, it remembers the last input and result, so that the inverse returns exactly the same."""

    bijective = False
    domain = codomain = None

    def __init__(self, cache_size=0):
        if cache_size not in (0, 1):
            raise ValueError("cache_size must be 0 or 1")
        self._cache_size, self._inv, self._known = cache_size, None, (None, None)

    def __getstate__(self):
        return {**vars(self), "_inv": None}

    @property
    def event_dim(self):
        if self.domain.event_dim == self.codomain.event_dim:
            return self.domain.event_dim
        raise ValueError("Please use either .domain.event_dim or .codomain.event_dim")

    @property
    def inv(self):
        inverse = None if self._inv is None else self._inv()
        if inverse is None:
            inverse = _InverseTransform(self)
            self._inv = weakref.ref(inverse)
        return inverse

    @property
    def sign(self):
        """1 or -1 for a function that only rises or only falls."""
        raise NotImplementedError

    def with_cache(self, cache_size=1):
        if self._cache_size == cache_size:
            return self
        if type(self).__init__ is Transform.__init__:
            return type(self)(cache_size=cache_size)
        raise NotImplementedError(f"{type(self)}.with_cache is not implemented")

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__

    def __call__(self, x):
        if self._cache_size and x is self._known[0]:
            return self._known[1]
        y = self._call(x)
        if self._cache_size:
            self._known = x, y
        return y

    def _inv_call(self, y):
        if self._cache_size and y is self._known[1]:
            return self._known[0]
        x = self._inverse(y)
        if self._cache_size:
            self._known = x, y
        return x

    def _call(self, x):
        raise NotImplementedError

    def _inverse(self, y):
        raise NotImplementedError

    def log_abs_det_jacobian(self, x, y):
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}()"

    def forward_shape(self, shape):
        """The shape of the result for an input of this shape."""
        return Size(shape)

    def inverse_shape(self, shape):
        return Size(shape)


class _InverseTransform(Transform):
    def __init__(self, transform):
        super().__init__(transform._cache_size)
        self._inv = transform

    domain = property(lambda self: self._inv.codomain)
    codomain = property(lambda self: self._inv.domain)
    bijective = property(lambda self: self._inv.bijective)
    sign = property(lambda self: self._inv.sign)
    inv = property(lambda self: self._inv)

    def __getstate__(self):
        return vars(self)

    def with_cache(self, cache_size=1):
        return self._inv.with_cache(cache_size).inv

    def __eq__(self, other):
        return isinstance(other, _InverseTransform) and self._inv == other._inv

    __hash__ = object.__hash__

    def __repr__(self):
        return f"_InverseTransform({self._inv!r})"

    def __call__(self, x):
        return self._inv._inv_call(x)

    def log_abs_det_jacobian(self, x, y):
        return -self._inv.log_abs_det_jacobian(y, x)

    def forward_shape(self, shape):
        return self._inv.inverse_shape(shape)

    def inverse_shape(self, shape):
        return self._inv.forward_shape(shape)


def widened(constraint, dims):
    """`constraint` for events of `dims` dimensions."""
    return constraint if dims == constraint.event_dim else _IndependentConstraint(constraint, dims - constraint.event_dim)


class ComposeTransform(Transform):
    """One transform after the other."""

    def __init__(self, parts, cache_size=0):
        parts = [part.with_cache(cache_size) for part in parts] if cache_size else parts
        super().__init__(cache_size)
        self.parts = parts

    def __eq__(self, other):
        return isinstance(other, ComposeTransform) and self.parts == other.parts

    __hash__ = object.__hash__

    @property
    def domain(self):
        if not self.parts:
            return real
        dims = self.parts[-1].codomain.event_dim
        for part in reversed(self.parts):
            dims = max(dims + part.domain.event_dim - part.codomain.event_dim, part.domain.event_dim)
        return widened(self.parts[0].domain, dims)

    @property
    def codomain(self):
        if not self.parts:
            return real
        dims = self.parts[0].domain.event_dim
        for part in self.parts:
            dims = max(dims + part.codomain.event_dim - part.domain.event_dim, part.codomain.event_dim)
        return widened(self.parts[-1].codomain, dims)

    bijective = property(lambda self: all(part.bijective for part in self.parts))
    sign = property(lambda self: functools.reduce(operator.mul, (part.sign for part in self.parts), 1))

    @property
    def inv(self):
        inverse = None if self._inv is None else self._inv()
        if inverse is None:
            inverse = ComposeTransform([part.inv for part in reversed(self.parts)])
            self._inv, inverse._inv = weakref.ref(inverse), weakref.ref(self)
        return inverse

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else ComposeTransform(self.parts, cache_size)

    def __call__(self, x):
        for part in self.parts:
            x = part(x)
        return x

    def log_abs_det_jacobian(self, x, y):
        if not self.parts:
            return rt.zeros_like(x)
        values = [x]
        for part in self.parts[:-1]:
            values.append(part(values[-1]))
        total, dims = 0, self.domain.event_dim
        for part, before, after in zip(self.parts, values, [*values[1:], y]):
            total = total + sum_rightmost(part.log_abs_det_jacobian(before, after), dims - part.domain.event_dim)
            dims += part.codomain.event_dim - part.domain.event_dim
        return total

    def forward_shape(self, shape):
        return functools.reduce(lambda known, part: part.forward_shape(known), self.parts, Size(shape))

    def inverse_shape(self, shape):
        return functools.reduce(lambda known, part: part.inverse_shape(known), reversed(self.parts), Size(shape))

    def __repr__(self):
        return "ComposeTransform(\n    " + ",\n    ".join(map(repr, self.parts)) + "\n)"


class IndependentTransform(Transform):
    """`base_transform`, whose last dimensions belong to one event."""

    def __init__(self, base_transform, reinterpreted_batch_ndims, cache_size=0):
        super().__init__(cache_size)
        self.base_transform, self.reinterpreted_batch_ndims = base_transform.with_cache(cache_size), reinterpreted_batch_ndims

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else IndependentTransform(self.base_transform, self.reinterpreted_batch_ndims, cache_size)

    domain = property(lambda self: _IndependentConstraint(self.base_transform.domain, self.reinterpreted_batch_ndims))
    codomain = property(lambda self: _IndependentConstraint(self.base_transform.codomain, self.reinterpreted_batch_ndims))
    bijective = property(lambda self: self.base_transform.bijective)
    sign = property(lambda self: self.base_transform.sign)

    def _call(self, x):
        if x.ndim < self.domain.event_dim:
            raise ValueError("Too few dimensions on input")
        return self.base_transform(x)

    def _inverse(self, y):
        if y.ndim < self.codomain.event_dim:
            raise ValueError("Too few dimensions on input")
        return self.base_transform.inv(y)

    def log_abs_det_jacobian(self, x, y):
        return sum_rightmost(self.base_transform.log_abs_det_jacobian(x, y), self.reinterpreted_batch_ndims)

    def __repr__(self):
        return f"IndependentTransform({self.base_transform!r}, {self.reinterpreted_batch_ndims})"

    def forward_shape(self, shape):
        return self.base_transform.forward_shape(shape)

    def inverse_shape(self, shape):
        return self.base_transform.inverse_shape(shape)


class ReshapeTransform(Transform):
    bijective = True

    def __init__(self, in_shape, out_shape, cache_size=0):
        self.in_shape, self.out_shape = Size(in_shape), Size(out_shape)
        if math.prod(self.in_shape) != math.prod(self.out_shape):
            raise ValueError("in_shape, out_shape have different numbers of elements")
        super().__init__(cache_size)

    domain = property(lambda self: _IndependentConstraint(real, len(self.in_shape)))
    codomain = property(lambda self: _IndependentConstraint(real, len(self.out_shape)))

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else ReshapeTransform(self.in_shape, self.out_shape, cache_size)

    def _call(self, x):
        return x.reshape((*x.shape[: x.ndim - len(self.in_shape)], *self.out_shape))

    def _inverse(self, y):
        return y.reshape((*y.shape[: y.ndim - len(self.out_shape)], *self.in_shape))

    def log_abs_det_jacobian(self, x, y):
        return x.new_zeros(tuple(x.shape[: x.ndim - len(self.in_shape)]))

    def changed(self, shape, old, new):
        if len(shape) < len(old):
            raise ValueError("Too few dimensions on input")
        cut = len(shape) - len(old)
        if tuple(shape[cut:]) != tuple(old):
            raise ValueError(f"Shape mismatch: expected {Size(shape[cut:])} but got {old}")
        return Size((*shape[:cut], *new))

    def forward_shape(self, shape):
        return self.changed(shape, self.in_shape, self.out_shape)

    def inverse_shape(self, shape):
        return self.changed(shape, self.out_shape, self.in_shape)


class SameType(Transform):
    """Two objects of such a class or its subclasses are equal, because they have no settings."""

    def __eq__(self, other):
        return isinstance(other, next(kind for kind in type(self).__mro__ if kind.__module__ == __name__))

    __hash__ = object.__hash__


class ExpTransform(SameType):
    domain, codomain, bijective, sign = real, positive, True, 1

    def _call(self, x):
        return x.exp()

    def _inverse(self, y):
        return y.log()

    def log_abs_det_jacobian(self, x, y):
        return x


class PowerTransform(Transform):
    domain, codomain, bijective = positive, positive, True

    def __init__(self, exponent, cache_size=0):
        super().__init__(cache_size)
        (self.exponent,) = broadcast_all(exponent)

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else PowerTransform(self.exponent, cache_size)

    sign = property(lambda self: self.exponent.sign())

    def __eq__(self, other):
        return isinstance(other, PowerTransform) and bool((self.exponent == other.exponent).all())

    __hash__ = object.__hash__

    def _call(self, x):
        return x**self.exponent

    def _inverse(self, y):
        return y ** (1 / self.exponent)

    def log_abs_det_jacobian(self, x, y):
        return (self.exponent * y / x).abs().log()

    def forward_shape(self, shape):
        return Size(broadcast_shapes(shape, self.exponent.shape))

    inverse_shape = forward_shape


def clipped_sigmoid(x):
    limits = rt.finfo(x.dtype)
    return rt.sigmoid(x).clamp(limits.tiny, 1.0 - limits.eps)


def softplus(x):
    return rt.nn.functional.softplus(x)


class SigmoidTransform(SameType):
    domain, codomain, bijective, sign = real, unit_interval, True, 1

    def _call(self, x):
        return clipped_sigmoid(x)

    def _inverse(self, y):
        limits = rt.finfo(y.dtype)
        y = y.clamp(limits.tiny, 1.0 - limits.eps)
        return y.log() - (-y).log1p()

    def log_abs_det_jacobian(self, x, y):
        return -softplus(-x) - softplus(x)


class SoftplusTransform(SameType):
    domain, codomain, bijective, sign = real, positive, True, 1

    def _call(self, x):
        return softplus(x)

    def _inverse(self, y):
        return (-(-y).expm1()).log() + y

    def log_abs_det_jacobian(self, x, y):
        return -softplus(-x)


def tanh_slope(x):
    """The logarithm of the derivative of `tanh`, also where that is almost 0."""
    return 2.0 * (math.log(2.0) - x - softplus(-2.0 * x))


class TanhTransform(SameType):
    domain, codomain, bijective, sign = real, _Interval(-1.0, 1.0), True, 1

    def _call(self, x):
        return x.tanh()

    def _inverse(self, y):
        return y.atanh()

    def log_abs_det_jacobian(self, x, y):
        return tanh_slope(x)


class AbsTransform(SameType):
    domain, codomain = real, positive

    def _call(self, x):
        return x.abs()

    def _inverse(self, y):
        return y


class AffineTransform(Transform):
    """`loc + scale * x`"""

    bijective = True

    def __init__(self, loc, scale, event_dim=0, cache_size=0):
        super().__init__(cache_size)
        self.loc, self.scale, self._event_dim = loc, scale, event_dim

    event_dim = property(lambda self: self._event_dim)
    domain = codomain = property(lambda self: widened(real, self._event_dim))

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else AffineTransform(self.loc, self.scale, self._event_dim, cache_size)

    def __eq__(self, other):
        def same(a, b):
            both = isinstance(a, numbers.Number) and isinstance(b, numbers.Number)
            return a == b if both else bool(rt.all(tensor(a == b) if isinstance(a == b, bool) else a == b))

        return isinstance(other, AffineTransform) and same(self.loc, other.loc) and same(self.scale, other.scale)

    __hash__ = object.__hash__

    @property
    def sign(self):
        if isinstance(self.scale, Tensor):
            return self.scale.sign()
        return (float(self.scale) > 0) - (float(self.scale) < 0)

    def _call(self, x):
        return self.loc + self.scale * x

    def _inverse(self, y):
        return (y - self.loc) / self.scale

    def log_abs_det_jacobian(self, x, y):
        shape = tuple(x.shape)
        result = self.scale.abs().log() if isinstance(self.scale, Tensor) else rt.full_like(x, math.log(abs(self.scale)))
        if self._event_dim:
            result = result.reshape((*result.shape[: max(result.ndim - self._event_dim, 0)], -1)).sum(-1)
            shape = shape[: len(shape) - self._event_dim]
        return result.expand(shape)

    def forward_shape(self, shape):
        return Size(broadcast_shapes(shape, *(value.shape for value in (self.loc, self.scale) if isinstance(value, Tensor))))

    inverse_shape = forward_shape


class CorrCholeskyTransform(Transform):
    """Any numbers to the Cholesky factor of a matrix of correlations: each row has the length 1."""

    domain, codomain, bijective = real_vector, _CorrCholesky(), True

    def _call(self, x):
        x = x.tanh()
        eps = rt.finfo(x.dtype).eps
        r = vec_to_tril_matrix(x.clamp(-1 + eps, 1 - eps), -1)
        # What the numbers before leave of the length.
        rest = (1 - r * r).sqrt().cumprod(-1)
        r = r + rt.eye(r.shape[-1], dtype=r.dtype)
        return r * rt.nn.functional.pad(rest[..., :-1], [1, 0], value=1)

    def _inverse(self, y):
        rest = 1 - (y * y).cumsum(-1)
        rest = rt.nn.functional.pad(rest[..., :-1], [1, 0], value=1)
        t = tril_matrix_to_vec(y, -1) / tril_matrix_to_vec(rest, -1).sqrt()
        return (t.log1p() - (-t).log1p()) / 2

    def log_abs_det_jacobian(self, x, y):
        rest = tril_matrix_to_vec(1 - (y * y).cumsum(-1), -2)
        return 0.5 * rest.log().sum(-1) + tanh_slope(x).sum(-1)

    def forward_shape(self, shape):
        if len(shape) < 1:
            raise ValueError("Too few dimensions on input")
        n = round((0.25 + 2 * shape[-1]) ** 0.5 + 0.5)
        if n * (n - 1) // 2 != shape[-1]:
            raise ValueError("Input is not a flattened lower-diagonal number")
        return Size((*shape[:-1], n, n))

    def inverse_shape(self, shape):
        if len(shape) < 2:
            raise ValueError("Too few dimensions on input")
        if shape[-2] != shape[-1]:
            raise ValueError("Input is not square")
        return Size((*shape[:-2], shape[-1] * (shape[-1] - 1) // 2))


class SoftmaxTransform(SameType):
    domain, codomain = real_vector, _Simplex()

    def _call(self, x):
        return rt.softmax(x, -1)

    def _inverse(self, y):
        return y.log()

    def forward_shape(self, shape):
        if len(shape) < 1:
            raise ValueError("Too few dimensions on input")
        return Size(shape)

    inverse_shape = forward_shape


class StickBreakingTransform(SameType):
    """Each number says how much to break off from the rest of a stick of length 1. The last part is what is left."""

    domain, codomain, bijective = real_vector, _Simplex(), True

    def start(self, x):
        """Moves the numbers so that 0 gives equal parts."""
        return rt.arange(x.shape[-1], 0, -1, dtype=x.dtype).log()

    def _call(self, x):
        z = clipped_sigmoid(x - self.start(x))
        pad = rt.nn.functional.pad
        return pad(z, [0, 1], value=1) * pad((1 - z).cumprod(-1), [1, 0], value=1)

    def _inverse(self, y):
        parts = y[..., :-1]
        rest = (1 - parts.cumsum(-1)).clamp(min=rt.finfo(y.dtype).tiny)
        return parts.log() - rest.log() + self.start(parts)

    def log_abs_det_jacobian(self, x, y):
        x = x - self.start(x)
        return (-x + rt.nn.functional.logsigmoid(x) + y[..., :-1].log()).sum(-1)

    def forward_shape(self, shape):
        if len(shape) < 1:
            raise ValueError("Too few dimensions on input")
        return Size((*shape[:-1], shape[-1] + 1))

    def inverse_shape(self, shape):
        if len(shape) < 1:
            raise ValueError("Too few dimensions on input")
        return Size((*shape[:-1], shape[-1] - 1))


def with_diagonal(matrix, function):
    """The lower triangle, with `function` of the diagonal."""
    return matrix.tril(-1) + function(matrix.diagonal(dim1=-2, dim2=-1)).diag_embed()


class LowerCholeskyTransform(SameType):
    domain, codomain = _IndependentConstraint(real, 2), _LowerCholesky()

    def _call(self, x):
        return with_diagonal(x, rt.exp)

    def _inverse(self, y):
        return with_diagonal(y, rt.log)


class PositiveDefiniteTransform(SameType):
    domain, codomain = _IndependentConstraint(real, 2), _PositiveDefinite()

    def _call(self, x):
        lower = with_diagonal(x, rt.exp)
        return lower @ lower.mT

    def _inverse(self, y):
        return with_diagonal(rt.linalg.cholesky(y), rt.log)


def checked_transforms(tseq, cache_size):
    if not all(isinstance(part, Transform) for part in tseq):
        raise AssertionError("tseq must be a sequence of transforms")
    return [part.with_cache(cache_size) for part in tseq] if cache_size else list(tseq)


class CatTransform(Transform):
    """Another transform for each part along `dim`, with these lengths."""

    def __init__(self, tseq, dim=0, lengths=None, cache_size=0):
        self.transforms = checked_transforms(tseq, cache_size)
        super().__init__(cache_size)
        self.lengths = [1] * len(self.transforms) if lengths is None else list(lengths)
        if len(self.lengths) != len(self.transforms):
            raise AssertionError("lengths must have one number for each transform")
        self.dim = dim

    event_dim = property(lambda self: max(part.event_dim for part in self.transforms))
    length = property(lambda self: sum(self.lengths))
    bijective = property(lambda self: all(part.bijective for part in self.transforms))
    domain = property(lambda self: _Cat([part.domain for part in self.transforms], self.dim, self.lengths))
    codomain = property(lambda self: _Cat([part.codomain for part in self.transforms], self.dim, self.lengths))

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else CatTransform(self.transforms, self.dim, self.lengths, cache_size)

    def pieces(self, value):
        if not -value.ndim <= self.dim < value.ndim or value.shape[self.dim] != self.length:
            raise AssertionError(f"dimension {self.dim} must have the length {self.length}")
        return zip(self.transforms, value.split(self.lengths, self.dim))

    def _call(self, x):
        return rt.cat([part(piece) for part, piece in self.pieces(x)], self.dim)

    def _inverse(self, y):
        return rt.cat([part.inv(piece) for part, piece in self.pieces(y)], self.dim)

    def log_abs_det_jacobian(self, x, y):
        changes = []
        for (part, before), (_, after) in zip(self.pieces(x), self.pieces(y)):
            change = part.log_abs_det_jacobian(before, after)
            changes.append(sum_rightmost(change, self.event_dim - part.event_dim) if part.event_dim < self.event_dim else change)
        dim = self.dim if self.dim < 0 else self.dim - x.ndim
        dim += self.event_dim
        return rt.cat(changes, dim) if dim < 0 else sum(changes)


class StackTransform(Transform):
    """Another transform for each position of `dim`."""

    def __init__(self, tseq, dim=0, cache_size=0):
        self.transforms, self.dim = checked_transforms(tseq, cache_size), dim
        super().__init__(cache_size)

    bijective = property(lambda self: all(part.bijective for part in self.transforms))
    domain = property(lambda self: _Stack([part.domain for part in self.transforms], self.dim))
    codomain = property(lambda self: _Stack([part.codomain for part in self.transforms], self.dim))

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else StackTransform(self.transforms, self.dim, cache_size)

    def pieces(self, value):
        if not -value.ndim <= self.dim < value.ndim or value.shape[self.dim] != len(self.transforms):
            raise AssertionError(f"dimension {self.dim} must have the length {len(self.transforms)}")
        return zip(self.transforms, value.unbind(self.dim))

    def _call(self, x):
        return rt.stack([part(piece) for part, piece in self.pieces(x)], self.dim)

    def _inverse(self, y):
        return rt.stack([part.inv(piece) for part, piece in self.pieces(y)], self.dim)

    def log_abs_det_jacobian(self, x, y):
        return rt.stack([part.log_abs_det_jacobian(before, after) for (part, before), (_, after) in zip(self.pieces(x), self.pieces(y))], self.dim)


class CumulativeDistributionTransform(Transform):
    """A sample to the share of `distribution` below it."""

    bijective, codomain, sign = True, unit_interval, 1

    def __init__(self, distribution, cache_size=0):
        super().__init__(cache_size)
        self.distribution = distribution

    domain = property(lambda self: self.distribution.support)

    def _call(self, x):
        return self.distribution.cdf(x)

    def _inverse(self, y):
        return self.distribution.icdf(y)

    def log_abs_det_jacobian(self, x, y):
        return self.distribution.log_prob(x)

    def with_cache(self, cache_size=1):
        return self if self._cache_size == cache_size else CumulativeDistributionTransform(self.distribution, cache_size)


identity_transform = ComposeTransform([])


# From constraints to transforms


class ConstraintRegistry:
    """Finds a transform from all real numbers to those that a constraint allows."""

    def __init__(self):
        self._registry = {}

    def register(self, constraint, factory=None):
        if factory is None:
            return lambda factory: self.register(constraint, factory)
        kind = type(constraint) if isinstance(constraint, Constraint) else constraint
        if not isinstance(kind, type) or not issubclass(kind, Constraint):
            raise TypeError(f"Expected constraint to be either a Constraint subclass or instance, but got {constraint}")
        self._registry[kind] = factory
        return factory

    def __call__(self, constraint):
        if type(constraint) not in self._registry:
            raise NotImplementedError(f"Cannot transform {type(constraint).__name__} constraints")
        return self._registry[type(constraint)](constraint)


biject_to, transform_to = ConstraintRegistry(), ConstraintRegistry()


def to_interval(constraint):
    low, high = constraint.lower_bound, constraint.upper_bound
    if isinstance(low, numbers.Number) and isinstance(high, numbers.Number) and low == 0 and high == 1:
        return SigmoidTransform()
    return ComposeTransform([SigmoidTransform(), AffineTransform(low, high - low)])


for registry in (biject_to, transform_to):
    registry.register(_Real, lambda constraint: identity_transform)
    registry.register(_IndependentConstraint, lambda constraint, find=registry: IndependentTransform(find(constraint.base_constraint), constraint.reinterpreted_batch_ndims))
    for kind in (_GreaterThan, _GreaterThanEq):
        registry.register(kind, lambda constraint: ComposeTransform([ExpTransform(), AffineTransform(constraint.lower_bound, 1)]))
    registry.register(_LessThan, lambda constraint: ComposeTransform([ExpTransform(), AffineTransform(constraint.upper_bound, -1)]))
    registry.register(_Interval, to_interval)
    registry.register(_HalfOpenInterval, to_interval)
    registry.register(_CorrCholesky, lambda constraint: CorrCholeskyTransform())
    registry.register(_Cat, lambda constraint, find=registry: CatTransform([find(part) for part in constraint.cseq], constraint.dim, constraint.lengths))
    registry.register(_Stack, lambda constraint, find=registry: StackTransform([find(part) for part in constraint.cseq], constraint.dim))
biject_to.register(_Simplex, lambda constraint: StickBreakingTransform())
transform_to.register(_Simplex, lambda constraint: SoftmaxTransform())
transform_to.register(_LowerCholesky, lambda constraint: LowerCholeskyTransform())
transform_to.register(_PositiveSemidefinite, lambda constraint: PositiveDefiniteTransform())
transform_to.register(_PositiveDefinite, lambda constraint: PositiveDefiniteTransform())
TRANSFORMS = {name: value for name, value in globals().items() if name.endswith("Transform") and not name.startswith("_")}
TRANSFORMS["identity_transform"] = identity_transform
