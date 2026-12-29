"""`rustorch.nn.utils`, more starting weights, and calls with other parameters."""

import contextlib
import copy
import enum
import functools
import math
import numbers

import rustorch._native as rt
from rustorch._layers import HOOKS, Module, every_module, in_place, own_tensors
from rustorch._modules import is_lazy
from rustorch._tensors import Tensor, no_grad, submodule, tensor

nn = rt.nn
F = nn.functional


# rustorch.nn.init


def orthogonal_columns(matrix):
    """The Q of a QR decomposition whose R has a positive diagonal, for matrices that are not wider than high."""
    Q, R = rt.linalg.qr(matrix)
    return Q * R.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)


@in_place
def orthogonal_(tensor, gain=1):
    """Rows or columns that are orthogonal to each other."""
    if tensor.ndim < 2:
        raise ValueError("Only tensors with 2 or more dimensions are supported")
    if tensor.numel():
        rows = tensor.shape[0]
        flat = rt.zeros(rows, tensor.numel() // rows, dtype=tensor.dtype).normal_().double()
        wide = flat.shape[1] > rows
        result = orthogonal_columns(flat.t() if wide else flat)
        tensor.copy_((result.t() if wide else result).reshape(*tensor.shape) * gain)


@in_place
def sparse_(tensor, sparsity, std=0.01):
    """Normal numbers, and zeros at random places of each column."""
    if tensor.ndim != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    rows, columns = tensor.shape
    tensor.normal_(0, std)
    for column in range(columns):
        tensor[rt.randperm(rows)[: math.ceil(sparsity * rows)], column] = 0


# Gradients


def listed(tensors):
    return [tensors] if isinstance(tensors, Tensor) else list(tensors)


def get_total_norm(tensors, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    tensors = listed(tensors)
    if not tensors:
        return tensor(0.0)
    total = rt.stack([part.norm(norm_type) for part in tensors]).norm(norm_type)
    if error_if_nonfinite and not bool(total.isfinite()):
        raise RuntimeError(f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, so it cannot be clipped")
    return total


def clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=None):
    factor = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
    with no_grad():
        for parameter in listed(parameters):
            if parameter.grad is not None:
                parameter.grad.mul_(factor.to(parameter.grad.dtype))


def clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    parameters = listed(parameters)
    total = get_total_norm([parameter.grad for parameter in parameters if parameter.grad is not None], norm_type, error_if_nonfinite)
    clip_grads_with_norm_(parameters, max_norm, total)
    return total


# Normalized weights, computed before each call


def is_transposed(module):
    return isinstance(module, nn.ConvTranspose2d)  # `ConvTranspose1d` and `ConvTranspose3d` belong to it.


def norm_except(weight, dim):
    return weight.norm(2) if dim == -1 else weight.norm(2, [other for other in range(weight.ndim) if other != dim % weight.ndim], True)


def scaled(length, direction, dim):
    """Also `rustorch._weight_norm`, but with the length first."""
    return direction * (length / norm_except(direction, dim))


def as_matrix(weight, dim):
    return weight.movedim(dim, 0).flatten(1)


class BeforeCall:
    """Computes the attribute `name` of a module before each call."""

    def __init__(self, name):
        self.name = name

    def __call__(self, module, inputs):
        setattr(module, self.name, self.compute(module))


def hooks_before(module, kind, name):
    """The hooks of this kind for one attribute, each with the function that takes it away."""
    hooks = {} if module._hooks is None else module._hooks[HOOKS.index("before")]
    return [(functools.partial(hooks.pop, key), hook) for key, (hook, *_) in hooks.items() if isinstance(hook, kind) and hook.name == name]


def parameter_of(module, name, kind):
    if hooks_before(module, kind, name):
        raise RuntimeError(f"Cannot register two {kind.__name__} hooks on the same parameter {name}")
    weight = module._parameters.get(name)
    if weight is None:
        raise ValueError(f"`{kind.__name__}` cannot be applied as parameter `{name}` is None")
    if is_lazy(weight):
        raise ValueError(f"The module passed to `{kind.__name__}` can't have uninitialized parameters. Make sure to run the dummy forward before")
    return weight


def remover(kind):
    def remove(module, name="weight"):
        for remove_hook, hook in hooks_before(module, kind, name):
            hook.finish(module)
            remove_hook()
            return module
        raise ValueError(f"{kind.__name__} of '{name}' not found in {module}")

    return remove


class WeightNorm(BeforeCall):
    def __init__(self, name, dim):
        super().__init__(name)
        self.dim = -1 if dim is None else dim

    def compute(self, module):
        return scaled(getattr(module, f"{self.name}_g"), getattr(module, f"{self.name}_v"), self.dim)

    def finish(self, module):
        weight = self.compute(module).detach()
        for name in (self.name, f"{self.name}_g", f"{self.name}_v"):
            delattr(module, name)
        module.register_parameter(self.name, nn.Parameter(weight))


def weight_norm(module, name="weight", dim=0):
    """Learns the length and the direction of a weight separately."""
    weight, hook = parameter_of(module, name, WeightNorm), WeightNorm(name, dim)
    delattr(module, name)
    module.register_parameter(f"{name}_g", nn.Parameter(norm_except(weight.detach(), hook.dim)))
    module.register_parameter(f"{name}_v", nn.Parameter(weight.detach()))
    hook(module, None)
    module.register_forward_pre_hook(hook)
    return module


def power_iteration(matrix, u, v, count, eps, first):
    """Brings `u` and `v` closer to the directions in which the matrix stretches the most."""
    with no_grad():
        for _ in range(count):
            for part in (first, "v" if first == "u" else "u"):
                if part == "v":
                    v.copy_(F.normalize(matrix.t() @ u, dim=0, eps=eps))
                else:
                    u.copy_(F.normalize(matrix @ v, dim=0, eps=eps))
    return u.clone(), v.clone()


def random_direction(size, eps, dtype):
    return F.normalize(rt.zeros(size, dtype=dtype).normal_(), dim=0, eps=eps)


class SpectralNorm(BeforeCall):
    def __init__(self, name, count, dim, eps):
        if count <= 0:
            raise ValueError(f"Expected n_power_iterations to be positive, but got n_power_iterations={count}")
        super().__init__(name)
        self.count, self.dim, self.eps = count, dim, eps

    def compute(self, module, learn=None):
        weight, u, v = (getattr(module, f"{self.name}_{part}") for part in ("orig", "u", "v"))
        matrix = as_matrix(weight, self.dim)
        u, v = power_iteration(matrix.detach(), u, v, self.count if (module.training if learn is None else learn) else 0, self.eps, "v")
        return weight / u.dot(matrix @ v)

    def finish(self, module):
        weight = self.compute(module, False).detach()
        for name in (self.name, *(f"{self.name}_{part}" for part in ("orig", "u", "v"))):
            delattr(module, name)
        module.register_parameter(self.name, nn.Parameter(weight))


def spectral_norm(module, name="weight", n_power_iterations=1, eps=1e-12, dim=None):
    """Divides a weight by the largest factor by which it can stretch a vector."""
    weight = parameter_of(module, name, SpectralNorm)
    hook = SpectralNorm(name, n_power_iterations, (1 if is_transposed(module) else 0) if dim is None else dim, eps)
    sizes = as_matrix(weight.detach(), hook.dim).shape
    u, v = (random_direction(size, eps, weight.dtype) for size in sizes)
    delattr(module, name)
    module.register_parameter(f"{name}_orig", weight)
    setattr(module, name, weight.detach())
    module.register_buffer(f"{name}_u", u)
    module.register_buffer(f"{name}_v", v)
    module.register_forward_pre_hook(hook)
    return module


# rustorch.nn.utils.parametrize

CACHE, CACHING = {}, []


@contextlib.contextmanager
def cached():
    """Inside, each parametrized tensor is only computed once."""
    CACHING.append(True)
    try:
        yield
    finally:
        CACHING.pop()
        if not CACHING:
            CACHE.clear()


def register_tensor(module, name, value):
    (module.register_parameter if isinstance(value, nn.Parameter) else module.register_buffer)(name, value)


def check_same(name, new, old):
    if not isinstance(new, Tensor):
        raise ValueError(f"A parametrization must return a tensor. Got {type(new).__name__}.")
    for what in ("dtype", "shape"):
        if getattr(new, what) != getattr(old, what):
            raise ValueError(
                f"Registering a parametrization may not change the {what} of the tensor, unless the `unsafe` flag is enabled.\n"
                f"{name}.{what}: {getattr(old, what)}\nparametrized {what}: {getattr(new, what)}"
            )


class ParametrizationList(nn.ModuleList):
    """The functions that compute a tensor, and the parameters from which they do it."""

    def __init__(self, modules, original, unsafe=False):
        modules = list(modules)
        if not modules:
            raise ValueError("ParametrizationList requires one or more modules.")
        super().__init__(modules)
        self.unsafe, old = unsafe, original.detach().clone()
        new = self.inverse(original.detach(), strict=False)
        if not isinstance(new, (Tensor, tuple, list)):
            raise ValueError(f"'right_inverse' must return a Tensor or a Sequence of tensors (list, tuple...). Got {type(new).__name__}")
        self.is_tensor = isinstance(new, Tensor)
        self.ntensors = 1 if self.is_tensor else len(new)
        if self.is_tensor:
            if new.dtype != original.dtype:
                raise ValueError(f"When `right_inverse` outputs one tensor, it may not change the dtype.\noriginal.dtype: {original.dtype}\nright_inverse(original).dtype: {new.dtype}")
            original._become(new)
            register_tensor(self, "original", original)
        else:
            for index, part in enumerate(new):
                if not isinstance(part, Tensor):
                    raise ValueError(f"'right_inverse' must return a Tensor or a Sequence of tensors (list, tuple...). Got element {index} of the sequence with type {type(part).__name__}.")
                part = part.detach()
                register_tensor(self, f"original{index}", nn.Parameter(part, original.requires_grad) if isinstance(original, nn.Parameter) else part)
        if not unsafe:
            check_same("original", self(), old)

    def inverse(self, value, strict):
        with no_grad():
            for module in reversed(list(self)):
                if hasattr(module, "right_inverse"):
                    try:
                        value = module.right_inverse(value)
                    except NotImplementedError:
                        if strict:
                            raise
                elif strict:
                    raise RuntimeError(f"parametrization {type(module).__name__} does not implement right_inverse.")
        return value

    def right_inverse(self, value):
        """Changes the parameters so that the result becomes `value`."""
        new = self.inverse(value.detach(), strict=True)
        new = [new] if self.is_tensor else list(new)
        olds = [self.original] if self.is_tensor else [getattr(self, f"original{index}") for index in range(self.ntensors)]
        if len(new) != len(olds):
            raise ValueError(f"'right_inverse' must return a sequence of tensors of length {self.ntensors}. Got a sequence of length {len(new)}.")
        for old, part in zip(olds, new):
            if not isinstance(part, Tensor) or part.dtype != old.dtype:
                raise ValueError(f"`right_inverse` should return tensors of the dtype {old.dtype}, but got {getattr(part, 'dtype', type(part).__name__)}")
            old._become(part.detach().clone())

    def forward(self):
        first, *others = self
        value = first(self.original) if self.is_tensor else first(*(getattr(self, f"original{index}") for index in range(self.ntensors)))
        for module in others:
            value = module(value)
        return value


def no_pickle(self, *protocol):
    raise RuntimeError("Serialization of parametrized modules is only supported through state_dict().")


def copied(self, memo):
    """A deep copy, whose class is its own, because it has the computed tensors as properties."""
    result = type(self).__new__(type(self))
    memo[id(self)] = result
    result.__setstate__(copy.deepcopy(Module.__reduce__(self)[2], memo))
    result.__class__ = type(type(self).__name__, type(self).__bases__, dict(own_attributes(type(self))))
    return result


def own_attributes(kind):
    return {name: value for name, value in vars(kind).items() if name not in ("__dict__", "__weakref__")}


def computed(name):
    def read(self):
        if not CACHING:
            return self.parametrizations[name]()
        key = id(self), name
        if key not in CACHE:
            CACHE[key] = self.parametrizations[name]()
        return CACHE[key]

    return property(read, lambda self, value: self.parametrizations[name].right_inverse(value))


def is_parametrized(module, tensor_name=None):
    found = module._members.get("parametrizations")
    return isinstance(found, nn.ModuleDict) and (len(found) > 0 if tensor_name is None else tensor_name in found)


def register_parametrization(module, tensor_name, parametrization, *, unsafe=False):
    """From now on, `module.<tensor_name>` is computed by the module `parametrization` from another parameter."""
    parametrization.train(module.training)
    if is_parametrized(module, tensor_name):
        if not unsafe:
            old = getattr(module, tensor_name)
            check_same(f"module.{tensor_name}", parametrization(old), old)
        parts = module.parametrizations[tensor_name]
        parts.append(parametrization)
        parts.unsafe |= unsafe
    elif tensor_name in module._parameters or tensor_name in module._buffers:
        parts = ParametrizationList([parametrization], getattr(module, tensor_name), unsafe)
        delattr(module, tensor_name)
        if not is_parametrized(module):
            kind = type(module)
            module.__class__ = type(f"Parametrized{kind.__name__}", (kind,), {"__reduce__": no_pickle, "__reduce_ex__": no_pickle, "__deepcopy__": copied})
            module.parametrizations = nn.ModuleDict()
        setattr(type(module), tensor_name, computed(tensor_name))
        module.parametrizations._members[tensor_name] = parts
    else:
        raise ValueError(f"Module '{module}' does not have a parameter, a buffer, or a parametrized element with name '{tensor_name}'")
    return module


def remove_parametrizations(module, tensor_name, leave_parametrized=True):
    if not is_parametrized(module, tensor_name):
        raise ValueError(f"Module {module} does not have a parametrization on {tensor_name}")
    parts = module.parametrizations[tensor_name]
    if not parts.is_tensor and not leave_parametrized:
        raise ValueError("Cannot leave unparametrized (`leave_parametrized=False`) a tensor that is parametrized in terms of a sequence of tensors.")
    value = getattr(module, tensor_name)
    if parts.is_tensor:
        original = parts.original
        if leave_parametrized:
            original._become(value.detach().clone())
    else:
        original = nn.Parameter(value.detach()) if value.requires_grad else value
    delattr(type(module), tensor_name)
    del module.parametrizations._members[tensor_name]
    register_tensor(module, tensor_name, original)
    if not is_parametrized(module):
        del module.parametrizations
        module.__class__ = type(module).__bases__[0]
    return module


class Orthogonal(nn.Module):
    """Makes the columns of a matrix, or the rows of a wide one, orthogonal to each other and of length 1.

    With a `base`, the parameters say how to turn it, and start at the position of no turn."""

    def __init__(self, weight, method, use_trivialization):
        super().__init__()
        self.shape, self.method, self.based = weight.shape, method, use_trivialization
        if use_trivialization:
            self.register_buffer("base", None)

    def forward(self, X):
        wide = X.shape[-2] < X.shape[-1]
        X = X.mT if wide else X
        n, k = X.shape[-2:]
        if self.method == "householder":
            vectors = X.tril(-1)
            Q = rt.linalg.householder_product(vectors, 2 / (1 + vectors.square().sum(-2)))
            Q = Q * X.detach().diagonal(dim1=-2, dim2=-1).int().unsqueeze(-2)  # Only signs, which do not change.
        else:
            X = X.tril()
            X = rt.cat([X, X.new_zeros(*X.shape[:-1], n - k)], -1) if n > k else X
            A = X - X.mT
            one = rt.eye(n, dtype=A.dtype)
            Q = rt.linalg.matrix_exp(A) if self.method == "matrix_exp" else rt.linalg.solve(one - A / 2, (one + A / 2).expand(*A.shape))
            Q = Q[..., :k]
        Q = self.base @ Q if self.based else Q
        return Q.mT if wide else Q

    def right_inverse(self, Q):
        if Q.shape != self.shape:
            raise ValueError(f"Expected a matrix or batch of matrices of shape {self.shape}. Got a tensor of shape {Q.shape}.")
        start = Q.detach()
        wide = Q.shape[-2] < Q.shape[-1]
        Q = start.mT if wide else start
        n, k = Q.shape[-2:]
        if not self.based:
            if self.method != "householder":
                raise NotImplementedError("It is not possible to assign to the matrix exponential or the Cayley parametrizations when use_trivialization=False.")
            vectors, factors = rt.geqrf(Q)
            signs = vectors.diagonal(dim1=-2, dim2=-1).sign()
            signs = rt.where(factors == 0, -signs, signs)  # Without a reflection, the sign is the other one.
            result = vectors.tril(-1) + vectors.triu(1) + rt.cat([rt.diag_embed(signs), signs.new_zeros(*signs.shape[:-1], n - k, k)], -2)
            return result.mT.contiguous() if wide else result
        if n > k:  # More columns, up to a square matrix.
            Q = orthogonal_columns(rt.cat([Q, rt.randn(*Q.shape[:-2], n, n - k, dtype=Q.dtype)], -1))
        else:
            errors = (Q.mT @ Q - rt.eye(n, dtype=Q.dtype)).norm(2, (-2, -1))
            Q = Q.clone() if bool((errors < 10 * n * rt.finfo(Q.dtype).eps).all()) else orthogonal_columns(Q)
        self.base = Q
        result = rt.zeros_like(start)
        result.diagonal(dim1=-2, dim2=-1).fill_(-1.0)
        return result


def new_orthogonal(module, name="weight", orthogonal_map=None, *, use_trivialization=True):
    weight = getattr(module, name, None)
    if not isinstance(weight, Tensor):
        raise ValueError(f"Module '{module}' has no parameter or buffer with name '{name}'")
    if weight.ndim < 2:
        raise ValueError(f"Expected a matrix or batch of matrices. Got a tensor of {weight.ndim} dimensions.")
    if orthogonal_map is None:
        orthogonal_map = "matrix_exp" if weight.shape[-2] == weight.shape[-1] else "householder"
    if orthogonal_map not in ("matrix_exp", "cayley", "householder"):
        raise ValueError(f'orthogonal_map has to be one of "matrix_exp", "cayley", "householder". Got: {orthogonal_map}')
    return register_parametrization(module, name, Orthogonal(weight, orthogonal_map, use_trivialization), unsafe=True)


def type_before_parametrizations(module):
    return type(module).__bases__[0] if is_parametrized(module) else type(module)


def transfer_parametrizations_and_params(from_module, to_module, tensor_name=None):
    if is_parametrized(from_module):
        for name in from_module.parametrizations if tensor_name is None else [tensor_name]:
            if not hasattr(to_module, name):
                setattr(to_module, name, nn.Parameter(getattr(from_module, name).detach()))
            source = from_module.parametrizations[name]
            for part in source:
                register_parametrization(to_module, name, part)
            for key, value in own_tensors(source, False) + own_tensors(source, True):
                setattr(to_module.parametrizations[name], key, value)
    return to_module


class _WeightNorm(Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = -1 if dim is None else dim

    def forward(self, weight_g, weight_v):
        return scaled(weight_g, weight_v, self.dim)

    def right_inverse(self, weight):
        return norm_except(weight, self.dim), weight


class _SpectralNorm(Module):
    def __init__(self, weight, n_power_iterations=1, dim=0, eps=1e-12):
        super().__init__()
        if not -weight.ndim <= dim < weight.ndim:
            raise IndexError(f"Dimension out of range (expected to be in range of [-{weight.ndim}, {weight.ndim - 1}] but got {dim})")
        if n_power_iterations <= 0:
            raise ValueError(f"Expected n_power_iterations to be positive, but got n_power_iterations={n_power_iterations}")
        self.dim, self.eps, self.n_power_iterations = dim % weight.ndim, eps, n_power_iterations
        if weight.ndim > 1:
            matrix = as_matrix(weight.detach(), self.dim)
            for name, size in zip(("_u", "_v"), matrix.shape):
                self.register_buffer(name, rt.zeros(size, dtype=weight.dtype).normal_())
            for part in (self._u, self._v):
                part.copy_(F.normalize(part, dim=0, eps=eps))
            power_iteration(matrix, self._u, self._v, 15, eps, "u")

    def forward(self, weight):
        if weight.ndim == 1:
            return F.normalize(weight, dim=0, eps=self.eps)
        matrix = as_matrix(weight, self.dim)
        u, v = power_iteration(matrix.detach(), self._u, self._v, self.n_power_iterations if self.training else 0, self.eps, "u")
        return weight / u.dot(matrix @ v)

    def right_inverse(self, value):
        return value


def checked_tensor(module, name):
    if not isinstance(getattr(module, name, None), Tensor):
        raise ValueError(f"Module '{module}' has no parameter or buffer with name '{name}'")
    return getattr(module, name)


def new_weight_norm(module, name="weight", dim=0):
    checked_tensor(module, name)
    return register_parametrization(module, name, _WeightNorm(dim), unsafe=True)


def new_spectral_norm(module, name="weight", n_power_iterations=1, eps=1e-12, dim=None):
    dim = (1 if is_transposed(module) else 0) if dim is None else dim
    return register_parametrization(module, name, _SpectralNorm(checked_tensor(module, name), n_power_iterations, dim, eps))


# rustorch.nn.utils.prune


def count_of(amount, size):
    count = amount if isinstance(amount, numbers.Integral) else round(amount * size)
    if count > size:
        raise ValueError(f"amount={count} should be smaller than the number of parameters to prune={size}")
    return count


class BasePruningMethod(BeforeCall):
    """Multiplies a weight by a mask before each call. Subclasses have a `PRUNING_TYPE` and `compute_mask`."""

    def __init__(self):
        super().__init__(None)

    name = property(lambda self: getattr(self, "_tensor_name", None), lambda self, value: setattr(self, "_tensor_name", value))

    def compute_mask(self, t, default_mask):
        raise NotImplementedError("a pruning method needs its own compute_mask()")

    def apply_mask(self, module):
        original = getattr(module, f"{self._tensor_name}_orig")
        return getattr(module, f"{self._tensor_name}_mask").to(original.dtype) * original

    compute = apply_mask

    @classmethod
    def apply(cls, module, name, *args, importance_scores=None, **options):
        method = cls(*args, **options)
        method._tensor_name = name
        value, found = getattr(module, name), hooks_before(module, BasePruningMethod, name)
        scores = value if importance_scores is None else importance_scores
        if scores.shape != value.shape:
            raise AssertionError(f"importance_scores should have the same shape as parameter {name} of {module}")
        if found:
            remove_old, old = found[0]
            remove_old()
            container = old if isinstance(old, PruningContainer) else PruningContainer(old)
            container.add_pruning_method(method)
            method, default = container, getattr(module, f"{name}_mask").detach().clone()
        else:
            default = rt.ones_like(value.detach())
        with no_grad():
            mask = method.compute_mask(scores.detach(), default_mask=default)
        if not found:
            delattr(module, name)
            module.register_parameter(f"{name}_orig", value)
        module.register_buffer(f"{name}_mask", mask.detach())
        method(module, None)
        module.register_forward_pre_hook(method)
        return method

    def prune(self, t, default_mask=None, importance_scores=None):
        default = rt.ones_like(t) if default_mask is None else default_mask
        return t * self.compute_mask(t if importance_scores is None else importance_scores, default_mask=default)

    def remove(self, module):
        name = self._tensor_name
        original, value = getattr(module, f"{name}_orig"), self.apply_mask(module).detach()
        for old in (name, f"{name}_orig", f"{name}_mask"):
            delattr(module, old)
        original._become(value)
        setattr(module, name, original)


class PruningContainer(BasePruningMethod):
    """Several methods, one after the other."""

    def __init__(self, *methods):
        self._pruning_methods = ()
        if len(methods) == 1:
            self._tensor_name = methods[0]._tensor_name
        for method in methods:
            self.add_pruning_method(method)

    def add_pruning_method(self, method):
        if not isinstance(method, BasePruningMethod):
            raise TypeError(f"{type(method)} is not a BasePruningMethod subclass")
        if self._tensor_name != method._tensor_name:
            raise ValueError(f"Can only add pruning methods acting on the parameter named '{self._tensor_name}' to PruningContainer {self}. Found '{method._tensor_name}'")
        self._pruning_methods += (method,)

    def __len__(self):
        return len(self._pruning_methods)

    def __iter__(self):
        return iter(self._pruning_methods)

    def __getitem__(self, index):
        return self._pruning_methods[index]

    def compute_mask(self, t, default_mask):
        """The last method chooses from what the others have left."""
        method = self._pruning_methods[-1]
        if method.PRUNING_TYPE == "unstructured":
            left = default_mask == 1
        elif method.PRUNING_TYPE == "structured":
            dim = method.dim % t.ndim
            left = (*(slice(None),) * dim, default_mask.sum([other for other in range(t.ndim) if other != dim]) != 0)
        elif method.PRUNING_TYPE == "global":
            left = (slice(None),) * t.ndim
        else:
            raise ValueError(f"Unrecognized PRUNING_TYPE {method.PRUNING_TYPE}")
        mask = default_mask.to(t.dtype).clone()
        mask[left] = method.compute_mask(t[left], default_mask=default_mask[left]).to(mask.dtype)
        return mask


class WithAmount(BasePruningMethod):
    def __init__(self, amount):
        if not isinstance(amount, numbers.Real):
            raise TypeError(f"Invalid type for amount: {amount}. Must be int or float.")
        if amount < 0 or not isinstance(amount, numbers.Integral) and amount > 1:
            raise ValueError(f"amount={amount} should either be a float in the range [0, 1] or a non-negative integer")
        self.amount = amount


class Identity(BasePruningMethod):
    PRUNING_TYPE = "unstructured"

    def __init__(self):
        pass

    def compute_mask(self, t, default_mask):
        return default_mask


class RandomUnstructured(WithAmount):
    PRUNING_TYPE = "unstructured"

    def importance(self, t):
        return -rt.rand_like(t)

    def compute_mask(self, t, default_mask):
        count, mask = count_of(self.amount, t.numel()), default_mask.clone()
        if count:
            mask = mask.reshape(-1).index_fill(0, self.importance(t).reshape(-1).topk(count, largest=False).indices, 0).reshape(tuple(mask.shape))
        return mask


class L1Unstructured(RandomUnstructured):
    def importance(self, t):
        return t.abs()


class RandomStructured(WithAmount):
    PRUNING_TYPE = "structured"

    def __init__(self, amount, dim=-1):
        super().__init__(amount)
        self.dim = dim

    def kept(self, t, size, count):
        numbers = rt.rand(size)
        return (numbers > numbers.kthvalue(count).values).nonzero().squeeze(1)

    def compute_mask(self, t, default_mask):
        if t.ndim <= 1:
            raise ValueError(f"Structured pruning can only be applied to multidimensional tensors. Found tensor of shape {t.shape} with {t.ndim} dims")
        if self.dim >= t.ndim:
            raise IndexError(f"Invalid index {self.dim} for tensor of size {t.shape}")
        size = t.shape[self.dim]
        count = count_of(self.amount, size)
        if not count:
            return default_mask
        return rt.zeros_like(t).index_fill(self.dim, self.kept(t, size, count), 1) * default_mask.to(t.dtype)


class LnStructured(RandomStructured):
    def __init__(self, amount, n, dim=-1):
        super().__init__(amount, dim)
        self.n = n

    def kept(self, t, size, count):
        return t.norm(self.n, [other for other in range(t.ndim) if other != self.dim % t.ndim]).topk(size - count).indices


class CustomFromMask(BasePruningMethod):
    PRUNING_TYPE = "global"

    def __init__(self, mask):
        self.mask = mask

    def compute_mask(self, t, default_mask):
        return default_mask * self.mask.to(default_mask.dtype)


def pruner(method, *names):
    """The function that applies a method and returns the module."""

    def prune(module, name, *args, importance_scores=None, **options):
        options.update(zip(names, args))
        method.apply(module, name, importance_scores=importance_scores, **options)
        return module

    return prune


custom_from_mask = pruner(CustomFromMask, "mask")


def global_unstructured(parameters, pruning_method, importance_scores=None, **options):
    """Removes the least important numbers of several weights together."""
    parameters, scores = list(parameters), importance_scores or {}
    if not isinstance(scores, dict):
        raise TypeError("global_unstructured(): importance_scores must be of type dict")
    values = [getattr(module, name) for module, name in parameters]
    masks = [getattr(module, f"{name}_mask", rt.ones_like(value)) for (module, name), value in zip(parameters, values)]
    method = pruning_method(**options)
    if method.PRUNING_TYPE != "unstructured":
        raise TypeError(f'Only "unstructured" PRUNING_TYPE supported for the `pruning_method`. Found method {pruning_method} of type {method.PRUNING_TYPE}')
    method._tensor_name = "all"
    all_scores = rt.cat([scores.get(key, value).detach().reshape(-1) for key, value in zip(parameters, values)])
    mask = PruningContainer(method).compute_mask(all_scores, rt.cat([part.reshape(-1) for part in masks]))
    for (module, name), part, value in zip(parameters, mask.split([value.numel() for value in values]), values):
        custom_from_mask(module, name, part.reshape(tuple(value.shape)))


def remove_pruning(module, name):
    for remove_hook, hook in hooks_before(module, BasePruningMethod, name):
        hook.remove(module)
        remove_hook()
        return module
    raise ValueError(f"Parameter '{name}' of module {module} has to be pruned before pruning can be removed")


def is_pruned(module):
    parts = [part for part in module.modules() if part._hooks is not None]
    return any(isinstance(hook, BasePruningMethod) for part in parts for hook, *_ in part._hooks[HOOKS.index("before")].values())


# Layers and their normalization as one layer


def fuse_conv_bn_weights(conv_w, conv_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b, transpose=False):
    conv_b, bn_b = (rt.zeros_like(bn_rm) if part is None else part for part in (conv_b, bn_b))
    scale = (bn_rv + bn_eps).rsqrt() * (1 if bn_w is None else bn_w)
    shape = ((1, -1) if transpose else (-1, 1)) + (1,) * (conv_w.ndim - 2)
    return (
        nn.Parameter((conv_w * scale.reshape(shape)).detach(), conv_w.requires_grad),
        nn.Parameter(((conv_b - bn_rm) * scale + bn_b).detach(), conv_b.requires_grad),
    )


def fuse_linear_bn_weights(linear_w, linear_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b):
    return fuse_conv_bn_weights(linear_w, linear_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b)


def fuse_linear_bn_eval(linear, bn):
    if bn.num_features not in (1, linear.out_features):
        raise AssertionError("To fuse, linear.out_features == bn.num_features or bn.num_features == 1")
    return fuse_conv_bn_eval(linear, bn)


def fuse_conv_bn_eval(conv, bn, transpose=False):
    if conv.training or bn.training:
        raise AssertionError("Fusion only for eval!")
    result = copy.deepcopy(conv)
    result.weight, result.bias = fuse_conv_bn_weights(conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias, transpose)
    return result


# Calls with other parameters


def stateless_call(module, parameters_and_buffers, args=None, kwargs=None, *, tie_weights=True, strict=False):
    return functional_call(module, parameters_and_buffers, args, kwargs, tie_weights=tie_weights, strict=strict)


def functional_call(module, parameter_and_buffer_dicts, args=None, kwargs=None, *, tie_weights=True, strict=False):
    """Calls the module with these tensors in place of its own ones."""
    given = parameter_and_buffer_dicts
    tensors = given if isinstance(given, dict) else {name: value for part in given for name, value in part.items()}
    own = {(f"{path}." if path else "") + name: (part, name, value) for path, part in every_module(module) for name, value in own_tensors(part, False) + own_tensors(part, True)}
    unexpected, missing = ([name for name in left if name not in right] for left, right in ((tensors, own), (own, tensors)))
    if strict and (unexpected or missing):
        raise RuntimeError(f"Error(s) in loading state_dict for {type(module).__name__}: Unexpected key(s): {unexpected}. Missing key(s): {missing}.")
    changes, tied = {}, {}
    for name, (_, _, value) in own.items():
        tied.setdefault(id(value) if tie_weights else name, []).append(name)
    for names in tied.values():
        values = [tensors[name] for name in names if name in tensors]
        if any(value is not values[0] for value in values):
            raise ValueError(f"functional_call got multiple values for keys {sorted(names)}, which are tied. Consider using tie_weights=False")
        changes.update((own[name][:2], values[0]) for name in names if values)
    olds = {place: place[0]._members[place[1]] for place in changes}
    try:
        for (part, key), value in changes.items():
            part._members[key] = value
        return module(*(() if args is None else args if isinstance(args, tuple) else (args,)), **(kwargs or {}))
    finally:
        for (part, key), value in olds.items():
            part._members[key] = value


class SDPBackend(enum.IntEnum):
    ERROR, MATH, FLASH_ATTENTION, EFFICIENT_ATTENTION, CUDNN_ATTENTION, OVERRIDEABLE = range(-1, 5)


class Container(Module):
    """An old name for a module with some modules in it."""

    def __init__(self, **modules):
        super().__init__()
        for name, module in modules.items():
            self.add_module(name, module)


def install():
    nn.Container = Container
    init = nn.init
    init.orthogonal_, init.sparse_ = orthogonal_, sparse_
    for name in "uniform normal constant eye dirac xavier_uniform xavier_normal kaiming_uniform kaiming_normal orthogonal sparse".split():
        setattr(init, name, getattr(init, f"{name}_"))
    utils = nn.utils
    names = {
        "get_total_norm": get_total_norm, "clip_grads_with_norm_": clip_grads_with_norm_, "clip_grad_norm_": clip_grad_norm_, "clip_grad_norm": clip_grad_norm_,
        "weight_norm": weight_norm, "remove_weight_norm": remover(WeightNorm), "spectral_norm": spectral_norm, "remove_spectral_norm": remover(SpectralNorm),
        "fuse_conv_bn_eval": fuse_conv_bn_eval, "fuse_linear_bn_eval": fuse_linear_bn_eval, "fuse_conv_bn_weights": fuse_conv_bn_weights,
        "fuse_linear_bn_weights": fuse_linear_bn_weights, "skip_init": lambda module_cls, *args, **options: module_cls(*args, **options),
        "convert_conv2d_weight_memory_format": lambda module, memory_format: module, "convert_conv3d_weight_memory_format": lambda module, memory_format: module,
    }
    for name, value in names.items():
        setattr(utils, name, value)
    tools = (
        cached, ParametrizationList, register_parametrization, is_parametrized, remove_parametrizations, type_before_parametrizations,
        transfer_parametrizations_and_params,
    )
    submodule("nn.utils.parametrize", **{tool.__name__: tool for tool in tools})
    submodule("nn.utils.parametrizations", orthogonal=new_orthogonal, weight_norm=new_weight_norm, spectral_norm=new_spectral_norm)
    submodule("nn.utils.stateless", functional_call=stateless_call)
    submodule("func", functional_call=functional_call)
    methods = (BasePruningMethod, PruningContainer, Identity, RandomUnstructured, L1Unstructured, RandomStructured, LnStructured, CustomFromMask)
    submodule(
        "nn.utils.prune", **{method.__name__: method for method in methods}, identity=pruner(Identity), random_unstructured=pruner(RandomUnstructured, "amount"),
        l1_unstructured=pruner(L1Unstructured, "amount"), random_structured=pruner(RandomStructured, "amount", "dim"),
        ln_structured=pruner(LnStructured, "amount", "n", "dim"), custom_from_mask=custom_from_mask, global_unstructured=global_unstructured,
        remove=remove_pruning, is_pruned=is_pruned,
    )
    submodule("nn.attention", SDPBackend=SDPBackend, sdpa_kernel=lambda backends, set_priority=False: contextlib.nullcontext())
    rt._weight_norm = lambda v, g, dim=0: scaled(g, v, dim)
    rt.norm_except_dim = lambda v, pow=2, dim=0: v.norm(pow) if dim == -1 else v.norm(pow, [other for other in range(v.ndim) if other != dim], True)
