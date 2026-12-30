"""Chooses another way for some functions: `amp.autocast` changes their types, and sparse tensors have functions of their own.

Without either of them, a function only looks at `state.watching`. The operators and methods of `Tensor` are not even
replaced before the first use.
"""

import functools
import math
import threading
import types
import warnings

import rustorch._native as rt
from rustorch._tensors import DTYPES, Tensor, submodule

# What autocast on the CPU does in PyTorch 2.9.1: these functions get their floats in the fast type,
FAST = """matmul __matmul__ __rmatmul__ mm bmm addmm addbmm baddbmm chain_matmul conv_tbc conv1d conv2d conv3d conv_transpose1d conv_transpose2d
    conv_transpose3d linear prelu scaled_dot_product_attention linalg.matmul linalg.vecdot linalg.multi_dot rnn_tanh rnn_relu"""
# these get them in float32,
EXACT = """cdist cholesky cholesky_inverse cholesky_solve lu_solve quantile nanquantile adaptive_avg_pool3d avg_pool3d adaptive_max_pool3d
    binary_cross_entropy binary_cross_entropy_with_logits cross_entropy soft_margin_loss margin_ranking_loss multi_margin_loss multilabel_margin_loss
    fractional_max_pool2d fractional_max_pool3d max_unpool1d max_unpool2d max_unpool3d triplet_margin_loss ormqr trace smooth_l1_loss l1_loss mse_loss
    grid_sample grid_sampler grid_sampler_2d grid_sampler_3d prod ctc_loss cosine_embedding_loss nll_loss hinge_embedding_loss huber_loss
    poisson_nll_loss kl_div geqrf qr svd triangular_solve lu stft polar view_as_complex pinverse lstsq
    linalg.cholesky linalg.cholesky_ex linalg.cond linalg.eig linalg.eigh linalg.eigvals linalg.eigvalsh linalg.householder_product linalg.inv
    linalg.inv_ex linalg.lstsq linalg.matrix_rank linalg.qr linalg.solve linalg.svd linalg.svdvals linalg.tensorinv linalg.tensorsolve
    fft.fft fft.ifft fft.fft2 fft.ifft2 fft.fftn fft.ifftn fft.rfft fft.irfft fft.rfft2 fft.irfft2 fft.rfftn fft.irfftn fft.hfft fft.ihfft"""
# and these the widest type among them.
WIDEST = "index_copy index_copy_"
# These keep their types, also in their own steps.
ALONE = "mv dot vdot addmv addr matrix_exp bilinear linalg.matrix_exp"
# This is computed in float32, and its result has the fast type.
ROUNDED = "linalg.pinv"
# Layers that do not call the functions above.
LAYERS = """L1Loss MSELoss CrossEntropyLoss NLLLoss NLLLoss2d BCELoss BCEWithLogitsLoss SmoothL1Loss HuberLoss KLDivLoss CosineEmbeddingLoss
    HingeEmbeddingLoss MarginRankingLoss TripletMarginLoss MultiMarginLoss SoftMarginLoss PoissonNLLLoss MultiLabelMarginLoss CTCLoss
    AvgPool3d AdaptiveAvgPool3d AdaptiveMaxPool3d MaxPool3d LocalResponseNorm ReplicationPad1d ReplicationPad2d ReplicationPad3d
    ReflectionPad1d ReflectionPad2d"""
RULES = {name: rule for rule, names in (("fast", FAST), ("exact", EXACT), ("widest", WIDEST), ("alone", ALONE), ("rounded", ROUNDED)) for name in names.split()}


def rule_of_pad(input, pad, mode="constant", value=None):
    return "exact" if mode == "replicate" or mode == "reflect" and len(pad) < 6 else "alone"


def rule_of_interpolate(input, size=None, scale_factor=None, mode="nearest", *args, **options):
    return "exact" if mode == "area" and input.ndim == 5 else "alone"


def rule_of_inner(input, other, **options):
    return "alone" if input.ndim < 2 and other.ndim < 2 else None


def rule_of_tensordot(a, b, dims=2):
    """A result with one number is a sum, not a product of matrices."""
    dims = dims.tolist() if isinstance(dims, Tensor) else dims
    dims = (range(a.ndim - dims, a.ndim), range(dims)) if isinstance(dims, int) else dims
    left, right = ([places] if isinstance(places, int) else places for places in dims)
    summed = [math.prod(value.shape[dim] for dim in places) for value, places in ((a, left), (b, right))]
    return "alone" if summed == [a.numel(), b.numel()] else None


def rule_of_max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    return None if return_indices else "exact"


def rule_of_local_response_norm(input, *args, **options):
    return "exact" if input.ndim > 3 else "alone"


RULES |= {"pad": rule_of_pad, "max_pool3d": rule_of_max_pool3d, "interpolate": rule_of_interpolate, "inner": rule_of_inner, "tensordot": rule_of_tensordot}
RULES |= {"local_response_norm": rule_of_local_response_norm}
RULES |= {f"nn.{name}": "exact" for name in LAYERS.split()}
RULES |= {"nn.MaxPool3d": lambda self, input: None if self.return_indices else "exact", "nn.LocalResponseNorm": lambda self, input: rule_of_local_response_norm(input)}
SMALL = ("float16", "bfloat16", "float32")
# Functions for sparse tensors by name, which `_sparse` adds.
SPARSE = {}
DEVICES = {"cuda": "float16", "mps": "float16", "xpu": "float16", "hpu": "bfloat16", "xla": "bfloat16", "ipu": "float16", "maia": "bfloat16", "mtia": "bfloat16"}


class State(threading.local):
    """What autocast does in this thread: whether it is on, its type, and the `backward` in which it was switched on."""

    def __init__(self):
        self.enabled, self.dtype, self.run, self.others, self.cache, self.depth = False, DTYPES["bfloat16"], None, {}, True, 0


class Watch:
    """`watching` is true if any thread uses autocast, or if there was a sparse tensor."""

    def __init__(self):
        self.lock, self.casting, self.sparse, self.watching, self.replaced = threading.Lock(), 0, False, False, False

    def change(self, casting=0, sparse=False):
        with self.lock:
            if not self.replaced:
                replace_methods()
                self.replaced = True
            self.casting += casting
            self.sparse |= sparse
            self.watching = self.casting > 0 or self.sparse


state, watch = State(), Watch()


def is_sparse(value):
    return isinstance(value, Tensor) and rt._layout(value) != "strided"


def active():
    """Autocast does not reach into `backward`, but a function that runs again there can switch it on."""
    return state.enabled and state.run == rt._running()


def converted(value, dtype):
    if isinstance(value, Tensor):
        return value.to(dtype) if value.dtype in SMALL and value.dtype != dtype else value
    if type(value) in (list, tuple):
        return type(value)(converted(item, dtype) for item in value)
    return value


def tensors_in(values, around=()):
    for value in values:
        if isinstance(value, Tensor):
            yield value
        elif type(value) in (list, tuple) and id(value) not in around:  # A list can contain itself.
            yield from tensors_in(value, (*around, id(value)))


def choose(name, function, args, options):
    if watch.sparse and any(is_sparse(value) for value in tensors_in((*args, *options.values()))):
        special = SPARSE.get(name)
        if special is not None:
            out = options.pop("out", None)
            result = special(*args, **options)
            return result if out is None else SPARSE["out"](out, result)
    elif (rule := RULES.get(name)) is not None and active():
        rule = rule(*args, **options) if callable(rule) else rule
        if rule == "widest":
            kinds = {value.dtype for value in tensors_in((*args, *options.values()))}
            dtype = DTYPES["float32"] if "float32" in kinds or kinds >= {"float16", "bfloat16"} else None
        else:
            dtype = {"fast": state.dtype, "exact": DTYPES["float32"], "rounded": DTYPES["float32"]}.get(rule)
        if dtype is not None:
            args, options = [converted(value, dtype) for value in args], {key: converted(value, dtype) for key, value in options.items()}
        if rule is not None:
            # The function chose its types, so its own steps keep them.
            state.enabled = False
            try:
                result = function(*args, **options)
                return converted(result, state.dtype) if rule == "rounded" else result
            finally:
                state.enabled = True
    return function(*args, **options)


def switched(name, function):
    @functools.wraps(function, updated=())
    def call(*args, **options):
        if watch.watching:
            return choose(name, function, args, options)
        return function(*args, **options)

    return call


def places():
    """The modules with public functions, and what the names of their functions begin with in the tables."""
    return (rt, ""), (rt.nn.functional, ""), (rt.linalg, "linalg."), (rt.fft, "fft."), (rt.special, "special.")


def replace_functions():
    for place, prefix in places():
        for name, value in list(vars(place).items()):
            if (prefix + name in RULES or prefix + name in SPARSE) and callable(value) and not isinstance(value, type):
                changed = switched(prefix + name, value)
                changed.__name__ = changed.__qualname__ = name
                changed.__module__ = place.__name__.replace("._native", "")
                setattr(place, name, changed)
    for name in LAYERS.split():
        layer = getattr(rt.nn, name)
        layer.forward = switched(f"nn.{name}", layer.forward)


def replace_methods():
    for name in {*RULES, *SPARSE}:
        value = getattr(Tensor, name, None) if "." not in name else None
        if callable(value) and not isinstance(value, type):
            setattr(Tensor, name, switched(name, value))
        elif hasattr(value, "__get__"):
            setattr(Tensor, name, property(switched(name, value.__get__)))


class autocast:
    """Runs matrix products and convolutions in a smaller type, and functions that need all digits in `float32`."""

    def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        if not isinstance(device_type, str):
            raise ValueError(f"Expected `device_type` of type `str`, got: `{type(device_type)}`")
        if device_type != "cpu" and device_type not in DEVICES:
            raise RuntimeError(f"User specified an unsupported autocast device_type '{device_type}'")
        self.device, self.fast_dtype = device_type, get_autocast_dtype(device_type) if dtype is None else dtype
        self._cache_enabled = state.cache if cache_enabled is None else cache_enabled
        if enabled and device_type == "cpu" and not (isinstance(self.fast_dtype, rt.dtype) and self.fast_dtype in ("bfloat16", "float16")):
            text = "In CPU autocast, but the target dtype is not supported. Disabling autocast.\nCPU Autocast only supports dtype of torch.bfloat16, torch.float16 currently."
            warnings.warn(text, stacklevel=2)
            enabled = False
        elif enabled and device_type != "cpu":
            warnings.warn(f"User provided device_type of '{device_type}', but {device_type.upper()} is not available. Disabling", stacklevel=2)
            enabled = False
        self._enabled, self.before = enabled, []

    def __enter__(self):
        self.before.append((state.enabled, state.dtype, state.run, state.cache, dict(state.others)))
        if self.device == "cpu":
            state.enabled, state.dtype, state.run = self._enabled, self.fast_dtype if self._enabled else state.dtype, rt._running()
        else:
            state.others[self.device] = (self._enabled, self.fast_dtype)
        state.cache, state.depth = self._cache_enabled, state.depth + 1
        watch.change(casting=1)
        return self

    def __exit__(self, *error):
        state.enabled, state.dtype, state.run, state.cache, state.others = self.before.pop()
        state.depth -= 1
        # Two generators can end in the wrong order. Autocast then stays on, as in PyTorch.
        watch.change(casting=0 if state.enabled and not state.depth else -1)
        return False

    def __call__(self, function):
        @functools.wraps(function)
        def call(*args, **options):
            with self:
                return function(*args, **options)

        return call


def get_autocast_dtype(device_type):
    if device_type == "cpu":
        return state.dtype
    if device_type not in DEVICES:
        raise RuntimeError(f"unsupported scalarType for device type {device_type}")
    return state.others.get(device_type, (False, DTYPES[DEVICES[device_type]]))[1]


def is_autocast_enabled(device_type="cuda"):
    return active() if device_type == "cpu" else state.others.get(device_type, (False,))[0]


def set_autocast_enabled(device_type, enabled=None):
    device_type, enabled = ("cuda", device_type) if enabled is None else (device_type, enabled)
    if device_type != "cpu":
        state.others[device_type] = (enabled, get_autocast_dtype(device_type))
        return
    if enabled:
        # It can stay on without an end, so the functions look from now on.
        watch.change(casting=1)
    state.enabled, state.run = enabled, rt._running()


def set_autocast_dtype(device_type, dtype):
    if device_type == "cpu":
        state.dtype = dtype
    else:
        state.others[device_type] = (is_autocast_enabled(device_type), dtype)


def set_cache(enabled):
    state.cache = enabled


def change_depth(step):
    state.depth += step
    return state.depth


def autocast_settings():
    """How a function has to run again to do the same as now."""
    return {"device_type": "cpu", "dtype": state.dtype, "enabled": state.enabled, "cache_enabled": state.cache}


class GradScaler:
    """Multiplies a loss, so that small gradients do not become 0 in `float16`, and leaves out steps with infinite ones."""

    def __init__(self, device="cuda", init_scale=2.0**16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True):
        if device == "cuda" and enabled:
            warnings.warn("torch.cuda.amp.GradScaler is enabled, but CUDA is not available.  Disabling.", stacklevel=2)
            enabled = False
        self._device, self._enabled = device, enabled
        if enabled:
            if not growth_factor > 1.0:
                raise AssertionError("The growth factor must be > 1.0.")
            if not backoff_factor < 1.0:
                raise AssertionError("The backoff factor must be < 1.0.")
            self._init_scale, self._growth_factor, self._backoff_factor, self._growth_interval = init_scale, growth_factor, backoff_factor, growth_interval
            self._scale, self._growth_tracker, self._found = None, 0, {}

    def scale(self, outputs):
        if not self._enabled:
            return outputs
        if isinstance(outputs, Tensor):
            if self._scale is None:
                self._scale = rt.tensor(float(self._init_scale), dtype=DTYPES["float32"])
            return outputs * self._scale
        if isinstance(outputs, (list, tuple)):
            return type(outputs)(self.scale(output) for output in outputs)
        if hasattr(outputs, "__iter__"):
            return map(self.scale, outputs)
        raise ValueError("outputs must be a Tensor or an iterable of Tensors")

    def known_scale(self, name):
        if self._scale is None:
            raise AssertionError(f"Attempted {name} but _scale is None.  This may indicate your script did not use scaler.scale(loss or outputs) earlier in the iteration.")
        return self._scale.item()

    def unscale_(self, optimizer):
        """Divides the gradients again. `step` does this if it was not done before."""
        if not self._enabled:
            return
        scale, stage = self.known_scale("unscale_"), self._found.get(id(optimizer), ("ready", False))[0]
        if stage == "unscaled":
            raise RuntimeError("unscale_() has already been called on this optimizer since the last update().")
        if stage == "stepped":
            raise RuntimeError("unscale_() is being called after step().")
        params = [param for group in optimizer.param_groups for param in group["params"] if param.grad is not None]
        if any(param.grad.dtype == "float16" for param in params):
            raise ValueError("Attempting to unscale FP16 gradients.")
        infinite = False
        with rt.no_grad():
            for param in params:
                gradient = param.grad
                values = gradient._values() if gradient.is_sparse else gradient
                infinite |= not bool(values.isfinite().all())
                values.mul_(1.0 / scale)
                if is_sparse(param):
                    param.grad = gradient  # It can be a copy.
        self._found[id(optimizer)] = ("unscaled", infinite)

    def step(self, optimizer, *args, **kwargs):
        """A step of the optimizer, but only if all gradients are finite."""
        if not self._enabled:
            return optimizer.step(*args, **kwargs)
        if "closure" in kwargs:
            raise RuntimeError("Closure use is not currently supported if GradScaler is enabled.")
        self.known_scale("step")
        stage = self._found.get(id(optimizer), ("ready", False))[0]
        if stage == "stepped":
            raise RuntimeError("step() has already been called since the last update().")
        if stage == "ready":
            self.unscale_(optimizer)
        infinite = self._found[id(optimizer)][1]
        result = None if infinite else optimizer.step(*args, **kwargs)
        self._found[id(optimizer)] = ("stepped", infinite)
        return result

    def update(self, new_scale=None):
        """Makes the scale smaller after an infinite gradient, and larger after many steps without one."""
        if not self._enabled:
            return
        self.known_scale("update")
        if new_scale is not None:
            if isinstance(new_scale, Tensor) and (new_scale.numel() != 1 or new_scale.requires_grad):
                raise AssertionError("new_scale should be a float or a 1-element torch.cuda.FloatTensor or torch.FloatTensor with requires_grad=False.")
            self._scale.fill_(float(new_scale))
        else:
            if not self._found:
                raise AssertionError("No inf checks were recorded prior to update.")
            if any(infinite for _, infinite in self._found.values()):
                self._scale.mul_(self._backoff_factor)
                self._growth_tracker = 0
            elif self._growth_tracker + 1 == self._growth_interval:
                larger = self._scale * self._growth_factor
                if larger.isfinite():
                    self._scale.copy_(larger)
                self._growth_tracker = 0
            else:
                self._growth_tracker += 1
        self._found = {}

    def is_enabled(self):
        return self._enabled

    def get_scale(self):
        if not self._enabled:
            return 1.0
        return float(self._init_scale) if self._scale is None else self._scale.item()

    def get_growth_factor(self):
        return self._growth_factor

    def set_growth_factor(self, new_factor):
        self._growth_factor = new_factor

    def get_backoff_factor(self):
        return self._backoff_factor

    def set_backoff_factor(self, new_factor):
        self._backoff_factor = new_factor

    def get_growth_interval(self):
        return self._growth_interval

    def set_growth_interval(self, new_interval):
        self._growth_interval = new_interval

    def state_dict(self):
        if not self._enabled:
            return {}
        names = {"scale": self.get_scale(), "growth_factor": self._growth_factor, "backoff_factor": self._backoff_factor}
        return {**names, "growth_interval": self._growth_interval, "_growth_tracker": self._growth_tracker}

    def load_state_dict(self, state_dict):
        if not self._enabled:
            return
        if not state_dict:
            raise RuntimeError("The source state dict is empty, possibly because it was saved from a disabled instance of GradScaler.")
        self._init_scale, self._growth_factor, self._backoff_factor = (state_dict[name] for name in ("scale", "growth_factor", "backoff_factor"))
        self._growth_interval, self._growth_tracker = state_dict["growth_interval"], state_dict["_growth_tracker"]
        if self._scale is not None:
            self._scale.fill_(self._init_scale)


def old_autocast(device):
    def make(enabled=True, dtype=None, cache_enabled=True):
        warnings.warn(f"`torch.{device}.amp.autocast(args...)` is deprecated. Please use `torch.amp.autocast('{device}', args...)` instead.", FutureWarning, stacklevel=2)
        return autocast(device, dtype, enabled, cache_enabled)

    return make


def old_scaler(device):
    def make(*args, **options):
        warnings.warn(f"`torch.{device}.amp.GradScaler(args...)` is deprecated. Please use `torch.amp.GradScaler('{device}', args...)` instead.", FutureWarning, stacklevel=2)
        return GradScaler(device, *args, **options)

    return make


def install():
    autocast.__module__ = GradScaler.__module__ = "rustorch.amp"
    amp = submodule("amp", autocast=autocast, GradScaler=GradScaler, is_autocast_available=lambda device_type: device_type == "cpu" or device_type in DEVICES)
    amp.autocast_mode = types.SimpleNamespace(autocast=autocast, is_autocast_available=amp.is_autocast_available)
    for device in ("cuda", "cpu"):
        if not hasattr(rt, device):
            submodule(device)
        submodule(f"{device}.amp", autocast=old_autocast(device), GradScaler=old_scaler(device))
    rt.autocast, rt.GradScaler = autocast, GradScaler
    rt.get_autocast_dtype, rt.set_autocast_dtype, rt.is_autocast_enabled, rt.set_autocast_enabled = get_autocast_dtype, set_autocast_dtype, is_autocast_enabled, set_autocast_enabled
    rt.is_autocast_cache_enabled, rt.set_autocast_cache_enabled, rt.clear_autocast_cache = lambda: state.cache, set_cache, lambda: None
    rt.autocast_increment_nesting, rt.autocast_decrement_nesting = lambda: change_depth(1), lambda: change_depth(-1)
    for name, device in (("cpu", "cpu"), ("gpu", "cuda"), ("ipu", "ipu"), ("xla", "xla")):
        setattr(rt, f"get_autocast_{name}_dtype", functools.partial(get_autocast_dtype, device))
        setattr(rt, f"set_autocast_{name}_dtype", functools.partial(set_autocast_dtype, device))
        if name != "gpu":
            setattr(rt, f"is_autocast_{name}_enabled", functools.partial(is_autocast_enabled, device))
            setattr(rt, f"set_autocast_{name}_enabled", functools.partial(set_autocast_enabled, device))
