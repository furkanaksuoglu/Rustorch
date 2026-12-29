"""Adds the everyday names to `rustorch` when it is imported."""

import contextlib
import math
import sys
import types
import warnings

import rustorch._native as rt
from rustorch import _blocks, _data, _functional, _functions, _helpers, _layers, _modules, _operations, _optim, _sequences, _tensors
from rustorch._files import load, save
from rustorch._tensors import no_grad, submodule


def add(module, names, values):
    """Adds functions and classes to a public module."""
    for name in names.split():
        value = values[name]
        value.__module__ = module.__name__
        setattr(module, name, value)


def name_functions():
    """Functions are pickled by name, so each one says where programs find it."""
    for path, place in (("rustorch.nn.functional", rt.nn.functional), ("rustorch.nn.utils", rt.nn.utils), ("rustorch.nn.init", rt.nn.init), ("rustorch", rt)):
        for name, value in vars(place).items():
            if isinstance(value, types.FunctionType) and getattr(sys.modules.get(value.__module__), value.__qualname__, None) is not value:
                value.__module__, value.__qualname__ = path, name


def missing(module):
    def find(name):
        if name in ("uint8", "int8", "int16", "int32", "float16", "bfloat16", "complex64", "half", "int", "short"):
            raise AttributeError(f"Rustorch has no dtype {name}, only bool, int64, float32 and float64")
        raise AttributeError(f"{module} has no '{name}' yet. The README lists what works and what is missing")

    return find


def tensor_type(name, dtype):
    """The old names such as `FloatTensor`: they make tensors, and `isinstance` checks the dtype."""

    class Kind(type):
        def __instancecheck__(cls, value):
            return isinstance(value, rt.Tensor) and value.dtype == dtype

        def __call__(cls, *data):
            if not data or all(isinstance(size, int) for size in data):
                return rt.zeros(*data or (0,), dtype=dtype)
            return rt.tensor(*data, dtype=dtype)

    return Kind(name, (), {"__module__": "rustorch", "dtype": dtype})


def only_float32(dtype):
    if dtype != "float32":
        raise NotImplementedError(f"the default dtype is always float32, not {dtype}. Give the dtype where you create a tensor")


def frobenius(input, ord=None, dim=None, keepdim=False):
    """`linalg.norm` for vectors, and for matrices without `ord`."""
    if ord not in (None, "fro") and dim is None and input.ndim != 1:
        raise NotImplementedError(f"linalg.norm of a matrix with ord={ord} is not supported")
    return input.norm(2 if ord is None else ord, dim, keepdim)


class Autocast(_tensors.GradMode):
    """Only the switched off form, which changes nothing, because Rustorch has no float16."""

    def __init__(self, device_type="cuda", dtype=None, enabled=True, cache_enabled=None):
        if enabled and device_type != "cpu":
            warnings.warn(f"User provided device_type of '{device_type}', but CUDA is not available. Disabling", stacklevel=2)
        elif enabled:
            raise NotImplementedError("autocast on the CPU needs bfloat16, which Rustorch does not have. Use enabled=False")

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def __call__(self, function):
        return function


class GradScaler:
    """Without a GPU, PyTorch also switches the scaling off."""

    def __init__(self, device="cuda", **options):
        pass

    def scale(self, outputs):
        return outputs

    def unscale_(self, optimizer):
        pass

    def step(self, optimizer, *args, **options):
        return optimizer.step(*args, **options)

    def update(self, new_scale=None):
        pass

    def is_enabled(self):
        return False

    def get_scale(self):
        return 1.0

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass


def install():
    rt.float, rt.double, rt.long = (_tensors.DTYPES[name] for name in ("float32", "float64", "int64"))
    for name, value in _tensors.DTYPES.items():
        setattr(rt, name, value)
    for name in ("zeros", "ones", "rand", "randn", "arange"):
        setattr(rt, name, _tensors.creator(getattr(rt, name)))
    rt.randint = _tensors.creator(_tensors.randint)
    _tensors.install()
    names = """Size dtype device tensor as_tensor from_numpy full randint_like eye linspace randperm inference_mode equal isclose allclose
    set_grad_enabled enable_grad no_grad is_grad_enabled"""
    add(rt, names, vars(_tensors))
    add(rt, "save load", {"save": save, "load": load})
    rt.empty, rt.concat = rt.zeros, rt.cat
    for name in ("zeros", "ones", "rand", "randn", "full", "empty"):
        setattr(rt, f"{name}_like", _tensors.like(getattr(rt, name)))
    for name in _tensors.FUNCTIONS:
        if not hasattr(rt, name):
            setattr(rt, name, _tensors.function(name))
    rt.pi, rt.inf, rt.nan, rt.e = math.pi, math.inf, math.nan, math.e
    rt.get_default_dtype = lambda: _tensors.DTYPES["float32"]
    _operations.install()
    for name, value in _operations.FUNCTIONS.items():
        setattr(rt, name, value)
    _layers.install()
    _blocks.install()
    _sequences.install()
    _functional.install()
    _modules.install()
    _helpers.install()

    for name in ("SGD", "Adam", "AdamW"):
        getattr(_optim, name).native = getattr(rt.optim, name)
    add(rt.optim, "Optimizer SGD Adam AdamW RMSprop Adagrad Adadelta Adamax NAdam RAdam ASGD Rprop Adafactor Muon LBFGS", vars(_optim))
    schedules = "LRScheduler LambdaLR StepLR MultiStepLR ExponentialLR LinearLR CosineAnnealingLR OneCycleLR ReduceLROnPlateau"
    schedules += " ConstantLR PolynomialLR MultiplicativeLR CosineAnnealingWarmRestarts SequentialLR ChainedScheduler CyclicLR"
    add(submodule("optim.lr_scheduler"), schedules, vars(_optim))
    averages = submodule("optim.swa_utils")
    add(averages, "AveragedModel update_bn SWALR get_ema_avg_fn get_swa_avg_fn", vars(_optim))
    averages.get_ema_multi_avg_fn = lambda decay=0.999: _optim.for_all(_optim.get_ema_avg_fn(decay))
    averages.get_swa_multi_avg_fn = lambda: _optim.for_all(_optim.get_swa_avg_fn())
    submodule("utils")
    names = """Dataset IterableDataset TensorDataset ConcatDataset Subset random_split DataLoader SequentialSampler RandomSampler
    default_collate SubsetRandomSampler WeightedRandomSampler BatchSampler get_worker_info"""
    add(submodule("utils.data"), names, vars(_data))
    rt.utils.data.dataloader = rt.utils.data.sampler = rt.utils.data.dataset = rt.utils.data
    never = {"is_available": lambda: False, "device_count": lambda: 0}
    submodule("cuda", **never, manual_seed=lambda seed: None, manual_seed_all=lambda seed: None, empty_cache=lambda: None)
    submodule("backends")
    submodule("backends.mps", **never)
    submodule("backends.cudnn", **never, benchmark=False, deterministic=False, enabled=False)
    submodule("autograd", grad=_operations.grad, **{name: getattr(rt, name) for name in ("no_grad", "enable_grad", "set_grad_enabled")})
    rt.autograd.set_detect_anomaly = lambda mode, check_nan=True: contextlib.nullcontext()
    rt.autograd.Variable = lambda data, requires_grad=False: data.requires_grad_() if requires_grad else data
    amp = submodule("amp", autocast=Autocast, GradScaler=GradScaler)
    submodule("cuda.amp", autocast=lambda enabled=True, **options: Autocast("cuda", enabled=enabled), GradScaler=GradScaler)
    rt.cuda.synchronize, rt.cuda.memory_allocated, rt.cuda.max_memory_allocated = lambda device=None: None, lambda device=None: 0, lambda device=None: 0
    rt.autocast = amp.autocast
    submodule("version", cuda=None)
    norm = lambda input, ord=None, dim=None, keepdim=False: input.norm(2 if ord is None else ord, dim, keepdim)  # noqa: E731
    submodule("linalg", vector_norm=norm, norm=frobenius)
    modules = submodule("nn.modules", **{name: value for name, value in vars(rt.nn).items() if isinstance(value, type)})
    for name in "conv batchnorm linear loss pooling activation container dropout normalization module padding sparse rnn transformer".split():
        setattr(modules, name, modules)
        sys.modules[f"rustorch.nn.modules.{name}"] = modules
    modules._BatchNorm, modules._ConvNd = _layers.BatchNorm, (rt.nn.Conv2d, rt.nn.ConvTranspose2d)
    rt.optim.lr_scheduler._LRScheduler = rt.optim.lr_scheduler.LRScheduler
    rt.__version__ = "0.1.0"
    rt.typename = lambda obj: obj.type() if isinstance(obj, rt.Tensor) else f"{type(obj).__module__}.{type(obj).__name__}"
    for name, method in (("log1p", None), ("atan", None), ("tan", None), ("expm1", None), ("log2", None), ("log10", None)):
        setattr(rt, name, _tensors.function(name))
    rt.compile = lambda model=None, **options: model if model is not None else lambda function: function
    rt.set_float32_matmul_precision = rt.use_deterministic_algorithms = rt.set_printoptions = lambda *args, **options: None
    rt.set_default_dtype = only_float32
    rt.initial_seed, rt.set_num_interop_threads = _tensors.initial_seed, lambda threads: None
    native_where, native_cat, native_stack = rt.where, rt.cat, rt.stack
    rt.where = lambda condition, *values: native_where(condition, *values) if values else condition.nonzero(as_tuple=True)
    rt.cat = rt.concat = rt.concatenate = lambda tensors, dim=0, *, axis=None: native_cat(tensors, dim if axis is None else axis)
    rt.stack = lambda tensors, dim=0, *, axis=None: native_stack(tensors, dim if axis is None else axis)
    for name in ("cat", "stack", "where"):
        getattr(rt, name).__name__ = name
    for name, dtype in (("FloatTensor", "float32"), ("DoubleTensor", "float64"), ("LongTensor", "int64"), ("BoolTensor", "bool")):
        setattr(rt, name, tensor_type(name, dtype))
    rt.strided, rt.contiguous_format, rt.preserve_format, rt.channels_last = "torch.strided", "contiguous", "preserve", "channels_last"
    _functions.install()
    _modules.refuse_uninitialized()
    name_functions()
    # `rustorch.nothing` then says where to look.
    rt.__getattr__ = missing("rustorch")
    rt.nn.__getattr__, rt.nn.functional.__getattr__ = missing("rustorch.nn"), missing("rustorch.nn.functional")
    # The package takes over the names in this list.
    rt.__all__ = [name for name in vars(rt) if not name.startswith("_")] + ["__getattr__", "__version__"]
