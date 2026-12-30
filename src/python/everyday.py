"""Adds the everyday names to `rustorch` when it is imported."""

import math
import sys
import types

import rustorch._native as rt
from rustorch import _blocks, _checkpoint, _data, _derivatives, _dispatch, _distributions, _functional, _functions, _gradients, _helpers, _layers, _linalg, _special, _modules, _operations, _optim, _sequences, _sparse, _spectral, _tensors, _testing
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


def set_default_dtype(d):
    """The dtype of new floats that get no other one."""
    if d not in _tensors.DTYPES or not _tensors.DTYPES[d].is_floating_point:
        raise TypeError("only floating-point types are supported as the default type")
    rt._set_default_dtype(d)


def install():
    for name, value in {**{name: name for name in _tensors.DTYPES}, **_tensors.SHORT_NAMES}.items():
        setattr(rt, name, _tensors.DTYPES[value])
    rt.get_default_dtype = lambda: _tensors.DTYPES[rt._default_dtype()]
    rt.set_default_dtype = set_default_dtype
    for name in ("zeros", "ones", "rand", "randn", "arange"):
        setattr(rt, name, _tensors.creator(getattr(rt, name)))
    rt.randint = _tensors.creator(_tensors.randint)
    _tensors.install()
    names = """Size dtype device tensor as_tensor from_numpy full randint_like eye linspace randperm inference_mode equal isclose allclose
    set_grad_enabled enable_grad no_grad is_grad_enabled"""
    add(rt, names, {**vars(_tensors), "no_grad": _tensors.strict_no_grad})
    add(rt, "save load", {"save": save, "load": load})
    rt.empty, rt.concat = rt.zeros, rt.cat
    for name, fill in (("zeros", None), ("ones", None), ("rand", "uniform_"), ("randn", "normal_"), ("full", None), ("empty", None)):
        setattr(rt, f"{name}_like", _tensors.like(getattr(rt, name), fill))
    for name in _tensors.FUNCTIONS:
        if not hasattr(rt, name):
            setattr(rt, name, _tensors.function(name))
    rt.pi, rt.inf, rt.nan, rt.e = math.pi, math.inf, math.nan, math.e
    _operations.install()
    for name, value in _operations.FUNCTIONS.items():
        setattr(rt, name, value)
    _gradients.install()
    _layers.install()
    _blocks.install()
    _sequences.install()
    _functional.install()
    _modules.install()
    _helpers.install()

    for name in ("SGD", "Adam", "AdamW"):
        getattr(_optim, name).native = getattr(rt.optim, name)
    add(rt.optim, "Optimizer SGD Adam AdamW RMSprop Adagrad Adadelta Adamax NAdam RAdam ASGD Rprop Adafactor Muon LBFGS SparseAdam", vars(_optim))
    schedules = "LRScheduler LambdaLR StepLR MultiStepLR ExponentialLR LinearLR CosineAnnealingLR OneCycleLR ReduceLROnPlateau"
    schedules += " ConstantLR PolynomialLR MultiplicativeLR CosineAnnealingWarmRestarts SequentialLR ChainedScheduler CyclicLR"
    add(submodule("optim.lr_scheduler"), schedules, vars(_optim))
    averages = submodule("optim.swa_utils")
    add(averages, "AveragedModel update_bn SWALR get_ema_avg_fn get_swa_avg_fn", vars(_optim))
    averages.get_ema_multi_avg_fn = lambda decay=0.999: _optim.for_all(_optim.get_ema_avg_fn(decay))
    averages.get_swa_multi_avg_fn = lambda: _optim.for_all(_optim.get_swa_avg_fn())
    submodule("utils")
    _checkpoint.install()
    names = """Dataset IterableDataset TensorDataset ConcatDataset Subset random_split DataLoader SequentialSampler RandomSampler
    default_collate SubsetRandomSampler WeightedRandomSampler BatchSampler get_worker_info"""
    add(submodule("utils.data"), names, vars(_data))
    rt.utils.data.dataloader = rt.utils.data.sampler = rt.utils.data.dataset = rt.utils.data
    never = {"is_available": lambda: False, "device_count": lambda: 0}
    submodule("cuda", **never, manual_seed=lambda seed: None, manual_seed_all=lambda seed: None, empty_cache=lambda: None)
    submodule("backends")
    submodule("backends.mps", **never)
    submodule("backends.cudnn", **never, benchmark=False, deterministic=False, enabled=False)
    _dispatch.install()
    rt.cuda.synchronize, rt.cuda.memory_allocated, rt.cuda.max_memory_allocated = lambda device=None: None, lambda device=None: 0, lambda device=None: 0
    submodule("version", cuda=None)
    modules = submodule("nn.modules", **{name: value for name, value in vars(rt.nn).items() if isinstance(value, type)})
    for name in "conv batchnorm linear loss pooling activation container dropout normalization module padding sparse rnn transformer".split():
        setattr(modules, name, modules)
        sys.modules[f"rustorch.nn.modules.{name}"] = modules
    for name in ("parameter", "buffer", "module"):
        setattr(modules, f"register_module_{name}_registration_hook", _layers.for_all_plain(name))
    modules.register_module_forward_pre_hook, modules.register_module_forward_hook = _layers.for_all_plain("before"), _layers.for_all("after")
    modules.register_module_full_backward_pre_hook = _layers.for_all_plain("before_backward")
    modules.register_module_full_backward_hook = _layers.for_all_plain("backward", "old_backward")
    modules.register_module_backward_hook = _layers.for_all_plain("old_backward", "backward")
    modules._BatchNorm, modules._ConvNd = _layers.BatchNorm, (rt.nn.Conv2d, rt.nn.ConvTranspose2d)
    rt.optim.lr_scheduler._LRScheduler = rt.optim.lr_scheduler.LRScheduler
    rt.__version__ = "0.1.0"
    rt.typename = lambda obj: obj.type() if isinstance(obj, rt.Tensor) else f"{type(obj).__module__}.{type(obj).__name__}"
    for name, method in (("log1p", None), ("atan", None), ("tan", None), ("expm1", None), ("log2", None), ("log10", None)):
        setattr(rt, name, _tensors.function(name))
    rt.compile = lambda model=None, **options: model if model is not None else lambda function: function
    rt.set_float32_matmul_precision = rt.use_deterministic_algorithms = rt.set_printoptions = lambda *args, **options: None
    rt.initial_seed, rt.set_num_interop_threads = _tensors.initial_seed, lambda threads: None
    native_where, native_cat, native_stack = rt.where, rt.cat, rt.stack
    rt.where = lambda condition, *values: native_where(condition, *values) if values else condition.nonzero(as_tuple=True)
    rt.cat = rt.concat = rt.concatenate = lambda tensors, dim=0, *, axis=None: native_cat(tensors, dim if axis is None else axis)
    rt.stack = lambda tensors, dim=0, *, axis=None: native_stack(tensors, dim if axis is None else axis)
    for name in ("cat", "stack", "where"):
        getattr(rt, name).__name__ = name
    for dtype, name in _operations.TYPES.items():
        if "Complex" not in name:
            setattr(rt, name, tensor_type(name, dtype))
    rt.contiguous_format, rt.preserve_format, rt.channels_last = "contiguous", "preserve", "channels_last"
    _derivatives.install()
    _functions.install()
    _linalg.install()
    _special.install()
    _spectral.install()
    _distributions.install()
    _sparse.install()
    _testing.install()
    _functions.take_numbers_of_numpy()
    _modules.refuse_uninitialized()
    name_functions()
    _dispatch.replace_functions()
    # `rustorch.nothing` then says where to look.
    rt.__getattr__ = missing("rustorch")
    rt.nn.__getattr__, rt.nn.functional.__getattr__ = missing("rustorch.nn"), missing("rustorch.nn.functional")
    # The package takes over the names in this list.
    rt.__all__ = [name for name in vars(rt) if not name.startswith("_")] + ["__getattr__", "__version__"]
