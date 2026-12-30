"""`rustorch.nn`: the layers, losses, functions and starting weights."""

import functools
import inspect
import itertools
import math
import warnings
from collections import namedtuple
from types import MappingProxyType

import rustorch._native as rt
from rustorch._gradients import BackwardHook, RemovableHandle
from rustorch._tensors import DTYPES, Tensor, drawn, full, in_single, inexact, no_grad, not_available, real_only, submodule, target, tensor

nn = rt.nn
F = nn.functional
Module = nn.Module


class _IncompatibleKeys(namedtuple("IncompatibleKeys", ("missing_keys", "unexpected_keys"))):
    __slots__ = ()

    def __repr__(self):
        return super().__repr__() if self.missing_keys or self.unexpected_keys else "<All keys matched successfully>"


def convert(module, dtype, changes=inexact):
    """Changes the dtype of all floats in the module, in place, and that of the complex numbers for `to`."""
    if dtype is not None and not (DTYPES[str(dtype)].is_floating_point or DTYPES[str(dtype)].is_complex):
        raise TypeError(f"nn.Module.to only accepts floating point or complex dtypes, but got desired dtype={dtype}")
    for value in itertools.chain(module.parameters(), module.buffers()):
        if dtype is not None and changes(value) and value.dtype != dtype:
            value._become(value.detach().to(dtype))
    return module


def apply(self, function):
    for child in self.children():
        child.apply(function)
    function(self)
    return self


def requires_grad_(self, requires_grad=True):
    for parameter in self.parameters():
        parameter.requires_grad_(requires_grad)
    return self


def get_submodule(self, target):
    module = self
    for name in filter(None, target.split(".")):
        module = getattr(module, name, None)
        if not isinstance(module, Module):
            raise AttributeError(f"{type(self).__name__} has no submodule '{target}'")
    return module


native_register_parameter = Module.register_parameter


def register_parameter(self, name, parameter):
    if parameter is not None and not isinstance(parameter, nn.Parameter):
        raise TypeError(f"cannot assign '{type(parameter).__name__}' object to parameter '{name}' (nn.Parameter or None required)")
    native_register_parameter(self, name, parameter)


def every_module(module, prefix=""):
    """This module and everything inside it, also those that appear several times."""
    yield prefix, module
    for name, child in module._members.items():
        if isinstance(child, Module):
            yield from every_module(child, f"{prefix}.{name}" if prefix else name)


def own_tensors(module, buffers):
    names = module._buffer_names
    return [(name, value) for name, value in module._members.items() if isinstance(value, Tensor) and (name in names) == buffers]


def named_modules(self, memo=None, prefix="", remove_duplicate=True):
    if memo is None and not prefix and remove_duplicate:
        return native_named_modules(self)
    if not remove_duplicate:
        return every_module(self, prefix)
    memo = set() if memo is None else memo
    return [(name, module) for name, module in every_module(self, prefix) if module not in memo and not memo.add(module)].__iter__()


native_named_modules = Module.named_modules


def named_tensors(native, kind):
    """`named_parameters` or `named_buffers` with the options of PyTorch."""

    def named(self, prefix="", recurse=True, remove_duplicate=True):
        if remove_duplicate:
            found = native(self)
        else:
            whole = ((path + "." if path else "", module) for path, module in every_module(self))
            found = ((path + name, value) for path, module in whole for name, value in own_tensors(module, kind == "buffers"))
        if not recurse:
            found = iter([(name, value) for name, value in found if "." not in name])
        return ((f"{prefix}.{name}", value) for name, value in found) if prefix else found

    return named


def values_of(name):
    return lambda self, recurse=True: (value for _, value in getattr(self, name)(recurse=recurse))


def members(kind):
    """The direct members of a module. They can be read, but not changed, through this."""

    def find(self):
        if kind == "modules":
            return MappingProxyType(dict(self.named_children()))
        return MappingProxyType(dict(getattr(self, f"named_{kind}")(recurse=False)))

    return property(find)


native_state_dict, native_load, native_zero_grad = Module.state_dict, Module.load_state_dict, Module.zero_grad


def has_extra_state(module):
    return type(module).get_extra_state is not Module.get_extra_state


def is_special(module):
    """Whether saving and loading needs more than copying all numbers."""
    lazy = any(nn.parameter.is_lazy(value) for value in module._members.values())
    return lazy or has_extra_state(module) or module._hooks is not None and any(module._hooks[2:])


def save_state(module, destination, prefix, keep_vars):
    for hook in hooks_of(module, "save"):
        hook(module, prefix, keep_vars)
    unsaved = module._non_persistent_buffers_set
    for name, value in own_tensors(module, False) + own_tensors(module, True):
        if name not in unsaved:
            destination[prefix + name] = value if keep_vars or nn.parameter.is_lazy(value) else value.detach()
    if has_extra_state(module):
        destination[f"{prefix}_extra_state"] = module.get_extra_state()
    for name, child in module._members.items():
        if isinstance(child, Module):
            save_state(child, destination, f"{prefix}{name}.", keep_vars)
    for hook in hooks_of(module, "saved"):
        changed = hook(module, destination, prefix, {})
        destination = destination if changed is None else changed
    return destination


def load_state_dict(self, state_dict, strict=True, assign=False):
    """Copies the values into this module, or with `assign` uses these tensors themselves."""
    paths = [(f"{path}." if path else "", module) for path, module in every_module(self)]
    if not assign and not any(is_special(module) for _, module in paths) or not hasattr(state_dict, "items"):
        return native_load(self, state_dict, strict)
    state, missing, unexpected, errors, extras = type(native_state_dict(nn.Identity()))(state_dict), [], [], [], []
    for prefix, module in paths:
        for hook in hooks_of(module, "load"):
            hook(module, state, prefix, {}, strict, missing, unexpected, errors)
        for name, own in own_tensors(module, False) + own_tensors(module, True):
            new = state.get(prefix + name)
            if new is None:
                continue
            if nn.parameter.is_lazy(own) and nn.parameter.is_lazy(new):
                state[prefix + name] = own
            elif nn.parameter.is_lazy(own):
                own.materialize(new.shape)
            if assign and tuple(new.shape) == tuple(own.shape):
                setattr(module, name, nn.Parameter(new, own.requires_grad) if isinstance(own, nn.Parameter) else new)
        if has_extra_state(module):
            key = f"{prefix}_extra_state"
            if key in state:
                extras.append((module, state.pop(key)))
            else:
                missing.append(key)
    result = native_load(self, state, False)
    result = _IncompatibleKeys(missing + result.missing_keys, unexpected + result.unexpected_keys)
    for module, extra in extras:
        module.set_extra_state(extra)
    for module in children_first(self):
        for hook in hooks_of(module, "loaded"):
            if hook(module, result) is not None:
                raise AssertionError("Hooks registered with `register_load_state_dict_post_hook` have to change the keys in place, not return new ones")
    # Only now, because a hook can forgive missing keys.
    if strict:
        kinds = ("Unexpected", result.unexpected_keys), ("Missing", result.missing_keys)
        errors = [f"{kind} key(s) in state_dict: " + ", ".join(f'"{name}"' for name in names) + ". " for kind, names in kinds if names][::-1] + errors
    if errors:
        raise RuntimeError(f"Error(s) in loading state_dict for {type(self).__name__}:\n\t" + "\n\t".join(errors))
    return result


def children_first(module):
    for child in module._members.values():
        if isinstance(child, Module):
            yield from children_first(child)
    yield module


def without_result(hook, *args):
    if hook(*args) is not None:
        raise RuntimeError("state_dict post-hook must return None")


def register_state_dict_post_hook(self, hook):
    # Not a function inside of this one, which pickle could not save.
    return self._register_state_dict_hook(functools.partial(without_result, hook))


def get_extra_state(self):
    raise RuntimeError("Reached a code path in Module.get_extra_state() that should never be called.")


def set_extra_state(self, state):
    raise RuntimeError("Reached a code path in Module.set_extra_state() that should never be called.")


def set_submodule(self, target, module, strict=False):
    if not target:
        raise ValueError("Cannot set the submodule without a target name!")
    path, _, name = target.rpartition(".")
    parent = get_submodule(self, path)
    if (strict or path) and not isinstance(getattr(parent, name, None), Module) and strict:
        raise AttributeError(f"{type(parent).__name__} has no attribute `{name}`")
    if not isinstance(module, Module):
        raise ValueError(f"`module` is not an nn.Module, found {type(module)}")
    setattr(parent, name, module)


def change_all(self, function, recurse=True):
    """PyTorch's `_apply`: replaces the values of all parameters and buffers."""
    for value in itertools.chain(self.parameters(recurse), self.buffers(recurse)):
        value._become(function(value.detach()))
    return self


def state_dict(self, *old, destination=None, prefix="", keep_vars=False):
    if old:  # The old order without names.
        destination, prefix, keep_vars = (*old, prefix, keep_vars)[:3] if len(old) < 3 else old[:3]
    if keep_vars or any(is_special(module) for _, module in every_module(self)):
        return save_state(self, type(native_state_dict(nn.Identity()))() if destination is None else destination, prefix, keep_vars)
    state = native_state_dict(self)
    if not prefix and destination is None:
        return state
    destination = type(state)() if destination is None else destination
    destination.update((prefix + name, value) for name, value in state.items())
    return destination


def zero_grad(self, set_to_none=True):
    if set_to_none:
        return native_zero_grad(self)
    for parameter in self.parameters():
        if parameter.grad is not None:
            parameter.grad.zero_()


def replace_children(self, modules):
    """Numbers the children again after one was added or removed in the middle."""
    for name in [name for name, _ in list(self.named_children())]:
        delattr(self, name)
    for index, module in enumerate(modules):
        self.add_module(str(index), module)


def insert(self, index, module):
    modules = list(self)
    if not -len(modules) <= index <= len(modules):
        raise IndexError(f"Index out of range: {index}")
    modules.insert(index, module)
    replace_children(self, modules)
    return self


def extend(self, modules):
    for module in list(modules):
        self.append(module)
    return self


def delete(self, index):
    modules = list(self)
    del modules[index]
    replace_children(self, modules)


def pop(self, index):
    module = self[index]
    delete(self, index)
    return module


def joined(self, other):
    result = type(self)()
    return result.extend(self).extend(other)


def install_module():
    for kind in ("parameters", "buffers"):
        setattr(Module, f"named_{kind}", named_tensors(getattr(Module, f"named_{kind}"), kind))
        setattr(Module, kind, values_of(f"named_{kind}"))
    for kind in ("parameters", "buffers", "modules"):
        setattr(Module, f"_{kind}", members(kind))
    for container in (nn.Sequential, nn.ModuleList):
        for name, method in {"insert": insert, "extend": extend, "pop": pop, "__delitem__": delete, "__add__": joined}.items():
            setattr(container, name, method)
    methods = {
        "to": lambda self, *args, **options: convert(self, target(args, **options)), "cpu": lambda self: self, "cuda": not_available,
        "float": lambda self: convert(self, "float32", rt.is_floating_point), "double": lambda self: convert(self, "float64", rt.is_floating_point), "apply": apply,
        "state_dict": state_dict, "zero_grad": zero_grad, "half": lambda self: convert(self, "float16", rt.is_floating_point), "bfloat16": lambda self: convert(self, "bfloat16", rt.is_floating_point), "share_memory": lambda self: self,
        "type": lambda self, dtype: convert(self, dtype), "compile": lambda self, *args, **options: None,
        "get_parameter": lambda self, target: dict(self.named_parameters())[target], "get_buffer": lambda self, target: dict(self.named_buffers())[target],
        "children": lambda self: (child for _, child in self.named_children()), "modules": lambda self: (module for _, module in self.named_modules()),
        "requires_grad_": requires_grad_, "get_submodule": get_submodule, "register_parameter": register_parameter,
        "register_module": Module.add_module, "register_forward_pre_hook": hook_adder("before"), "register_forward_hook": hook_adder("after"),
        "register_full_backward_hook": hook_adder("backward"), "register_full_backward_pre_hook": hook_adder("before_backward"), "register_backward_hook": hook_adder("old_backward"),
        "register_state_dict_pre_hook": hook_adder("save"), "register_state_dict_post_hook": register_state_dict_post_hook,
        "_register_state_dict_hook": hook_adder("saved"), "register_load_state_dict_pre_hook": hook_adder("load"),
        "_register_load_state_dict_pre_hook": lambda self, hook, with_module=False: self.register_load_state_dict_pre_hook(
            hook if with_module else lambda module, *args: hook(*args)
        ),
        "register_load_state_dict_post_hook": hook_adder("loaded"), "load_state_dict": load_state_dict, "get_extra_state": get_extra_state,
        "set_extra_state": set_extra_state, "set_submodule": set_submodule, "named_modules": named_modules, "_apply": change_all,
        "to_empty": lambda self, *, device, recurse=True: on_cpu(device) or self,
        "_get_name": lambda self: type(self).__name__, "_version": 1, "dump_patches": False, "call_super_init": False,
    }
    for key, method in methods.items():
        setattr(Module, key, method)


HOOKS = ("before", "after", "save", "saved", "load", "loaded", "backward", "before_backward", "old_backward")
# The hooks for all modules by their kind. The last three run when a module gets a new member.
FOR_ALL = {kind: {} for kind in (*HOOKS, "parameter", "buffer", "module")}


def entries(module, kind):
    """The hooks of a module, after those for all modules."""
    # A module from an older file has fewer kinds.
    own = {} if module._hooks is None or len(module._hooks) <= HOOKS.index(kind) else module._hooks[HOOKS.index(kind)]
    return [*FOR_ALL[kind].items(), *own.items()]


def hooks_of(module, kind):
    return [hook for _, (hook, *_) in entries(module, kind)]


def registered(kind, module, name, value):
    for hook, *_ in list(FOR_ALL[kind].values()) if kind != "parameter" or value is not None else ():
        changed = hook(module, name, value)
        value = value if changed is None else changed
    return value


def for_all(kind, other=None):
    def register(hook, *, with_kwargs=False, always_call=False):
        if other and FOR_ALL[other]:
            raise RuntimeError("Cannot use both regular backward hooks and full backward hooks as a global Module hook. Please use only one of them.")
        rt._use_hooks_for_all()
        return add_hook(FOR_ALL[kind], (hook, with_kwargs, always_call))

    return register


def for_all_plain(kind, other=None):
    register = for_all(kind, other)
    return lambda hook: register(hook)


def call_with_hooks(module, args, options):
    """Calls `forward` between the functions that `register_forward_pre_hook` and `register_forward_hook` added."""
    options, called = options or {}, set()
    try:
        for _, (hook, with_options, _) in entries(module, "before"):
            changed = hook(module, args, options) if with_options else hook(module, args)
            if changed is None:
                continue
            if with_options:
                if not isinstance(changed, tuple) or len(changed) != 2:
                    raise RuntimeError(f"forward pre-hook must return None or a tuple of (new_args, new_kwargs), but got {changed}.")
                args, options = changed
            else:
                args = changed if isinstance(changed, tuple) else (changed,)
        backward, before_backward = hooks_of(module, "backward"), hooks_of(module, "before_backward")
        around = BackwardHook(module, backward, before_backward) if backward or before_backward else None
        if around is not None:
            args = around.setup_input_hook(args)
        result = module.forward(*args, **options)
        for handle, (hook, with_options, _) in entries(module, "after"):
            called.add(handle)
            changed = hook(module, args, options, result) if with_options else hook(module, args, result)
            result = result if changed is None else changed
        if around is not None:
            result = around.setup_output_hook(result)
        old = hooks_of(module, "old_backward")
        if old:
            watch(module, result, old)
        return result
    except Exception:
        for handle, (hook, with_options, always) in entries(module, "after"):
            if always and handle not in called:
                try:
                    hook(module, args, options, None) if with_options else hook(module, args, None)
                except Exception as other:
                    warnings.warn(f"a forward hook with always_call=True raised an error, which is left out because forward raised another one: {other}", stacklevel=3)
        raise


def watch(module, result, hooks):
    """Runs the functions of `register_backward_hook` after the last operation of a module."""
    while not isinstance(result, rt.Tensor):
        result = next((value for value in result.values() if isinstance(value, rt.Tensor)), None) if isinstance(result, dict) else result[0]
    if result is not None and result.grad_fn is not None:
        for hook in hooks:
            result.grad_fn.register_hook(functools.partial(hook, module))


def add_hook(hooks, hook, prepend=False):
    handle = RemovableHandle(hooks)
    others = dict(hooks) if prepend else {}
    if prepend:
        hooks.clear()
    hooks[handle.id] = hook
    hooks.update(others)
    return handle


def hook_adder(kind):
    def register(self, hook, *, prepend=False, with_kwargs=False, always_call=False):
        if self._hooks is None or len(self._hooks) < len(HOOKS):
            self._hooks = (*(self._hooks or ()), *({} for _ in HOOKS[len(self._hooks or ()) :]))
        full, old = "backward", "old_backward"
        if kind in (full, old) and self._hooks[HOOKS.index(old if kind == full else full)]:
            raise RuntimeError("Cannot use both regular backward hooks and full backward hooks on a single Module. Please use only one of them.")
        return add_hook(self._hooks[HOOKS.index(kind)], (hook, with_kwargs, always_call), prepend)

    return register


def several(name, value, dims):
    """`value` for each dimension."""
    if isinstance(value, (tuple, list)):
        if len(value) not in (1, dims):
            raise RuntimeError(f"{name} must be one int or {dims}, but got {list(value)}")
        value = tuple(value)
        return value * dims if len(value) == 1 else value
    return (value,) * dims


def number_pair(name, value):
    return rt._size_pair(name, value)


def reset_weights(self):
    """New starting weights, in the same parameters."""
    fresh = rt._random_parameters(list(self.weight.shape), self.bias is not None, self.weight.dtype)
    for parameter, values in zip((self.weight, self.bias), fresh):
        if parameter is not None:
            parameter.data.copy_(values.detach())


def reset_scale(self):
    for name, value in (("weight", 1), ("bias", 0), ("running_mean", 0), ("running_var", 1), ("num_batches_tracked", 0)):
        tensor = getattr(self, name, None)
        if tensor is not None:
            tensor.data.fill_(value)


def random_weights(layer, shape, bias, dtype):
    weight, bias = rt._random_parameters(shape, bias, dtype or rt.get_default_dtype())
    layer.weight = nn.Parameter(weight)
    set_optional(layer, "bias", bias)


def set_optional(layer, name, value):
    """A parameter, or None in its place."""
    if value is None:
        layer.register_parameter(name, None)
    else:
        setattr(layer, name, nn.Parameter(value))


def on_cpu(device):
    if device is not None:
        rt.device(device)


class Linear(Module):
    reset_parameters = reset_weights

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        random_weights(self, [out_features, in_features], bias, dtype)
        self.in_features, self.out_features = in_features, out_features

    def forward(self, input):
        return F.linear(input, self.weight, self.bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class Conv2d(Module):
    reset_parameters = reset_weights

    def __init__(
        self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode="zeros",
        device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        if padding_mode not in ("zeros", "reflect", "replicate", "circular"):
            raise ValueError(f"padding_mode must be one of 'zeros', 'reflect', 'replicate', 'circular', but got padding_mode='{padding_mode}'")
        if groups <= 0:
            raise ValueError("groups must be a positive integer")
        if in_channels % groups:
            raise ValueError("in_channels must be divisible by groups")
        if out_channels % groups:
            raise ValueError("out_channels must be divisible by groups")
        self.kernel_size, self.stride = number_pair("kernel_size", kernel_size), number_pair("stride", stride)
        if isinstance(padding, str):
            if padding not in ("same", "valid"):
                raise ValueError(f"Invalid padding string {padding!r}, should be one of 'valid', 'same'")
            if padding == "same" and self.stride != (1, 1):
                raise ValueError("padding='same' is not supported for strided convolutions")
            self.padding = padding
        else:
            self.padding = number_pair("padding", padding)
        self.dilation, self.groups, self.padding_mode = number_pair("dilation", dilation), groups, padding_mode
        random_weights(self, [out_channels, in_channels // groups, *self.kernel_size], bias, dtype)
        self.in_channels, self.out_channels = in_channels, out_channels

    def padded(self, input):
        """The input with the border of another `padding_mode`, and the zeros that are left to add."""
        if self.padding_mode == "zeros":
            return input, self.padding
        sizes = []
        for index in range(len(self.kernel_size) - 1, -1, -1):
            around = self.dilation[index] * (self.kernel_size[index] - 1)
            if self.padding == "same":
                sizes += [around // 2, around - around // 2]
            else:
                sizes += [0 if self.padding == "valid" else self.padding[index]] * 2
        return F.pad(input, sizes, self.padding_mode), 0

    def forward(self, input):
        input, padding = self.padded(input)
        return F.conv2d(input, self.weight, self.bias, self.stride, padding, self.dilation, self.groups)

    def extra_repr(self):
        text = f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}"
        if self.padding != (0,) * len(self.kernel_size):
            text += f", padding={self.padding}"
        if self.dilation != (1,) * len(self.dilation):
            text += f", dilation={self.dilation}"
        if self.groups != 1:
            text += f", groups={self.groups}"
        text += "" if self.bias is not None else ", bias=False"
        return text if self.padding_mode == "zeros" else text + f", padding_mode={self.padding_mode}"


native_embedding = F.embedding


def embedding(input, weight, padding_idx=None):
    """The rows of `weight`. The row `padding_idx` gets no gradient."""
    result = native_embedding(input, weight)
    if padding_idx is None:
        return result
    return rt.where((input == padding_idx % weight.shape[0]).unsqueeze(-1), result.detach(), result)


class Embedding(Module):
    def __init__(
        self, num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None,
        _freeze=False, device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        if padding_idx is not None:
            if not -num_embeddings <= padding_idx < num_embeddings:
                raise AssertionError("Padding_idx must be within num_embeddings")
            padding_idx %= num_embeddings
        self.padding_idx, self.max_norm, self.norm_type = padding_idx, max_norm, norm_type
        self.scale_grad_by_freq, self.sparse = scale_grad_by_freq, sparse
        if _weight is None:
            self.weight = nn.Parameter(rt.randn(num_embeddings, embedding_dim, dtype=dtype or rt.get_default_dtype()), requires_grad=not _freeze)
            if padding_idx is not None:
                self.weight.data[padding_idx] = 0
        elif tuple(_weight.shape) != (num_embeddings, embedding_dim):
            raise AssertionError("Shape of weight does not match num_embeddings and embedding_dim")
        else:
            self.weight = nn.Parameter(_weight.detach(), requires_grad=not _freeze)
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim

    def forward(self, input):
        return F.embedding(input, self.weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse)

    def reset_parameters(self):
        self.weight.data.normal_()
        if self.padding_idx is not None:
            self.weight.data[self.padding_idx] = 0

    @classmethod
    def from_pretrained(cls, embeddings, freeze=True, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
        if embeddings.ndim != 2:
            raise AssertionError("Embeddings parameter is expected to be 2-dimensional")
        return cls(*embeddings.shape, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, embeddings, freeze)

    def extra_repr(self):
        text = f"{self.num_embeddings}, {self.embedding_dim}"
        for name, usual in (("padding_idx", None), ("max_norm", None), ("norm_type", 2), ("scale_grad_by_freq", False)):
            if getattr(self, name) != usual:
                text += f", {name}={getattr(self, name)}"
        return text + (", sparse=True" if self.sparse else "")


class LayerNorm(Module):
    reset_parameters = reset_scale

    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, bias=True, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps, self.elementwise_affine = eps, elementwise_affine
        shape, dtype = self.normalized_shape, dtype or rt.get_default_dtype()
        set_optional(self, "weight", rt.ones(shape, dtype=dtype) if elementwise_affine else None)
        set_optional(self, "bias", rt.zeros(shape, dtype=dtype) if elementwise_affine and bias else None)

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class BatchNorm(Module):
    """Normalizes each channel with the mean and the variance of the batch, and in `eval` mode with the
    averages of those that it has seen."""

    reset_parameters = reset_scale

    def reset_running_stats(self):
        if self.track_running_stats:
            self.running_mean.zero_()
            self.running_var.fill_(1)
            self.num_batches_tracked.zero_()

    def __init__(
        self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        self.num_features, self.eps, self.momentum = num_features, eps, momentum
        self.affine, self.track_running_stats = affine, track_running_stats
        ones, zeros = (create(num_features, dtype=dtype or rt.get_default_dtype()) for create in (rt.ones, rt.zeros))
        set_optional(self, "weight", ones if affine else None)
        set_optional(self, "bias", zeros if affine else None)
        self.register_buffer("running_mean", zeros.clone() if track_running_stats else None)
        self.register_buffer("running_var", ones.clone() if track_running_stats else None)
        self.register_buffer("num_batches_tracked", rt.zeros((), dtype="int64") if track_running_stats else None)

    def forward(self, input):
        if input.ndim not in self.dimensions:
            raise ValueError(f"expected {self.expected} input (got {input.ndim}D input)")
        learn = self.training and self.track_running_stats
        momentum = 0.0 if self.momentum is None else self.momentum
        if learn and self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:  # The average of everything so far.
                momentum = 1.0 / self.num_batches_tracked.item()
        mean, var = (self.running_mean, self.running_var) if learn or not self.training else (None, None)
        training = self.training or mean is None and var is None
        return F.batch_norm(input, mean, var, self.weight, self.bias, training, momentum, self.eps)

    def extra_repr(self):
        return (
            f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}, "
            f"track_running_stats={self.track_running_stats}"
        )


class BatchNorm1d(BatchNorm):
    dimensions, expected = (2, 3), "2D or 3D"


class BatchNorm2d(BatchNorm):
    dimensions, expected = (4,), "4D"


native_dropout, native_gelu = F.dropout, F.gelu


class AdaptiveAvgPool2d(Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, input):
        return F.adaptive_avg_pool2d(input, self.output_size)

    def extra_repr(self):
        return f"output_size={self.output_size}"


class Dropout(Module):
    """While training, replaces random elements by 0 and scales up the others. `inplace` is accepted, but
    the input keeps its values."""

    def __init__(self, p=0.5, inplace=False):
        super().__init__()
        native_dropout(rt.zeros(0), p, False)  # Checks the probability.
        self.p, self.inplace = p, inplace

    def forward(self, input):
        return native_dropout(input, self.p, self.training)

    def extra_repr(self):
        return f"p={self.p}, inplace={self.inplace}"


class Dropout2d(Dropout):
    """Drops whole channels."""

    def forward(self, input):
        return dropout2d(input, self.p, self.training)


class Identity(Module):
    def __init__(self, *args, **options):
        super().__init__()

    def forward(self, input):
        return input


class ModuleDict(Module):
    def __init__(self, modules=None):
        super().__init__()
        self.update(modules or {})

    def update(self, modules):
        for name, module in modules.items() if hasattr(modules, "items") else modules:
            self.add_module(name, module)

    def keys(self):
        return [name for name, _ in self.items()]

    def values(self):
        return [module for _, module in self.items()]

    def items(self):
        return list(self.named_children())

    def __getitem__(self, name):
        if name not in self:
            raise KeyError(name)
        return getattr(self, name)

    def __setitem__(self, name, module):
        self.add_module(name, module)

    def __delitem__(self, name):
        delattr(self, name)

    def __contains__(self, name):
        return name in self.keys()

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())


REQUIRED = object()


def layer(name, function, text="", **defaults):
    """A layer without weights that calls `function` with its settings."""
    settings = {"self": REQUIRED, **defaults}
    kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
    signature = inspect.Signature([inspect.Parameter(key, kind, default=inspect.Parameter.empty if value is REQUIRED else value) for key, value in settings.items()])

    def init(self, *args, **options):
        Module.__init__(self)
        try:
            bound = signature.bind(self, *args, **options)
        except TypeError as error:
            raise TypeError(f"{name}() {error}; it takes {', '.join(defaults) or 'none'}") from None
        bound.apply_defaults()
        for key in defaults:
            setattr(self, key, bound.arguments[key])

    init.__signature__ = signature

    def forward(self, input):
        return function(input, **{key: getattr(self, key) for key in defaults if key != "inplace"})

    def extra_repr(self):
        values = {key: getattr(self, key) for key in defaults}
        shown = text.format(**values)
        return shown + (", inplace=True" if shown else "inplace=True") if values.get("inplace") else shown

    return type(name, (Module,), {"__init__": init, "forward": forward, "extra_repr": extra_repr, "__module__": "rustorch.nn"})


# Functions of rustorch.nn.functional. `inplace` is accepted, but the input keeps its values.


def activation(method):
    return lambda input, inplace=False: getattr(input, method)()


def softmax(input, dim=None, _stacklevel=3, dtype=None):
    if dim is None:
        raise TypeError("softmax() needs a dim")
    return input.softmax(dim, dtype)


def log_softmax(input, dim=None, _stacklevel=3, dtype=None):
    if dim is None:
        raise TypeError("log_softmax() needs a dim")
    return input.log_softmax(dim, dtype)


def leaky_relu(input, negative_slope=0.01, inplace=False):
    if isinstance(negative_slope, rt.Tensor) and negative_slope.requires_grad:
        raise TypeError("leaky_relu(): argument 'negative_slope' must be Number, not Tensor")
    return input._leaky_relu(negative_slope)


@in_single
def elu(input, alpha=1.0, inplace=False):
    # The other branch must not reach the exponential, or its infinity would spoil the gradient.
    straight = input >= 0
    line = input if alpha == 1 else rt.where(input == 0, alpha * input, input)
    return rt.where(straight, line, alpha * (rt.where(straight, 0.0, input).exp() - 1))


@in_single
def silu(input, inplace=False):
    return input * input.sigmoid()


def relu6(input, inplace=False):
    return hardtanh(input, 0.0, 6.0)


def hardtanh(input, min_val=-1.0, max_val=1.0, inplace=False):
    # `clamp` also passes the gradient on at the limits.
    outside, input = (input <= min_val) | (input >= max_val), input._bent()
    return rt.where(outside, input.detach().clamp(min_val, max_val), input)


@in_single
def hardsigmoid(input, inplace=False):
    return hardtanh(input + 3, 0.0, 6.0) / 6


@in_single
def hardswish(input, inplace=False):
    return input._hardswish()


@in_single
def softplus(input, beta=1.0, threshold=20.0):
    scaled = input * beta
    return rt.where(scaled > threshold, input, scaled.clamp(max=threshold).exp().log1p() / beta)


@in_single
def gelu(input, approximate="none"):
    return native_gelu(input, approximate=approximate)


def dropout2d(input, p=0.5, training=True, inplace=False):
    """Drops whole channels."""
    shape = tuple(input.shape[:2]) + (1,) * (input.ndim - 2)
    return input * F.dropout(rt.ones(shape, dtype=input.dtype), p, training) if training else input


def reduced(losses, reduction):
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"{reduction} is not a valid value for reduction")
    return losses if reduction == "none" else getattr(losses, reduction)()


def class_losses(input, target, weight, ignore_index, reduction, smoothing=0.0):
    """The losses of log-probabilities for the classes in `target`."""
    if target.dtype not in ("int64", "uint8"):
        raise RuntimeError(f"expected scalar type Long but found {target.dtype}")
    target = target.long()
    dim = min(input.ndim, 2) - 1
    kept = target != ignore_index
    index = rt.where(kept, target, 0).unsqueeze(dim)
    weights = kept.to(input.dtype)
    if weight is not None:
        weights = weights * weight[index.squeeze(dim)]
    losses = -input.gather(dim, index).squeeze(dim) * weights
    if smoothing:
        spread = -input if weight is None else -input * weight.reshape((-1,) + (1,) * (input.ndim - dim - 1))
        spread = spread.sum(dim) * kept.to(input.dtype)
        losses = losses * (1 - smoothing) + spread * (smoothing / input.shape[dim])
    return losses.sum() / weights.sum() if reduction == "mean" else reduced(losses, reduction)


native_cross_entropy = F.cross_entropy
native_mse_loss = F.mse_loss


@in_single
def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0):
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError(f"label_smoothing must be between 0.0 and 1.0. Got: {label_smoothing}")
    if target.is_floating_point() and target.shape == input.shape:
        dim = min(input.ndim, 2) - 1
        classes = input.shape[dim]
        target = target * (1 - label_smoothing) + label_smoothing / classes
        losses = -(input.log_softmax(dim) * target)
        if weight is not None:
            losses = losses * weight.reshape((-1,) + (1,) * (input.ndim - dim - 1))
        losses = losses.sum(dim)
        return losses.sum() / (input.numel() / classes) if reduction == "mean" else reduced(losses, reduction)
    target = target.long() if target.dtype == "uint8" else target
    if weight is None and label_smoothing == 0:
        return native_cross_entropy(input, target, ignore_index=ignore_index, reduction=reduction)
    native_cross_entropy(input.detach(), target, ignore_index=ignore_index, reduction="none")  # Checks the arguments.
    return class_losses(input.log_softmax(min(input.ndim, 2) - 1), target, weight, ignore_index, reduction, label_smoothing)


@in_single
def nll_loss(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):
    real_only("nll_loss", input)
    return class_losses(input, target, weight, ignore_index, reduction)


def weighted(losses, input, weight):
    if weight.shape != input.shape:
        raise ValueError("Weights and input must have the same size.")
    return losses * weight


def weighted_mean(losses, input, weight, reduction):
    losses = weighted(losses, input, weight)
    return losses.sum() / weight.sum() if reduction == "mean" else reduced(losses, reduction)


@in_single
def mse_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    if weight is not None:
        return weighted_mean((input - target).square(), input, weight, reduction)
    return native_mse_loss(input, target, reduction=reduction)


@in_single
def l1_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    distance = (input - target).abs()
    return reduced(distance, reduction) if weight is None else weighted_mean(distance, input, weight, reduction)


@in_single
def huber_loss(input, target, reduction="mean", delta=1.0, weight=None):
    real_only("huber_loss", input, target)
    difference = input - target
    distance = difference.abs()
    losses = rt.where(distance < delta, 0.5 * difference.square(), delta * (distance - 0.5 * delta))
    return reduced(losses if weight is None else weighted(losses, input, weight), reduction)


@in_single
def smooth_l1_loss(input, target, size_average=None, reduce=None, reduction="mean", beta=1.0):
    return huber_loss(input, target, reduction, beta) / beta if beta else l1_loss(input, target, reduction=reduction)


def same_size(input, target):
    if input.shape != target.shape:
        raise ValueError(f"Target size ({target.shape}) must be the same as input size ({input.shape})")


@in_single
def binary_cross_entropy(input, target, weight=None, size_average=None, reduce=None, reduction="mean"):
    same_size(input, target)
    if input.numel() and not bool(((input >= 0) & (input <= 1)).all()):
        raise RuntimeError("all elements of input should be between 0 and 1")
    losses = -(target * input.log().clamp(min=-100) + (1 - target) * (1 - input).log().clamp(min=-100))
    return reduced(losses if weight is None else losses * weight, reduction)


@in_single
def binary_cross_entropy_with_logits(input, target, weight=None, size_average=None, reduce=None, reduction="mean", pos_weight=None):
    same_size(input, target)
    # log(1 + exp(-input)) without an infinity.
    smallest = (-input).clamp(min=0).detach()
    log = smallest + ((-smallest).exp() + (-input - smallest).exp()).log()
    factor = 1 if pos_weight is None else 1 + (pos_weight - 1) * target
    losses = (1 - target) * input + factor * log
    return reduced(losses if weight is None else losses * weight, reduction)


def one_hot(tensor, num_classes=-1):
    if tensor.dtype != "int64":
        raise RuntimeError("one_hot is only applicable to index tensor of type LongTensor.")
    if num_classes == -1:
        num_classes = int(tensor.max()) + 1
    if tensor.numel() and not 0 <= int(tensor.min()) <= int(tensor.max()) < num_classes:
        raise RuntimeError("Class values must be non-negative and smaller than num_classes.")
    return (tensor.unsqueeze(-1) == rt.arange(num_classes)).long()


@in_single
def normalize(input, p=2.0, dim=1, eps=1e-12, out=None):
    result = input / input.norm(p, dim, True).clamp(min=eps)
    return result if out is None else out.copy_(result)


def pad(input, pad, mode="constant", value=None):
    if mode != "constant":
        raise NotImplementedError(f"pad with mode='{mode}' is not supported, only 'constant'")
    if len(pad) % 2 or len(pad) > 2 * input.ndim:
        raise RuntimeError("Padding length must be divisible by 2 and at most twice the number of dimensions of the input")
    for index in range(len(pad) // 2):
        dim, (before, after) = input.ndim - 1 - index, pad[2 * index : 2 * index + 2]
        size = input.shape[dim]
        kept = (slice(None),) * dim + (slice(max(0, -before), size - max(0, -after)),)
        parts = [input[kept]]
        for count, place in ((before, 0), (after, len(parts))):
            if count > 0:
                shape = list(input.shape)
                shape[dim] = count
                parts.insert(place if place == 0 else len(parts), full(tuple(shape), value or 0, dtype=input.dtype))
        input = rt.cat(parts, dim) if len(parts) > 1 else parts[0]
    return input


class Loss(Module):
    """The base of the losses: a function with settings."""

    names = ()

    def __init__(self, weight=None, reduction="mean", **settings):
        super().__init__()
        self.register_buffer("weight", weight)
        self.reduction = reduction
        for name, value in settings.items():
            setattr(self, name, value)

    def forward(self, input, target):
        options = {name: getattr(self, name) for name in self.names}
        return type(self).function(input, target, reduction=self.reduction, **options)


def loss(name, function, names=(), init=None):
    fields = {"names": names, "function": staticmethod(function), "__module__": "rustorch.nn"}
    if init is None:

        def init(self, size_average=None, reduce=None, reduction="mean"):
            Loss.__init__(self, None, reduction)

    return type(name, (Loss,), {**fields, "__init__": init})


def init_cross_entropy(self, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0):
    Loss.__init__(self, weight, reduction, ignore_index=ignore_index, label_smoothing=label_smoothing)


def init_nll(self, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):
    Loss.__init__(self, weight, reduction, ignore_index=ignore_index)


def init_bce(self, weight=None, size_average=None, reduce=None, reduction="mean"):
    Loss.__init__(self, weight, reduction)


def init_bce_logits(self, weight=None, size_average=None, reduce=None, reduction="mean", pos_weight=None):
    Loss.__init__(self, weight, reduction)
    self.register_buffer("pos_weight", pos_weight)


def init_smooth(self, size_average=None, reduce=None, reduction="mean", beta=1.0):
    Loss.__init__(self, None, reduction, beta=beta)


def init_huber(self, reduction="mean", delta=1.0):
    Loss.__init__(self, None, reduction, delta=delta)


def clip_grad_value_(parameters, clip_value, foreach=None):
    for parameter in [parameters] if isinstance(parameters, Tensor) else parameters:
        if parameter.grad is not None:
            parameter.grad.clamp_(-clip_value, clip_value)


def parameters_to_vector(parameters):
    return rt.cat([parameter.reshape(-1) for parameter in parameters])


def vector_to_parameters(vec, parameters):
    start = 0
    for parameter in parameters:
        parameter.data.copy_(vec.detach()[start : start + parameter.numel()].reshape(*parameter.shape))
        start += parameter.numel()


def install():
    install_module()
    functions = {
        "relu": activation("relu"), "sigmoid": activation("sigmoid"), "tanh": activation("tanh"), "softmax": softmax, "log_softmax": log_softmax,
        "leaky_relu": leaky_relu, "elu": elu, "silu": silu, "relu6": relu6, "hardtanh": hardtanh, "hardsigmoid": hardsigmoid, "hardswish": hardswish,
        "softplus": softplus, "dropout2d": dropout2d, "cross_entropy": cross_entropy, "nll_loss": nll_loss, "mse_loss": mse_loss, "l1_loss": l1_loss,
        "huber_loss": huber_loss, "smooth_l1_loss": smooth_l1_loss, "binary_cross_entropy": binary_cross_entropy, "one_hot": one_hot,
        "binary_cross_entropy_with_logits": binary_cross_entropy_with_logits, "normalize": normalize, "pad": pad,
    }
    for name, function in functions.items():
        function.__name__ = name
        setattr(F, name, function)

    classes = [
        Linear, Conv2d, Embedding, LayerNorm, BatchNorm1d, BatchNorm2d, AdaptiveAvgPool2d, Dropout, Dropout2d,
        Identity, ModuleDict, layer("ReLU", lambda input: input.relu(), inplace=False), layer("Sigmoid", lambda input: input.sigmoid()),
        layer("Tanh", lambda input: input.tanh()), layer("GELU", gelu, "approximate={approximate!r}", approximate="none"),
        layer("Softmax", softmax, "dim={dim}", dim=REQUIRED), layer("LogSoftmax", log_softmax, "dim={dim}", dim=REQUIRED),
        layer("Flatten", lambda input, start_dim, end_dim: input.flatten(start_dim, end_dim), "start_dim={start_dim}, end_dim={end_dim}", start_dim=1, end_dim=-1),
        layer("LeakyReLU", leaky_relu, "negative_slope={negative_slope}", negative_slope=0.01, inplace=False),
        layer("ELU", elu, "alpha={alpha}", alpha=1.0, inplace=False), layer("SiLU", silu, inplace=False), layer("ReLU6", lambda input: F.relu6(input), inplace=False),
        layer("Hardswish", hardswish, inplace=False), layer("Hardsigmoid", hardsigmoid, inplace=False),
        layer("Softplus", softplus, "beta={beta}, threshold={threshold}", beta=1.0, threshold=20.0),
        layer("Hardtanh", lambda input, **limits: F.hardtanh(input, **limits), "min_val={min_val}, max_val={max_val}", min_val=-1.0, max_val=1.0, inplace=False),
        loss("CrossEntropyLoss", cross_entropy, ("weight", "ignore_index", "label_smoothing"), init_cross_entropy),
        loss("NLLLoss", nll_loss, ("weight", "ignore_index"), init_nll), loss("MSELoss", mse_loss), loss("L1Loss", l1_loss),
        loss("BCELoss", binary_cross_entropy, ("weight",), init_bce),
        loss("BCEWithLogitsLoss", binary_cross_entropy_with_logits, ("weight", "pos_weight"), init_bce_logits),
        loss("SmoothL1Loss", smooth_l1_loss, ("beta",), init_smooth), loss("HuberLoss", huber_loss, ("delta",), init_huber),
    ]
    for kind in classes:
        kind.__module__ = "rustorch.nn"
        setattr(nn, kind.__name__, kind)
    submodule(
        "nn.utils", clip_grad_value_=clip_grad_value_,
        parameters_to_vector=parameters_to_vector, vector_to_parameters=vector_to_parameters,
    )
    init_names = """calculate_gain uniform_ normal_ constant_ zeros_ ones_ xavier_uniform_ xavier_normal_ kaiming_uniform_ kaiming_normal_
    trunc_normal_ eye_ dirac_"""
    submodule("nn.init", **{name: globals()["init_" + name] for name in init_names.split()})
    submodule("nn.parameter", Parameter=nn.Parameter)


# rustorch.nn.init


def fans(tensor):
    if tensor.ndim < 2:
        raise ValueError("Fan in and fan out can not be computed for tensor with fewer than 2 dimensions")
    area = math.prod(tensor.shape[2:])
    return tensor.shape[1] * area, tensor.shape[0] * area


def in_place(fill):
    @functools.wraps(fill)
    def run(tensor, *args, generator=None, **options):
        if args and isinstance(args[-1], rt.Generator):
            *args, generator = args
        with no_grad():
            drawn(generator, fill, tensor, *args, **options)
        return tensor

    return run


def init_calculate_gain(nonlinearity, param=None):
    if nonlinearity in ("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d", "sigmoid"):
        return 1
    if nonlinearity == "leaky_relu":
        return math.sqrt(2.0 / (1 + (0.01 if param is None else param) ** 2))
    gains = {"tanh": 5.0 / 3, "relu": math.sqrt(2.0), "selu": 3.0 / 4}
    if nonlinearity not in gains:
        raise ValueError(f"Unsupported nonlinearity {nonlinearity}")
    return gains[nonlinearity]


def kaiming_std(tensor, a, mode, nonlinearity):
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"Mode {mode} not supported, please use one of ['fan_in', 'fan_out']")
    return init_calculate_gain(nonlinearity, a) / math.sqrt(fans(tensor)[mode == "fan_out"])


init_uniform_ = in_place(lambda tensor, a=0.0, b=1.0: tensor.uniform_(a, b))
init_normal_ = in_place(lambda tensor, mean=0.0, std=1.0: tensor.normal_(mean, std))
init_constant_ = in_place(lambda tensor, val: tensor.fill_(val))
init_zeros_ = in_place(lambda tensor: tensor.fill_(0))
init_ones_ = in_place(lambda tensor: tensor.fill_(1))


@in_place
def init_xavier_uniform_(tensor, gain=1.0):
    bound = math.sqrt(3.0) * gain * math.sqrt(2.0 / sum(fans(tensor)))
    tensor.uniform_(-bound, bound)


@in_place
def init_xavier_normal_(tensor, gain=1.0):
    tensor.normal_(0.0, gain * math.sqrt(2.0 / sum(fans(tensor))))


@in_place
def init_kaiming_uniform_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu"):
    bound = math.sqrt(3.0) * kaiming_std(tensor, a, mode, nonlinearity)
    tensor.uniform_(-bound, bound)


@in_place
def init_kaiming_normal_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu"):
    tensor.normal_(0.0, kaiming_std(tensor, a, mode, nonlinearity))


@in_place
def init_trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, generator=None):
    """Normal numbers between `a` and `b`."""
    if mean < a - 2 * std or mean > b + 2 * std:
        text = "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. The distribution of values may be incorrect."
        warnings.warn(text, stacklevel=2)
    low, high = ((1 + math.erf((end - mean) / std / math.sqrt(2))) / 2 for end in (a, b))
    tensor.uniform_(2 * low - 1, 2 * high - 1, generator=generator)
    tensor.copy_((tensor.erfinv() * (std * math.sqrt(2)) + mean).clamp(a, b))


@in_place
def init_eye_(tensor):
    if tensor.ndim != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    tensor.copy_(rt.eye(*tensor.shape, dtype=tensor.dtype))


@in_place
def init_dirac_(tensor, groups=1):
    """Filters that pass the channels on."""
    if tensor.ndim not in (3, 4, 5) or tensor.shape[0] % groups:
        raise ValueError("Only tensors with 3, 4, or 5 dimensions are supported, and dim 0 must be divisible by groups")
    tensor.fill_(0)
    each = tensor.shape[0] // groups
    for group in range(groups):
        for channel in range(min(each, tensor.shape[1])):
            tensor[(group * each + channel, channel, *(size // 2 for size in tensor.shape[2:]))] = 1
