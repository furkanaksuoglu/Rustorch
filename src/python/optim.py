"""`rustorch.optim`: the optimizers and the schedules of the learning rate."""

import bisect
import copy
import functools
import itertools
import math
import types
import warnings
from collections import Counter, defaultdict

import rustorch._native as rt
from rustorch._layers import BatchNorm, Module, add_hook
from rustorch._tensors import Tensor, enable_grad, no_grad


# What the optimizers in Rust remember. Programs can add entries of their own.
NATIVE = ("step", "momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq")
# PyTorch's options for speed, which do not change the results.
SPEED = ("foreach", "capturable", "differentiable", "fused")


def plain(name, value):
    """An option as numbers. Programs can also give it as a tensor."""
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError(f"Tensor {name} must be 1-element")
        return value.item()
    return tuple(plain(name, part) for part in value) if isinstance(value, tuple) else value


# When the functions of the hooks run: around `step`, `state_dict` and `load_state_dict`.
HOOKS = ("before", "after", "save", "saved", "load", "loaded")


def with_step_hooks(step):
    """`step` between the functions that `register_step_pre_hook` and `register_step_post_hook` added."""

    @functools.wraps(step)
    def call(self, *args, **options):
        hooks = self.__dict__.get("hooks")
        # A step may call the one of its base class.
        if hooks is None or self.__dict__.get("stepping"):
            return step(self, *args, **options)
        self.stepping = True
        try:
            args = (self, *args)
            for hook in list(hooks["before"].values()):
                changed = hook(self, args, options)
                if changed is not None:
                    if not isinstance(changed, tuple) or len(changed) != 2:
                        raise RuntimeError(f"{hook} must return None or a tuple of (new_args, new_kwargs), but got {changed}.")
                    args, options = changed
            result = step(*args, **options)
            for hook in list(hooks["after"].values()):
                hook(self, args, options)
            return result
        finally:
            del self.stepping

    return call


def hook_adder(kind):
    def register(self, hook, prepend=False):
        if "hooks" not in self.__dict__:
            self.hooks = {name: {} for name in HOOKS}
        return add_hook(self.hooks[kind], hook, prepend)

    return register


class Optimizer:
    """Groups of parameters, each with its own options. The updates are computed in Rust."""

    native = None
    # Whether the tensors that it remembers have the shape of the parameter.
    same_shapes = True
    complex = True
    # Whether `update` can use sparse gradients.
    sparse = False

    register_step_pre_hook, register_step_post_hook = hook_adder("before"), hook_adder("after")
    register_state_dict_pre_hook, register_state_dict_post_hook = hook_adder("save"), hook_adder("saved")
    register_load_state_dict_pre_hook, register_load_state_dict_post_hook = hook_adder("load"), hook_adder("loaded")

    def __init_subclass__(cls, **options):
        super().__init_subclass__(**options)
        if "step" in cls.__dict__:
            cls.step = with_step_hooks(cls.step)

    def hooks_of(self, kind):
        return list(self.__dict__["hooks"][kind].values()) if "hooks" in self.__dict__ else []

    def __init__(self, params, defaults):
        if isinstance(params, Tensor):
            raise TypeError("params argument given to the optimizer should be an iterable of Tensors")
        self.defaults = dict(defaults)
        self.param_groups, self.natives, self.used = [], [], []
        self.shown = None if self.native else defaultdict(dict)
        groups = list(params)
        if not groups:
            raise ValueError("optimizer got an empty parameter list")
        for group in groups if isinstance(groups[0], dict) else [{"params": groups}]:
            self.add_param_group(group)

    def add_param_group(self, group):
        params = group["params"]
        params = [params] if isinstance(params, Tensor) else list(params)
        group = {**group, **{key: group.get(key, value) for key, value in self.defaults.items()}, "params": params}
        named = [isinstance(param, tuple) for param in params]
        if any(named):
            if not all(named):
                raise ValueError("all optimizer params should be with/without names. Some param names are missing")
            group.update(params=[param for _, param in params], param_names=[name for name, _ in params])
            params = group["params"]
        if not self.native:
            check_options(self.options(group))
        if self.param_groups and ("param_names" in group) != ("param_names" in self.param_groups[0]):
            raise ValueError("all optimizer param groups should be with/without names.")
        if len({id(param) for param in params}) < len(params):
            text = "optimizer contains a parameter group with duplicate parameters; in future, this will cause an error"
            warnings.warn(text, stacklevel=3)
        known = {id(param) for other in self.param_groups for param in other["params"]}
        if any(id(param) in known for param in params):
            raise ValueError("some parameters appear in more than one parameter group")
        if self.native:
            self.natives.append(self.build(group))
            self.used.append(self.options(group))
        self.param_groups.append(group)

    @property
    def state(self):
        """What the optimizer remembers about each parameter, such as its momentum. Changes count."""
        if self.shown is None:
            self.shown = defaultdict(dict)
            self.show_state()
        return self.shown

    @state.setter
    def state(self, value):
        self.shown = value

    def __getstate__(self):
        self.take_state()
        state = {key: value for key, value in self.__dict__.items() if key != "hooks"}
        return {**state, "natives": [native._state() for native in self.natives]}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.natives = [self.build(group) for group in self.param_groups] if self.native else []
        for native, saved in zip(self.natives, state["natives"]):
            native._set_state(saved)

    def show_state(self):
        for group, native in zip(self.param_groups, self.natives):
            for param, state in zip(group["params"], native._state()):
                if not state and param not in self.shown:
                    continue
                shown = self.shown[param]
                for key in set(NATIVE) & set(shown) - set(state):
                    del shown[key]
                for key, value in state.items():
                    old = shown.get(key)
                    # In place, because the program may keep these tensors.
                    if isinstance(old, Tensor) and old.shape == value.shape and old.dtype == value.dtype:
                        old.detach().copy_(value)
                    else:
                        shown[key] = value.clone()

    def take_state(self):
        """Passes on changes to `state`, if anybody has looked at it."""
        if self.native and self.shown is not None:
            for group, native in zip(self.param_groups, self.natives):
                native._set_state([self.native_part(self.shown.get(param, {})) for param in group["params"]])

    @staticmethod
    def native_part(state):
        return {key: state[key] for key in NATIVE if state.get(key) is not None}

    def options(self, group):
        # The optimizers in Rust only take numbers. Except for the learning rate, they check that themselves.
        return {key: group[key] if self.native and key != "lr" else plain(key, group[key]) for key in self.defaults if key not in SPEED}

    def build(self, group):
        return type(self).native(group["params"], **self.options(group))

    def refresh(self):
        """Passes on changes to the options in `param_groups`."""
        for index, (group, used) in enumerate(zip(self.param_groups, self.used)):
            options = self.options(group)
            if options != used:
                if {**options, "lr": 0} == {**used, "lr": 0}:
                    self.natives[index].lr = options["lr"]
                else:
                    state = self.natives[index]._state()
                    self.natives[index] = self.build(group)
                    self.natives[index]._set_state(state)
                self.used[index] = options

    @property
    def lr(self):
        return plain("lr", self.param_groups[0]["lr"])

    @lr.setter
    def lr(self, value):
        self.natives[0].lr = plain("lr", value)  # Checks the type.
        for group in self.param_groups:
            set_rate(group, value)

    @with_step_hooks
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with enable_grad():
                loss = closure()
        self.take_state()
        self.refresh()
        for native in self.natives:
            native.step()
        if self.native and self.shown is not None:
            self.show_state()
        if not self.native:
            with no_grad():
                for group in self.param_groups:
                    options = self.options(group)
                    for param in group["params"]:
                        if param.grad is None:
                            continue
                        if param.grad.layout != rt.strided and not self.sparse:
                            raise RuntimeError(f"{type(self).__name__} does not support sparse gradients")
                        if param.is_complex():
                            self.update_parts(param, self.state[param], options)
                        else:
                            self.update(param, param.grad, self.state[param], options)
        return loss

    def update_parts(self, param, state, group):
        """`update` for a complex parameter, whose real and imaginary parts are parameters of their own. The state stays complex."""
        if not self.complex:
            raise RuntimeError(f"{type(self).__name__} does not support complex parameters")
        parts = rt.view_as_real(param)
        for key, value in state.items():
            if isinstance(value, Tensor) and value.is_complex():
                state[key] = rt.view_as_real(value)
        self.update(parts, rt.view_as_real(param.grad), state, group)
        for key, value in state.items():
            if isinstance(value, Tensor) and value.shape == parts.shape:
                state[key] = rt.view_as_complex(value)

    def update(self, param, grad, state, group):
        raise NotImplementedError("a subclass of Optimizer needs its own step()")

    def zero_grad(self, set_to_none=True):
        for group in self.param_groups:
            for param in group["params"]:
                param.grad = None if set_to_none or param.grad is None else rt.zeros_like(param.grad)

    def state_dict(self):
        for hook in self.hooks_of("save"):
            hook(self)
        self.take_state()
        index = itertools.count()
        groups = [{key: value for key, value in group.items() if key != "params"} for group in self.param_groups]
        for saved, group in zip(groups, self.param_groups):
            saved["params"] = [next(index) for _ in group["params"]]
        params = [param for group in self.param_groups for param in group["params"]]
        states = [state for native in self.natives for state in native._state()] if self.native else [self.state.get(param) for param in params]
        if self.native and self.shown is not None:
            own = ({key: value for key, value in self.shown.get(param, {}).items() if key not in NATIVE} for param in params)
            states = [{**state, **more} for state, more in zip(states, own)]
        result = {"state": {index: state for index, state in enumerate(states) if state}, "param_groups": groups}
        for hook in self.hooks_of("saved"):
            changed = hook(self, result)
            result = result if changed is None else changed
        return result

    def load_state_dict(self, state_dict):
        for hook in self.hooks_of("load"):
            changed = hook(self, dict(state_dict))
            state_dict = state_dict if changed is None else changed
        self.take_state_dict(state_dict)
        for hook in self.hooks_of("loaded"):
            hook(self)

    def take_state_dict(self, state_dict):
        # A copy, because the learning rate can be a tensor that changes in place.
        groups = copy.deepcopy(state_dict["param_groups"])
        if len(groups) != len(self.param_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        if any(len(new["params"]) != len(old["params"]) for new, old in zip(groups, self.param_groups)):
            raise ValueError("loaded state dict contains a parameter group that doesn't match the size of optimizer's group")
        natives, merged, own = [], [], {}
        for new, old in zip(groups, self.param_groups):
            group = {**old, **new, "params": old["params"]}
            states = [state_dict["state"].get(index) or {} for index in new["params"]]
            for param, state in zip(old["params"], states):
                for key, value in state.items():
                    if self.same_shapes and isinstance(value, Tensor) and value.ndim and value.shape != param.shape:
                        raise ValueError(f"the loaded {key} has shape {value.shape}, but the parameter has {param.shape}")
            if self.native:
                native = self.build(group)
                native._set_state([self.native_part(state) for state in states])
                natives.append(native)
                own.update({param: {key: value for key, value in state.items() if key not in NATIVE} for param, state in zip(old["params"], states)})
            else:
                # Lists grow in `step`, so each optimizer needs its own.
                copies = [{key: list(value) if isinstance(value, list) else value for key, value in state.items()} for state in states]
                self.state.update(zip(old["params"], copies))
            merged.append(group)
        self.natives = natives
        for old, group in zip(self.param_groups, merged):
            old.update(group)
        self.used = [self.options(group) for group in self.param_groups] if self.native else []
        if self.native and (self.shown is not None or any(own.values())):
            self.shown = defaultdict(dict, {param: state for param, state in own.items() if state})
            self.show_state()

    def __repr__(self):
        lines = [f"{type(self).__name__} ("]
        for index, group in enumerate(self.param_groups):
            lines.append(f"Parameter Group {index}")
            lines += [f"    {key}: {group[key]}" for key in sorted(group) if key != "params"]
        return "\n".join(lines + [")"])


def check_options(group):
    """The errors of PyTorch for options that make no sense. Rust checks those of SGD and Adam."""
    names = {"lr": "learning rate", "eps": "epsilon value", "rho": "rho value", "lr_decay": "lr_decay value"}
    for key in ("lr", "eps", "weight_decay", "alpha", "rho", "momentum", "momentum_decay", "lr_decay", "initial_accumulator_value"):
        if key in group and not isinstance(group[key], tuple) and not (0.0 <= group[key] and (key != "rho" or group[key] <= 1.0)):
            raise ValueError(f"Invalid {names.get(key, key + ' value')}: {group[key]}")
    for index, beta in enumerate(group.get("betas", ())):
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"Invalid beta parameter at index {index}: {beta}")


def chosen(arguments):
    """The options among the arguments of a constructor."""
    if arguments.get("differentiable"):
        raise NotImplementedError("differentiable=True is not supported")
    if arguments.get("foreach") and arguments.get("fused"):
        raise RuntimeError("`fused` and `foreach` cannot be `True` together.")
    return {name: value for name, value in arguments.items() if name not in ("self", "params", "__class__")}


class SGD(Optimizer):
    def __init__(
        self, params, lr=1e-3, momentum=0, dampening=0, weight_decay=0, nesterov=False, *, maximize=False, foreach=None,
        differentiable=False, fused=None,
    ):
        super().__init__(params, chosen(locals()))


class Adam(Optimizer):
    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False, *, foreach=None, maximize=False,
        capturable=False, differentiable=False, fused=None, decoupled_weight_decay=False,
    ):
        if isinstance(lr, Tensor) and foreach and not capturable:
            raise ValueError("lr as a Tensor is not supported for capturable=False and foreach=True")
        super().__init__(params, chosen(locals()))

    def build(self, group):
        options = self.options(group)
        return (AdamW if options.pop("decoupled_weight_decay") else Adam).native(group["params"], **options)


class AdamW(Adam):
    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, amsgrad=False, *, maximize=False, foreach=None, capturable=False,
        differentiable=False, fused=None,
    ):
        super().__init__(**{**chosen(locals()), "params": params, "decoupled_weight_decay": True})

    def build(self, group):
        group["decoupled_weight_decay"] = True  # Also after loading the state of an `Adam`.
        return super().build(group)


def scalar(value):
    """For counters: the small float dtypes cannot count far enough."""
    return rt.tensor(value, dtype="float64" if rt.get_default_dtype() == "float64" else "float32")


def count(state, param, *names):
    """Starts the state of a parameter with zeros, and returns the number of this step."""
    if not state:
        state["step"] = scalar(0.0)
        state.update({name: rt.zeros_like(param) for name in names})
    state["step"] = state["step"] + 1
    return int(state["step"])


def decayed(param, grad, group):
    grad = -grad if group.get("maximize") else grad
    return grad + group["weight_decay"] * param if group["weight_decay"] else grad


def average(old, new, keep):
    old.mul_(keep).add_(new, alpha=1 - keep)
    return old


class RMSprop(Optimizer):
    def __init__(
        self, params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False, capturable=False, foreach=None,
        maximize=False, differentiable=False,
    ):
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        extra = ["momentum_buffer"] * (group["momentum"] > 0) + ["grad_avg"] * group["centered"]
        count(state, param, "square_avg", *extra)
        grad, keep = decayed(param, grad, group), group["alpha"]
        squares = average(state["square_avg"], grad * grad, keep)
        if group["centered"]:
            squares = squares - average(state["grad_avg"], grad, keep).square()
        change = grad / (squares.sqrt() + group["eps"])
        if group["momentum"] > 0:
            change = state["momentum_buffer"].mul_(group["momentum"]).add_(change)
        param.sub_(change, alpha=group["lr"])


class Adagrad(Optimizer):
    sparse = True

    def __init__(
        self, params, lr=1e-2, lr_decay=0, weight_decay=0, initial_accumulator_value=0, eps=1e-10, foreach=None, *, maximize=False,
        differentiable=False, fused=None,
    ):
        super().__init__(params, chosen(locals()))
        value = initial_accumulator_value
        for group in self.param_groups:
            for param in group["params"]:
                start = complex(value, value) if param.is_complex() else value
                self.state[param] = {"step": scalar(0.0), "sum": rt.full_like(param.detach(), start)}

    def update(self, param, grad, state, group):
        step = count(state, param, "sum")
        if grad.layout != rt.strided:
            return self.update_rows(param, grad, state, group, group["lr"] / (1 + (step - 1) * group["lr_decay"]))
        grad = decayed(param, grad, group)
        state["sum"].add_(grad * grad)
        param.sub_(grad / (state["sum"].sqrt() + group["eps"]), alpha=group["lr"] / (1 + (step - 1) * group["lr_decay"]))


    def update_rows(self, param, grad, state, group, rate):
        if group["weight_decay"]:
            raise RuntimeError("weight_decay option is not compatible with sparse gradients")
        grad = (-grad if group["maximize"] else grad).coalesce()
        state["sum"].add_(grad.pow(2))
        param.add_(with_values(grad, grad.values() / (values_at(state["sum"], grad).sqrt() + group["eps"])), alpha=-rate)


def with_values(grad, values):
    """The same positions as in the coalesced `grad` with other values."""
    return rt.sparse_coo_tensor(grad.indices(), values, grad.shape, is_coalesced=True)


def values_at(tensor, grad):
    return tensor.sparse_mask(grad)._values()


class SparseAdam(Optimizer):
    """Adam for sparse gradients. It only changes the averages and the parameters where a gradient has a value."""

    sparse = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, maximize=False):
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        for name, value in (("learning rate", lr), ("epsilon value", eps)):
            if not 0.0 < value:
                raise ValueError(f"Invalid {name}: {value}")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "maximize": maximize})
        for wrong, message in (
            (lambda param: param.layout != rt.strided, "Sparse params at indices {}: SparseAdam requires dense parameter tensors"),
            (Tensor.is_complex, "Complex params at indices {}: SparseAdam does not support complex parameters"),
        ):
            places = [[index, place] for index, group in enumerate(self.param_groups) for place, param in enumerate(group["params"]) if wrong(param)]
            if places:
                raise ValueError(message.format(places))

    def update(self, param, grad, state, group):
        if not grad.is_sparse:
            raise RuntimeError("SparseAdam does not support dense gradients, please consider Adam instead")
        if not state:
            state.update(step=0, exp_avg=rt.zeros_like(param), exp_avg_sq=rt.zeros_like(param))
        state["step"] += 1
        grad, (first, second) = (-grad if group["maximize"] else grad).coalesce(), group["betas"]
        values, averages = grad.values(), []
        for name, new, keep in (("exp_avg", values, first), ("exp_avg_sq", values * values, second)):
            old = values_at(state[name], grad)
            change = (new - old) * (1 - keep)
            state[name].add_(with_values(grad, change))
            averages.append(old + change)
        rate = group["lr"] * math.sqrt(1 - second ** state["step"]) / (1 - first ** state["step"])
        param.add_(with_values(grad, averages[0] / (averages[1].sqrt() + group["eps"])), alpha=-rate)


class Adadelta(Optimizer):
    def __init__(self, params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0, foreach=None, *, capturable=False, maximize=False, differentiable=False):
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        count(state, param, "square_avg", "acc_delta")
        grad, eps = decayed(param, grad, group), group["eps"]
        squares = average(state["square_avg"], grad * grad, group["rho"])
        change = (state["acc_delta"] + eps).sqrt() / (squares + eps).sqrt() * grad
        average(state["acc_delta"], change * change, group["rho"])
        param.sub_(change, alpha=group["lr"])


class Adamax(Optimizer):
    def __init__(
        self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, foreach=None, *, maximize=False, differentiable=False, capturable=False,
    ):
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        step, (first, second) = count(state, param, "exp_avg", "exp_inf"), group["betas"]
        grad = decayed(param, grad, group)
        mean = average(state["exp_avg"], grad, first)
        state["exp_inf"].copy_((state["exp_inf"] * second).maximum(grad.abs() + group["eps"]))
        param.sub_(mean / state["exp_inf"], alpha=group["lr"] / (1 - first**step))


def shrink(param, grad, group):
    """The weight decay of NAdam and RAdam, which can be separate from the gradient."""
    if group["decoupled_weight_decay"]:
        param.mul_(1 - group["lr"] * group["weight_decay"])
        return -grad if group["maximize"] else grad
    return decayed(param, grad, group)


class NAdam(Optimizer):
    def __init__(
        self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, momentum_decay=4e-3, decoupled_weight_decay=False, *,
        foreach=None, maximize=False, capturable=False, differentiable=False,
    ):
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        if not state:
            state.update({"mu_product": scalar(1.0), "step": scalar(0.0), "exp_avg": rt.zeros_like(param), "exp_avg_sq": rt.zeros_like(param)})
        step, (first, second) = count(state, param), group["betas"]
        grad = shrink(param, grad, group)
        now, after = (first * (1 - 0.5 * 0.96 ** (place * group["momentum_decay"])) for place in (step, step + 1))
        state["mu_product"] = state["mu_product"] * now
        product = float(state["mu_product"])
        mean, squares = average(state["exp_avg"], grad, first), average(state["exp_avg_sq"], grad * grad, second)
        scale = (squares / (1 - second**step)).sqrt() + group["eps"]
        param.sub_(grad / scale, alpha=group["lr"] * (1 - now) / (1 - product))
        param.sub_(mean / scale, alpha=group["lr"] * after / (1 - product * after))


class RAdam(Optimizer):
    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, decoupled_weight_decay=False, *, foreach=None, maximize=False,
        capturable=False, differentiable=False,
    ):
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        step, (first, second) = count(state, param, "exp_avg", "exp_avg_sq"), group["betas"]
        grad = shrink(param, grad, group)
        mean = average(state["exp_avg"], grad, first) / (1 - first**step)
        squares, rest = average(state["exp_avg_sq"], grad * grad, second), 1 - second**step
        longest = 2 / (1 - second) - 1
        length = longest - 2 * step * second**step / rest
        if length > 5:
            share = math.sqrt((length - 4) * (length - 2) * longest / ((longest - 4) * (longest - 2) * length))
            mean = mean * share * math.sqrt(rest) / (squares.sqrt() + group["eps"])
        param.sub_(mean, alpha=group["lr"])


class ASGD(Optimizer):
    """Also keeps the average of the parameters, as `ax` in its state."""

    def __init__(
        self, params, lr=1e-2, lambd=1e-4, alpha=0.75, t0=1e6, weight_decay=0, foreach=None, maximize=False, differentiable=False, capturable=False,
    ):
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        if not state:
            state.update(step=scalar(0.0), eta=scalar(float(group["lr"])), mu=scalar(1.0), ax=rt.zeros_like(param))
        step, grad, rate = count(state, param), decayed(param, grad, group), float(state["eta"])
        param.mul_(1 - group["lambd"] * rate)
        param.sub_(grad, alpha=rate)
        state["ax"].add_((param - state["ax"]) * float(state["mu"]))
        state["eta"] = rt.tensor(group["lr"] / (1 + group["lambd"] * group["lr"] * step) ** group["alpha"])
        state["mu"] = rt.tensor(1 / max(1, step - group["t0"]))


class Rprop(Optimizer):
    """Only looks at the signs of the gradients. Each number has its own step, which grows while the sign stays."""

    def __init__(
        self, params, lr=1e-2, etas=(0.5, 1.2), step_sizes=(1e-6, 50), *, capturable=False, foreach=None, maximize=False, differentiable=False,
    ):
        if not 0.0 < etas[0] < 1.0 < etas[1]:
            raise ValueError(f"Invalid eta values: {etas[0]}, {etas[1]}")
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        if not state:
            state.update(step=scalar(0.0), prev=rt.zeros_like(param), step_size=rt.full_like(param.detach(), float(group["lr"])))
        count(state, param)
        grad = -grad if group["maximize"] else grad
        same = grad * state["prev"]
        smaller, larger = group["etas"]
        factor = rt.ones_like(same).masked_fill(same > 0, larger).masked_fill(same < 0, smaller)
        state["step_size"].copy_((state["step_size"] * factor).clamp(*group["step_sizes"]))
        grad = grad.masked_fill(same < 0, 0)
        param.sub_(grad.sign() * state["step_size"])
        state["prev"].copy_(grad)


def check_at_least(limits):
    """The errors of PyTorch for `(text, value, limit)`."""
    for text, value, limit in limits:
        if not value >= limit:
            raise ValueError(f"{text} should be >= {limit} but is: {value}")


class Adafactor(Optimizer):
    """For a matrix, it only remembers one number for each row and each column."""

    same_shapes = False
    complex = False

    def __init__(self, params, lr=1e-2, beta2_decay=-0.8, eps=(None, 1e-3), d=1.0, weight_decay=0.0, *, foreach=None, maximize=False):
        check_at_least((("Learning rate", lr, 0), ("epsilon1", eps[0] or 0, 0), ("epsilon2", eps[1], 0), ("Clipping threshold d", d, 1), ("weight_decay", weight_decay, 0)))
        if beta2_decay > 0:
            raise ValueError(f"beta2_decay should be <= 0 but is: {beta2_decay}")
        super().__init__(params, chosen(locals()))

    def update(self, param, grad, state, group):
        if not state:
            state["step"] = scalar(0.0)
            if grad.ndim > 1:
                state["row_var"], state["col_var"] = grad.new_zeros(*grad.shape[:-1], 1), grad.new_zeros(*grad.shape[:-2], 1, grad.shape[-1])
            else:
                state["variance"] = rt.zeros_like(grad)
        step, grad, rate = count(state, param), -grad if group["maximize"] else grad, float(group["lr"])
        first, second = group["eps"]
        first, new = rt.finfo(param.dtype).eps if first is None else first, step ** group["beta2_decay"]
        size = math.sqrt(param.numel())
        alpha = max(second, param.norm(2).item() / size) * min(rate, 1 / math.sqrt(step))
        if group["weight_decay"]:
            param.mul_(1 - rate * group["weight_decay"])
        if grad.ndim > 1:
            rows, columns = (state[name].lerp_(grad.square().mean(dim, True), new) for name, dim in (("row_var", -1), ("col_var", -2)))
            variance = rows @ columns / rows.mean(-2, True).clamp(min=first)
        else:
            variance = state["variance"].lerp_(grad * grad, new)
        change = variance.clamp(min=first * first).rsqrt() * grad
        param.sub_(change, alpha=alpha / max(1.0, change.norm(2).item() / (size * group["d"])))


class Muon(Optimizer):
    """Moves a matrix in nearly orthogonal directions. PyTorch computes them with 16 bits, here they are more exact."""

    complex = False

    def __init__(
        self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7, ns_steps=5,
        adjust_lr_fn=None,
    ):
        check_at_least((("Learning rate", lr, 0), ("momentum", momentum, 0), ("weight decay", weight_decay, 0)))
        if adjust_lr_fn not in (None, "original", "match_rms_adamw"):
            raise ValueError(f"Adjust learning rate function {adjust_lr_fn} is not supported")
        if ns_steps >= 100:
            raise ValueError("Number of steps must be less than 100 for computational efficiency")
        if len(ns_coefficients) != 3:
            raise ValueError("Coefficients must be a tuple of exactly 3 values")
        super().__init__(params, chosen(locals()))
        for param in (param for group in self.param_groups for param in group["params"]):
            if param.ndim != 2:
                raise ValueError(f"Muon only supports 2D parameters whereas we found a parameter with size: {param.shape}")

    def update(self, param, grad, state, group):
        buffer = state.setdefault("momentum_buffer", rt.zeros_like(grad))
        buffer.lerp_(grad, 1 - group["momentum"])
        change = grad.lerp(buffer, group["momentum"]) if group["nesterov"] else buffer
        rows, columns = param.shape
        change = change.t() if rows > columns else change
        change = change / change.norm().clamp(min=group["eps"])
        first, second, third = group["ns_coefficients"]
        for _ in range(group["ns_steps"]):
            products = change @ change.t()
            change = first * change + (second * products + third * (products @ products)) @ change
        scale = 0.2 * math.sqrt(max(rows, columns)) if group["adjust_lr_fn"] == "match_rms_adamw" else math.sqrt(max(1, rows / columns))
        param.mul_(1 - group["lr"] * group["weight_decay"])
        param.sub_(change.t() if rows > columns else change, alpha=group["lr"] * scale)


def set_rate(group, rate):
    if isinstance(group["lr"], Tensor):
        group["lr"].fill_(rate)
    else:
        group["lr"] = rate


def rates_of(optimizer):
    return [plain("lr", group["lr"]) for group in optimizer.param_groups]


def lowest_between(x1, f1, g1, x2, f2, g2, bounds=None):
    """The minimum of the cubic function with these values and slopes at two places."""
    low, high = bounds or (min(x1, x2), max(x1, x2))
    first = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    square = first * first - g1 * g2
    if square < 0:
        return (low + high) / 2
    if x1 > x2:
        x1, g1, x2, g2 = x2, g2, x1, g1
    second = math.sqrt(square)
    bottom = g2 - g1 + 2 * second
    return min(max(x2 - (x2 - x1) * ((g2 + second - first) / bottom), low), high) if bottom else high


def strong_wolfe(evaluate, step, longest, loss, grad, slope, c1=1e-4, c2=0.9, tolerance=1e-9, most=25):
    """Looks for a step after which the loss is clearly lower and its slope much flatter. `evaluate` returns the loss, the
    gradient and the slope after a step."""
    start = now = (0.0, loss, grad, slope)
    evaluations = turns = 0
    done, bracket = False, None

    def tried(size):
        nonlocal evaluations
        evaluations += 1
        return (size, *evaluate(size))

    before, now = now, tried(step)
    while turns < most:
        size, new, _, new_slope = now
        if new > loss + c1 * size * slope or turns > 1 and new >= before[1]:
            bracket = [before, now]
        elif abs(new_slope) <= -c2 * slope:
            bracket, done = [now], True
        elif new_slope >= 0:
            bracket = [before, now]
        if bracket:
            break
        limits = size + 0.01 * (size - before[0]), size * 10
        before, now = now, tried(lowest_between(before[0], before[1], before[3], size, new, new_slope, limits))
        turns += 1
    bracket = bracket or [start, now]
    stuck = False
    low = 0 if bracket[0][1] <= bracket[-1][1] else 1
    while not done and turns < most:
        (x1, f1, _, g1), (x2, f2, _, g2) = bracket
        if abs(x2 - x1) * longest < tolerance:
            break
        size = lowest_between(x1, f1, g1, x2, f2, g2)
        left, right = min(x1, x2), max(x1, x2)
        margin = 0.1 * (right - left)
        if min(right - size, size - left) < margin:
            # Too close to a border, for the second time.
            if stuck or size >= right or size <= left:
                size = right - margin if abs(size - right) < abs(size - left) else left + margin
                stuck = False
            else:
                stuck = True
        else:
            stuck = False
        now = tried(size)
        turns += 1
        if now[1] > loss + c1 * size * slope or now[1] >= bracket[low][1]:
            bracket[1 - low] = now
            low = 0 if bracket[0][1] <= bracket[1][1] else 1
        else:
            if abs(now[3]) <= -c2 * slope:
                done = True
            elif now[3] * (bracket[1 - low][0] - bracket[low][0]) >= 0:
                bracket[1 - low] = bracket[low]
            bracket[low] = now
    size, loss, grad, _ = bracket[low if len(bracket) > 1 else 0]
    return loss, grad, size, evaluations


class LBFGS(Optimizer):
    """Estimates the curvature from the last changes. `step` needs a function that computes the loss and its gradients again."""

    same_shapes = False

    def __init__(
        self, params, lr=1, max_iter=20, max_eval=None, tolerance_grad=1e-7, tolerance_change=1e-9, history_size=100, line_search_fn=None,
    ):
        max_eval = max_iter * 5 // 4 if max_eval is None else max_eval
        super().__init__(params, chosen(locals()))
        if len(self.param_groups) != 1:
            raise ValueError("LBFGS doesn't support per-parameter options (parameter groups)")

    @property
    def _params(self):
        return self.param_groups[0]["params"]

    def all_gradients(self):
        grads = (rt.zeros_like(param) if param.grad is None else param.grad.detach() for param in self._params)
        return rt.cat([(rt.view_as_real(grad) if grad.is_complex() else grad).reshape(-1) for grad in grads])

    def move(self, size, direction):
        params = [rt.view_as_real(param) if param.is_complex() else param for param in self._params]
        for param, part in zip(params, direction.split([param.numel() for param in params])):
            param.add_(part.reshape(tuple(param.shape)), alpha=size)

    @no_grad()
    def step(self, closure):
        closure, group, state = enable_grad()(closure), self.param_groups[0], self.state[self._params[0]]
        state.setdefault("func_evals", 0)
        state.setdefault("n_iter", 0)
        first_loss = closure()
        loss, evaluations, grad = float(first_loss), 1, self.all_gradients()
        state["func_evals"] += 1
        if not grad.numel() or grad.abs().max().item() <= group["tolerance_grad"]:
            return first_loss
        rate, search = plain("lr", group["lr"]), group["line_search_fn"]
        if search not in (None, "strong_wolfe"):
            raise RuntimeError("only 'strong_wolfe' is supported")
        direction, size = state.get("d"), state.get("t")
        changes, moves, inverses = (state.get(name) for name in ("old_dirs", "old_stps", "ro"))
        scale, last_grad, last_loss = state.get("H_diag"), state.get("prev_flat_grad"), state.get("prev_loss")
        for turn in range(1, group["max_iter"] + 1):
            state["n_iter"] += 1
            if state["n_iter"] == 1:
                direction, changes, moves, inverses, scale = -grad, [], [], [], 1
            else:
                change, move = grad - last_grad, direction * size
                product = change.dot(move).item()
                if product > 1e-10:
                    if len(changes) == group["history_size"]:
                        for old in (changes, moves, inverses):
                            old.pop(0)
                    changes.append(change)
                    moves.append(move)
                    inverses.append(1 / product)
                    scale = product / change.dot(change).item()
                direction, shares = -grad, []
                for change, move, inverse in zip(reversed(changes), reversed(moves), reversed(inverses)):
                    shares.append(move.dot(direction).item() * inverse)
                    direction.sub_(change, alpha=shares[-1])
                direction = direction * scale
                for change, move, inverse in zip(changes, moves, inverses):
                    direction.add_(move, alpha=shares.pop() - change.dot(direction).item() * inverse)
            last_grad, last_loss = grad.clone(), loss
            size = min(1.0, 1 / grad.abs().sum().item()) * rate if state["n_iter"] == 1 else rate
            slope = grad.dot(direction).item()
            if slope > -group["tolerance_change"]:
                break
            used = 0
            if search:
                start = [param.detach().clone() for param in self._params]

                def evaluate(size, direction=direction, start=start):
                    self.move(size, direction)
                    loss, grad = float(closure()), self.all_gradients()
                    for param, old in zip(self._params, start):
                        param.copy_(old)
                    return loss, grad, grad.dot(direction).item()

                loss, grad, size, used = strong_wolfe(evaluate, size, direction.abs().max().item(), loss, grad, slope)
                self.move(size, direction)
            else:
                self.move(size, direction)
                if turn != group["max_iter"]:
                    loss, grad, used = float(closure()), self.all_gradients(), 1
            evaluations += used
            state["func_evals"] += used
            if (
                evaluations >= group["max_eval"] or grad.abs().max().item() <= group["tolerance_grad"]
                or direction.abs().max().item() * abs(size) <= group["tolerance_change"] or abs(loss - last_loss) < group["tolerance_change"]
            ):
                break
        state.update(d=direction, t=size, old_dirs=changes, old_stps=moves, ro=inverses, H_diag=scale, prev_flat_grad=last_grad, prev_loss=last_loss)
        return first_loss


# rustorch.optim.lr_scheduler


class LRScheduler:
    """Changes the learning rates in each step. As in PyTorch, `get_lr` starts from the rates that the
    groups have now, so that schedules can be combined and rates can be changed by hand."""

    def __init__(self, optimizer, last_epoch=-1):
        if not isinstance(optimizer, Optimizer):
            raise TypeError(f"{type(optimizer).__name__} is not an Optimizer")
        self.optimizer = optimizer
        for group in optimizer.param_groups:
            if last_epoch == -1:
                group.setdefault("initial_lr", plain("lr", group["lr"]))
            elif "initial_lr" not in group:
                raise KeyError("param 'initial_lr' is not specified in param_groups when resuming an optimizer")
        self.base_lrs = [group["initial_lr"] for group in optimizer.param_groups]
        self.last_epoch = last_epoch
        self._initial_step()

    def _initial_step(self):
        self._step_count, self._is_initial = 0, True
        self.step()
        self._is_initial = False

    def step(self, epoch=None):
        self._step_count += 1
        self.set_rates(epoch)

    def set_rates(self, epoch):
        self.last_epoch = self.last_epoch + 1 if epoch is None else epoch
        direct = epoch is not None and hasattr(self, "_get_closed_form_lr")
        for group, rate in zip(self.optimizer.param_groups, self._get_closed_form_lr() if direct else self.get_lr()):
            set_rate(group, rate)
        self._last_lr = rates_of(self.optimizer)

    def get_lr(self):
        raise NotImplementedError("a subclass of LRScheduler needs its own get_lr()")

    def scaled(self, factor):
        return [rate * factor for rate in rates_of(self.optimizer)]

    def get_last_lr(self):
        return self._last_lr

    def state_dict(self):
        state = {key: value for key, value in self.__dict__.items() if key not in ("optimizer", "lr_lambdas")}
        if hasattr(self, "lr_lambdas"):  # Functions cannot be saved, the attributes of other objects can.
            state["lr_lambdas"] = [None if isinstance(item, types.FunctionType) else dict(vars(item)) for item in self.lr_lambdas]
        return state

    def load_state_dict(self, state_dict):
        self.__dict__.update({key: value for key, value in state_dict.items() if key != "lr_lambdas"})
        for item, state in zip(getattr(self, "lr_lambdas", ()), state_dict.get("lr_lambdas") or ()):
            if state is not None:
                vars(item).update(state)


class LambdaLR(LRScheduler):
    def __init__(self, optimizer, lr_lambda, last_epoch=-1):
        many = isinstance(lr_lambda, (list, tuple))
        self.lr_lambdas = list(lr_lambda) if many else [lr_lambda] * len(optimizer.param_groups)
        if len(self.lr_lambdas) != len(optimizer.param_groups):
            raise ValueError(f"Expected {len(optimizer.param_groups)} lr_lambdas, but got {len(self.lr_lambdas)}")
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [base * factor(self.last_epoch) for base, factor in zip(self.base_lrs, self.lr_lambdas)]


class StepLR(LRScheduler):
    def __init__(self, optimizer, step_size, gamma=0.1, last_epoch=-1):
        self.step_size, self.gamma = step_size, gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return self.scaled(self.gamma if self.last_epoch and self.last_epoch % self.step_size == 0 else 1)

    def _get_closed_form_lr(self):
        return [base * self.gamma ** (self.last_epoch // self.step_size) for base in self.base_lrs]


class MultiStepLR(LRScheduler):
    def __init__(self, optimizer, milestones, gamma=0.1, last_epoch=-1):
        self.milestones, self.gamma = Counter(milestones), gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return self.scaled(self.gamma ** self.milestones[self.last_epoch])

    def _get_closed_form_lr(self):
        passed = bisect.bisect_right(sorted(self.milestones.elements()), self.last_epoch)
        return [base * self.gamma**passed for base in self.base_lrs]


class ExponentialLR(LRScheduler):
    def __init__(self, optimizer, gamma, last_epoch=-1):
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return self.scaled(1 if self._is_initial else self.gamma)

    def _get_closed_form_lr(self):
        return [base * self.gamma**self.last_epoch for base in self.base_lrs]


class LinearLR(LRScheduler):
    def __init__(self, optimizer, start_factor=1.0 / 3, end_factor=1.0, total_iters=5, last_epoch=-1):
        if not 0 < start_factor <= 1:
            raise ValueError("Starting multiplicative factor expected to be greater than 0 and less or equal to 1.")
        if not 0 <= end_factor <= 1:
            raise ValueError("Ending multiplicative factor expected to be between 0 and 1.")
        self.start_factor, self.end_factor, self.total_iters = start_factor, end_factor, total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch == 0:
            return self.scaled(self.start_factor)
        if self._is_initial or self.last_epoch > self.total_iters:
            return self.scaled(1)
        rise = self.end_factor - self.start_factor
        return self.scaled(1.0 + rise / (self.total_iters * self.start_factor + (self.last_epoch - 1) * rise))

    def _get_closed_form_lr(self):
        share = min(self.total_iters, self.last_epoch) / self.total_iters
        return [base * (self.start_factor + (self.end_factor - self.start_factor) * share) for base in self.base_lrs]


class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer, T_max, eta_min=0.0, last_epoch=-1):
        self.T_max, self.eta_min = T_max, eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self._is_initial:
            return self.scaled(1)
        rates = self.scaled(1)
        if (self.last_epoch - 1 - self.T_max) % (2 * self.T_max) == 0:
            rise = (1 - math.cos(math.pi / self.T_max)) / 2
            return [rate + (base - self.eta_min) * rise for base, rate in zip(self.base_lrs, rates)]
        now, before = (1 + math.cos(math.pi * epoch / self.T_max) for epoch in (self.last_epoch, self.last_epoch - 1))
        return [now / before * (rate - self.eta_min) + self.eta_min for rate in rates]

    def _get_closed_form_lr(self):
        share = (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2
        return [self.eta_min + (base - self.eta_min) * share for base in self.base_lrs]


class OneCycleLR(LRScheduler):
    def __init__(
        self, optimizer, max_lr, total_steps=None, epochs=None, steps_per_epoch=None, pct_start=0.3, anneal_strategy="cos",
        cycle_momentum=True, base_momentum=0.85, max_momentum=0.95, div_factor=25.0, final_div_factor=1e4, three_phase=False, last_epoch=-1,
    ):
        if total_steps is None:
            if epochs is None or steps_per_epoch is None:
                raise ValueError("You must define either total_steps OR (epochs AND steps_per_epoch)")
            total_steps = epochs * steps_per_epoch
        if three_phase:
            raise NotImplementedError("three_phase=True is not supported")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError(f"anneal_strategy must be one of 'cos' or 'linear', instead got {anneal_strategy}")
        self.total_steps, self.pct_start, self.anneal_strategy = total_steps, pct_start, anneal_strategy
        self.cycle_momentum = cycle_momentum
        if cycle_momentum and not {"momentum", "betas"} & set(optimizer.defaults):
            raise ValueError("optimizer must support momentum or beta1 with `cycle_momentum` option enabled")
        if last_epoch == -1:
            many = [value if isinstance(value, (list, tuple)) else [value] * len(optimizer.param_groups) for value in (max_lr, max_momentum, base_momentum)]
            if any(len(values) != len(optimizer.param_groups) for values in many):
                raise ValueError(f"expected {len(optimizer.param_groups)} values for max_lr, max_momentum and base_momentum")
            for group, peak, high, low in zip(optimizer.param_groups, *many):
                first = peak / div_factor
                group.update(initial_lr=first, max_lr=peak, min_lr=first / final_div_factor)
                if cycle_momentum:
                    group.update(max_momentum=high, base_momentum=low)
        super().__init__(optimizer, last_epoch)

    def between(self, start, end):
        """The value for this step on the way from `start` to `end` of a phase."""
        if self.last_epoch >= self.total_steps:
            raise ValueError(f"Tried to step {self.last_epoch} times. The specified number of total steps is {self.total_steps}")
        peak = float(self.pct_start * self.total_steps) - 1
        rising = self.last_epoch <= peak
        (first, last), share = (start, self.last_epoch / peak) if rising else (end, (self.last_epoch - peak) / (self.total_steps - 1 - peak))
        if self.anneal_strategy == "cos":
            return last + (first - last) / 2.0 * (1 + math.cos(math.pi * share))
        return first + (last - first) * share

    def get_lr(self):
        if self.cycle_momentum:
            for group in self.optimizer.param_groups:
                low, high = group["base_momentum"], group["max_momentum"]
                momentum = self.between((high, low), (low, high))
                if "betas" in group:
                    group["betas"] = (momentum, *group["betas"][1:])
                else:
                    group["momentum"] = momentum
        return [
            self.between((group["initial_lr"], group["max_lr"]), (group["max_lr"], group["min_lr"])) for group in self.optimizer.param_groups
        ]


class ReduceLROnPlateau(LRScheduler):
    def __init__(self, optimizer, mode="min", factor=0.1, patience=10, threshold=1e-4, threshold_mode="rel", cooldown=0, min_lr=0, eps=1e-8):
        if factor >= 1.0:
            raise ValueError("Factor should be < 1.0.")
        if mode not in ("min", "max") or threshold_mode not in ("rel", "abs"):
            raise ValueError("mode must be 'min' or 'max', and threshold_mode 'rel' or 'abs'")
        self.optimizer, self.mode, self.factor, self.patience, self.threshold = optimizer, mode, factor, patience, threshold
        self.threshold_mode, self.cooldown, self.eps = threshold_mode, cooldown, eps
        self.min_lrs = list(min_lr) if isinstance(min_lr, (list, tuple)) else [min_lr] * len(optimizer.param_groups)
        if len(self.min_lrs) != len(optimizer.param_groups):
            raise ValueError(f"expected {len(optimizer.param_groups)} min_lrs, got {len(self.min_lrs)}")
        self.best, self.num_bad_epochs, self.cooldown_counter, self.last_epoch = math.inf if mode == "min" else -math.inf, 0, 0, 0
        self._last_lr = rates_of(optimizer)

    def is_better(self, value):
        sign = -1 if self.mode == "min" else 1
        limit = self.best * (1 + sign * self.threshold) if self.threshold_mode == "rel" else self.best + sign * self.threshold
        return value < limit if self.mode == "min" else value > limit

    def step(self, metrics, epoch=None):
        value = float(metrics)
        self.last_epoch += 1
        if self.is_better(value):
            self.best, self.num_bad_epochs = value, 0
        else:
            self.num_bad_epochs += 1
        if self.cooldown_counter > 0:
            self.cooldown_counter, self.num_bad_epochs = self.cooldown_counter - 1, 0
        if self.num_bad_epochs > self.patience:
            for group, least in zip(self.optimizer.param_groups, self.min_lrs):
                rate = max(plain("lr", group["lr"]) * self.factor, least)
                if group["lr"] - rate > self.eps:
                    set_rate(group, rate)
            self.cooldown_counter, self.num_bad_epochs = self.cooldown, 0
        self._last_lr = rates_of(self.optimizer)


class ConstantLR(LRScheduler):
    def __init__(self, optimizer, factor=1.0 / 3, total_iters=5, last_epoch=-1):
        if not 0 <= factor <= 1:
            raise ValueError("Constant multiplicative factor expected to be between 0 and 1.")
        self.factor, self.total_iters = factor, total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch == 0:
            return self.scaled(self.factor)
        return self.scaled(1.0 / self.factor if self.last_epoch == self.total_iters else 1)

    def _get_closed_form_lr(self):
        return [base * (self.factor if self.last_epoch < self.total_iters else 1) for base in self.base_lrs]


class PolynomialLR(LRScheduler):
    def __init__(self, optimizer, total_iters=5, power=1.0, last_epoch=-1):
        self.total_iters, self.power = total_iters, power
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self._is_initial or self.last_epoch > self.total_iters:
            return self.scaled(1)
        now, before = (1.0 - epoch / self.total_iters for epoch in (self.last_epoch, self.last_epoch - 1))
        return self.scaled((now / before) ** self.power)

    def _get_closed_form_lr(self):
        share = 1.0 - min(self.total_iters, self.last_epoch) / self.total_iters
        return [base * share**self.power for base in self.base_lrs]


class MultiplicativeLR(LambdaLR):
    """Multiplies the rate by another factor in each step."""

    def get_lr(self):
        if self._is_initial:
            return self.scaled(1)
        return [rate * factor(self.last_epoch) for rate, factor in zip(rates_of(self.optimizer), self.lr_lambdas)]


class CosineAnnealingWarmRestarts(LRScheduler):
    def __init__(self, optimizer, T_0, T_mult=1, eta_min=0.0, last_epoch=-1):
        if T_0 <= 0 or not isinstance(T_0, int) or T_mult < 1 or not isinstance(T_mult, int):
            raise ValueError(f"Expected positive integer T_0 and integer T_mult >= 1, but got {T_0} and {T_mult}")
        self.T_0, self.T_i, self.T_mult, self.eta_min, self.T_cur = T_0, T_0, T_mult, eta_min, last_epoch
        super().__init__(optimizer, last_epoch)

    def step(self, epoch=None):
        epoch = self.last_epoch + 1 if epoch is None else epoch
        if epoch < 0:
            raise ValueError(f"Expected non-negative epoch, but got {epoch}")
        self.T_cur, self.T_i = epoch, self.T_0
        while self.T_cur >= self.T_i:
            self.T_cur, self.T_i = self.T_cur - self.T_i, self.T_i * self.T_mult
            if self.T_mult == 1:
                self.T_cur %= self.T_i
        super().step(epoch)
        self.last_epoch = math.floor(epoch)

    def get_lr(self):
        share = (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
        return [self.eta_min + (base - self.eta_min) * share for base in self.base_lrs]


class SequentialLR(LRScheduler):
    """One schedule after another, from the steps in `milestones` on."""

    def __init__(self, optimizer, schedulers, milestones, last_epoch=-1):
        if len(milestones) != len(schedulers) - 1:
            raise ValueError("Sequential Schedulers expects number of schedulers provided to be one more than the number of milestone points")
        if any(isinstance(scheduler, ReduceLROnPlateau) for scheduler in schedulers):
            raise ValueError("SequentialLR does not support `ReduceLROnPlateau`")
        if any(scheduler.optimizer is not optimizer for scheduler in schedulers):
            raise ValueError("SequentialLR expects all schedulers to belong to the same optimizer")
        self.optimizer, self._schedulers, self._milestones, self.last_epoch = optimizer, list(schedulers), list(milestones), last_epoch + 1
        for group in optimizer.param_groups:
            set_rate(group, group["initial_lr"])
        self.undo()
        self._schedulers[0]._initial_step()
        self._last_lr = self._schedulers[0].get_last_lr()

    def undo(self):
        """Takes back the first step that each schedule did when it was made."""
        for scheduler in self._schedulers:
            if isinstance(scheduler, SequentialLR):
                scheduler.undo()
            else:
                scheduler.last_epoch -= 1

    def step(self):
        self.last_epoch += 1
        index = bisect.bisect_right(self._milestones, self.last_epoch)
        if index and self._milestones[index - 1] == self.last_epoch:
            self._schedulers[index].set_rates(0)
        else:
            self._schedulers[index].step()
        self._last_lr = self._schedulers[index].get_last_lr()

    def state_dict(self):
        state = {key: value for key, value in self.__dict__.items() if key not in ("optimizer", "_schedulers")}
        return {**state, "_schedulers": [scheduler.state_dict() for scheduler in self._schedulers]}

    def load_state_dict(self, state_dict):
        self.__dict__.update({key: value for key, value in state_dict.items() if key != "_schedulers"})
        for scheduler, state in zip(self._schedulers, state_dict["_schedulers"]):
            scheduler.load_state_dict(state)


class ChainedScheduler(LRScheduler):
    """Several schedules at the same time."""

    def __init__(self, schedulers, optimizer=None):
        if not schedulers:
            raise ValueError("ChainedScheduler expects at least one scheduler to be chained, but got no scheduler.")
        optimizer = optimizer or schedulers[0].optimizer
        for index, scheduler in enumerate(schedulers):
            if isinstance(scheduler, ReduceLROnPlateau):
                raise ValueError(f"ChainedScheduler does not support `ReduceLROnPlateau` scheduler, but got one at index {index} in the given schedulers sequence.")
            if scheduler.optimizer is not optimizer:
                raise ValueError(f"ChainedScheduler expects all schedulers to belong to the same optimizer, but got scheduler {type(scheduler).__name__} at index {index} with another one")
        self._schedulers, self.optimizer = list(schedulers), optimizer
        self._last_lr = rates_of(optimizer)

    def step(self):
        for scheduler in self._schedulers:
            scheduler.step()
        self._last_lr = rates_of(self.optimizer)

    state_dict, load_state_dict = SequentialLR.state_dict, SequentialLR.load_state_dict


def for_groups(name, optimizer, value):
    """One value for each group of parameters."""
    if isinstance(value, (list, tuple)):
        if len(value) != len(optimizer.param_groups):
            raise ValueError(f"{name} must have the same length as optimizer.param_groups. {name} has {len(value)} values, param_groups has {len(optimizer.param_groups)}.")
        return list(value)
    return [value] * len(optimizer.param_groups)


class CyclicLR(LRScheduler):
    """The rate goes up and down between two values, and the momentum the other way round."""

    def __init__(
        self, optimizer, base_lr, max_lr, step_size_up=2000, step_size_down=None, mode="triangular", gamma=1.0, scale_fn=None, scale_mode="cycle",
        cycle_momentum=True, base_momentum=0.8, max_momentum=0.9, last_epoch=-1,
    ):
        if not isinstance(optimizer, Optimizer):
            raise TypeError(f"{type(optimizer).__name__} is not an Optimizer")
        base_lrs, self.max_lrs = for_groups("base_lr", optimizer, base_lr), for_groups("max_lr", optimizer, max_lr)
        if mode not in ("triangular", "triangular2", "exp_range") and scale_fn is None:
            raise ValueError("mode is invalid and scale_fn is None")
        if last_epoch == -1:
            for group, rate in zip(optimizer.param_groups, base_lrs):
                set_rate(group, rate)
        up, down = float(step_size_up), float(step_size_up if step_size_down is None else step_size_down)
        self.total_size, self.step_ratio, self.mode, self.gamma = up + down, up / (up + down), mode, gamma
        self._scale_fn_custom = scale_fn
        self.scale_mode = scale_mode if scale_fn is not None else "iterations" if mode == "exp_range" else "cycle"
        self.cycle_momentum = cycle_momentum
        if cycle_momentum:
            if "momentum" not in optimizer.defaults and "betas" not in optimizer.defaults:
                raise ValueError("optimizer must support momentum or beta1 with `cycle_momentum` option enabled")
            self.use_beta1 = "betas" in optimizer.defaults
            self.base_momentums = for_groups("base_momentum", optimizer, base_momentum)
            self.max_momentums = for_groups("max_momentum", optimizer, max_momentum)
            if last_epoch == -1:
                self.set_momentum(optimizer, self.max_momentums)
                for group, low, high in zip(optimizer.param_groups, self.base_momentums, self.max_momentums):
                    group["base_momentum"], group["max_momentum"] = low, high
        super().__init__(optimizer, last_epoch)
        self.base_lrs = base_lrs

    def set_momentum(self, optimizer, values):
        for group, value in zip(optimizer.param_groups, values):
            group.update({"betas": (value, *group["betas"][1:])} if self.use_beta1 else {"momentum": value})

    def scale_fn(self, x):
        if self._scale_fn_custom is not None:
            return self._scale_fn_custom(x)
        return {"triangular": 1.0, "triangular2": 1 / 2.0 ** (x - 1), "exp_range": self.gamma**x}[self.mode]

    def get_lr(self):
        cycle = math.floor(1 + self.last_epoch / self.total_size)
        place = 1.0 + self.last_epoch / self.total_size - cycle
        height = place / self.step_ratio if place <= self.step_ratio else (place - 1) / (self.step_ratio - 1)
        height *= self.scale_fn(cycle if self.scale_mode == "cycle" else self.last_epoch)
        if self.cycle_momentum:
            self.set_momentum(self.optimizer, [high - (high - low) * height for low, high in zip(self.base_momentums, self.max_momentums)])
        return [low + (high - low) * height for low, high in zip(self.base_lrs, self.max_lrs)]

    def state_dict(self):
        state = super().state_dict()
        custom = state["_scale_fn_custom"]
        state["_scale_fn_custom"] = None if custom is None or isinstance(custom, types.FunctionType) else dict(vars(custom))
        return state

    def load_state_dict(self, state_dict):
        custom = self._scale_fn_custom
        super().load_state_dict(state_dict)
        self._scale_fn_custom = custom
        if state_dict.get("_scale_fn_custom"):
            vars(custom).update(state_dict["_scale_fn_custom"])


# rustorch.optim.swa_utils


def get_ema_avg_fn(decay=0.999):
    """The average in which older values count less and less."""
    if not 0.0 <= decay <= 1.0:
        raise ValueError(f"Invalid decay value {decay} provided. Please provide a value in [0,1] range.")
    return no_grad()(lambda averaged, current, count: decay * averaged + (1 - decay) * current)


def get_swa_avg_fn():
    """The average in which all values count the same."""
    return no_grad()(lambda averaged, current, count: averaged + (current - averaged) / (count + 1))


def for_all(average):
    """The same for lists of tensors, in place."""

    @no_grad()
    def update(averaged, current, count):
        for old, new in zip(averaged, current):
            old.copy_(average(old, new, count))

    return update


class AveragedModel(Module):
    """A copy of a model whose parameters are the average of all its versions."""

    def __init__(self, model, device=None, avg_fn=None, multi_avg_fn=None, use_buffers=False):
        super().__init__()
        if avg_fn is not None and multi_avg_fn is not None:
            raise AssertionError("Only one of avg_fn and multi_avg_fn should be provided")
        self.module = copy.deepcopy(model)
        self.register_buffer("n_averaged", rt.tensor(0))
        self.avg_fn, self.multi_avg_fn, self.use_buffers = avg_fn, multi_avg_fn, use_buffers

    def forward(self, *args, **options):
        return self.module(*args, **options)

    def update_parameters(self, model):
        kinds = ("parameters", "buffers") if self.use_buffers else ("parameters",)
        averaged, current = ([value.detach() for kind in kinds for value in getattr(part, kind)()] for part in (self.module, model))
        if int(self.n_averaged):
            (self.multi_avg_fn or for_all(self.avg_fn or get_swa_avg_fn()))(averaged, current, self.n_averaged)
        else:
            for old, new in zip(averaged, current):
                old.copy_(new)
        if not self.use_buffers:
            for old, new in zip(self.module.buffers(), model.buffers()):
                old.detach().copy_(new.detach())
        self.n_averaged.add_(1)


@no_grad()
def update_bn(loader, model, device=None):
    """Computes the statistics of all `BatchNorm` layers again, with the inputs in `loader`."""
    layers = {module: module.momentum for module in model.modules() if isinstance(module, BatchNorm)}
    if not layers:
        return
    training = model.training
    model.train()
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    for input in loader:
        model(input[0] if isinstance(input, (list, tuple)) else input)
    for layer, momentum in layers.items():
        layer.momentum = momentum
    model.train(training)


class SWALR(LRScheduler):
    """Goes to the rate `swa_lr`, and stays there."""

    def __init__(self, optimizer, swa_lr, anneal_epochs=10, anneal_strategy="cos", last_epoch=-1):
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError(f"anneal_strategy must by one of 'cos' or 'linear', instead got {anneal_strategy}")
        if not isinstance(anneal_epochs, int) or anneal_epochs < 0:
            raise ValueError(f"anneal_epochs must be equal or greater than 0, got {anneal_epochs}")
        for group, rate in zip(optimizer.param_groups, for_groups("swa_lr", optimizer, swa_lr)):
            group["swa_lr"] = rate
        self.anneal_epochs, self.anneal_strategy = anneal_epochs, anneal_strategy
        super().__init__(optimizer, last_epoch)

    def share(self, step):
        """How much of `swa_lr` the rate has after this step."""
        place = max(0, min(1, step / max(1, self.anneal_epochs)))
        return place if self.anneal_strategy == "linear" else (1 - math.cos(math.pi * place)) / 2

    def get_lr(self):
        step = self._step_count - 1
        if not self.anneal_epochs:
            step = max(1, step)
        before, now, rates = self.share(step - 1), self.share(step), []
        for group, rate in zip(self.optimizer.param_groups, rates_of(self.optimizer)):
            goal = group["swa_lr"]
            start = goal if before == 1 else (rate - before * goal) / (1 - before)
            rates.append(goal * now + start * (1 - now))
        return rates
