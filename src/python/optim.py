"""`rustorch.optim`: the optimizers and the schedules of the learning rate."""

import bisect
import itertools
import math
import types
from collections import Counter, defaultdict

import rustorch._native as rt
from rustorch._tensors import Tensor, enable_grad, no_grad


# What the optimizers in Rust remember. Programs can add entries of their own.
NATIVE = ("step", "momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq")


class Optimizer:
    """Groups of parameters, each with its own options. The updates are computed in Rust."""

    native = None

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
        params = [param[1] if isinstance(param, tuple) else param for param in params]
        group = {**group, **{key: group.get(key, value) for key, value in self.defaults.items()}, "params": params}
        if not self.native:
            check_options(group)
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
        return {**self.__dict__, "natives": [native._state() for native in self.natives], }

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
        return {key: group[key] for key in self.defaults}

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
        return self.param_groups[0]["lr"]

    @lr.setter
    def lr(self, value):
        self.natives[0].lr = value  # Checks the type.
        for group in self.param_groups:
            group["lr"] = value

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
                    for param in group["params"]:
                        if param.grad is not None:
                            self.update(param, param.grad, self.state[param], group)
        return loss

    def update(self, param, grad, state, group):
        raise NotImplementedError("a subclass of Optimizer needs its own step()")

    def zero_grad(self, set_to_none=True):
        for group in self.param_groups:
            for param in group["params"]:
                param.grad = None if set_to_none or param.grad is None else rt.zeros_like(param.grad)

    def state_dict(self):
        self.take_state()
        index = itertools.count()
        groups = [{**group, "params": [next(index) for _ in group["params"]]} for group in self.param_groups]
        params = [param for group in self.param_groups for param in group["params"]]
        states = [state for native in self.natives for state in native._state()] if self.native else [self.state.get(param) for param in params]
        if self.native and self.shown is not None:
            own = ({key: value for key, value in self.shown.get(param, {}).items() if key not in NATIVE} for param in params)
            states = [{**state, **more} for state, more in zip(states, own)]
        return {"state": {index: state for index, state in enumerate(states) if state}, "param_groups": groups}

    def load_state_dict(self, state_dict):
        groups = state_dict["param_groups"]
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
                    if isinstance(value, Tensor) and value.ndim and value.shape != param.shape:
                        raise ValueError(f"the loaded {key} has shape {value.shape}, but the parameter has {param.shape}")
            if self.native:
                native = self.build(group)
                native._set_state([self.native_part(state) for state in states])
                natives.append(native)
                own.update({param: {key: value for key, value in state.items() if key not in NATIVE} for param, state in zip(old["params"], states)})
            else:
                self.state.update({param: dict(state) for param, state in zip(old["params"], states)})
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
        if isinstance(group.get(key), Tensor):
            raise TypeError(f"{key} must be real number, not Tensor")
        if key in group and not (0.0 <= group[key] and (key != "rho" or group[key] <= 1.0)):
            raise ValueError(f"Invalid {names.get(key, key + ' value')}: {group[key]}")
    for index, beta in enumerate(group.get("betas", ())):
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"Invalid beta parameter at index {index}: {beta}")


def ignore_speed(foreach=None, capturable=False, differentiable=False, fused=None):
    """PyTorch's options for speed, which do not change the results."""
    if differentiable:
        raise NotImplementedError("differentiable=True is not supported")


class SGD(Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0, dampening=0, weight_decay=0, nesterov=False, *, maximize=False, **speed):
        ignore_speed(**speed)
        options = dict(lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay, nesterov=nesterov, maximize=maximize)
        super().__init__(params, options)


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False, *, maximize=False, **speed):
        ignore_speed(**speed)
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize))


class AdamW(Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, amsgrad=False, *, maximize=False, **speed):
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad, maximize=maximize, **speed)


def count(state, param, *names):
    """Starts the state of a parameter with zeros, and returns the number of this step."""
    if not state:
        state["step"] = rt.zeros(())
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
    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False, *, maximize=False, **speed):
        ignore_speed(**speed)
        super().__init__(params, dict(lr=lr, momentum=momentum, alpha=alpha, eps=eps, centered=centered, weight_decay=weight_decay, maximize=maximize))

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
    def __init__(self, params, lr=1e-2, lr_decay=0, weight_decay=0, initial_accumulator_value=0, eps=1e-10, *, maximize=False, **speed):
        ignore_speed(**speed)
        options = dict(lr=lr, lr_decay=lr_decay, eps=eps, weight_decay=weight_decay, initial_accumulator_value=initial_accumulator_value, maximize=maximize)
        super().__init__(params, options)
        for group in self.param_groups:
            for param in group["params"]:
                self.state[param] = {"step": rt.zeros(()), "sum": rt.full_like(param.detach(), initial_accumulator_value)}

    def update(self, param, grad, state, group):
        step = count(state, param, "sum")
        grad = decayed(param, grad, group)
        state["sum"].add_(grad * grad)
        param.sub_(grad / (state["sum"].sqrt() + group["eps"]), alpha=group["lr"] / (1 + (step - 1) * group["lr_decay"]))


class Adadelta(Optimizer):
    def __init__(self, params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0, *, maximize=False, **speed):
        ignore_speed(**speed)
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay, maximize=maximize))

    def update(self, param, grad, state, group):
        count(state, param, "square_avg", "acc_delta")
        grad, eps = decayed(param, grad, group), group["eps"]
        squares = average(state["square_avg"], grad * grad, group["rho"])
        change = (state["acc_delta"] + eps).sqrt() / (squares + eps).sqrt() * grad
        average(state["acc_delta"], change * change, group["rho"])
        param.sub_(change, alpha=group["lr"])


class Adamax(Optimizer):
    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, *, maximize=False, **speed):
        ignore_speed(**speed)
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, maximize=maximize))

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
        maximize=False, **speed,
    ):
        ignore_speed(**speed)
        options = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, momentum_decay=momentum_decay)
        super().__init__(params, {**options, "decoupled_weight_decay": decoupled_weight_decay, "maximize": maximize})

    def update(self, param, grad, state, group):
        if not state:
            state.update({"mu_product": rt.ones(()), "step": rt.zeros(()), "exp_avg": rt.zeros_like(param), "exp_avg_sq": rt.zeros_like(param)})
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
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, decoupled_weight_decay=False, *, maximize=False, **speed,
    ):
        ignore_speed(**speed)
        options = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, decoupled_weight_decay=decoupled_weight_decay, maximize=maximize)
        super().__init__(params, options)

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
                group.setdefault("initial_lr", group["lr"])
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
            group["lr"] = rate
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]

    def get_lr(self):
        raise NotImplementedError("a subclass of LRScheduler needs its own get_lr()")

    def scaled(self, factor):
        return [group["lr"] * factor for group in self.optimizer.param_groups]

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
        self._last_lr = [group["lr"] for group in optimizer.param_groups]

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
                rate = max(group["lr"] * self.factor, least)
                if group["lr"] - rate > self.eps:
                    group["lr"] = rate
            self.cooldown_counter, self.num_bad_epochs = self.cooldown, 0
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]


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
        return [group["lr"] * factor(self.last_epoch) for group, factor in zip(self.optimizer.param_groups, self.lr_lambdas)]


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
            group["lr"] = group["initial_lr"]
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
