"""The other optimizers and schedules, hooks and averages of models, compared with official PyTorch."""

import copy
import pickle
import warnings

import numpy as np
import pytest
import torch
import torch.optim.swa_utils
from test_functions_parity import LIBRARIES

import rustorch

rng = np.random.default_rng(2)
FIRST, SECOND, X, Y = rng.normal(size=(4, 3)), rng.normal(size=(3, 5)), rng.normal(size=(6, 4)), rng.normal(size=(6, 5))


class Problem:
    """A small network with two weights, and an optimizer for it."""

    def __init__(self, lib, build):
        self.lib = lib
        self.weights = [lib.nn.Parameter(lib.tensor(value)) for value in (FIRST, SECOND)]
        self.optimizer = build(lib.optim, self.weights)

    def loss(self):
        self.optimizer.zero_grad()
        x, y = self.lib.tensor(X), self.lib.tensor(Y)
        loss = ((x @ self.weights[0]).tanh() @ self.weights[1] - y).square().mean()
        loss.backward()
        return loss

    def steps(self, count):
        for _ in range(count):
            self.optimizer.step(self.loss)
        return [weight.detach().numpy().copy() for weight in self.weights]


def moved(value):
    """A state of PyTorch for Rustorch."""
    if isinstance(value, torch.Tensor):
        return rustorch.tensor(value.detach().numpy().copy())
    if isinstance(value, dict):
        return {key: moved(part) for key, part in value.items()}
    return [moved(part) for part in value] if isinstance(value, list) else value


OPTIMIZERS = {
    "asgd": lambda optim, weights: optim.ASGD(weights, lr=0.05, lambd=0.01, t0=3, weight_decay=0.1),
    "rprop": lambda optim, weights: optim.Rprop(weights, lr=0.02, etas=(0.4, 1.3), step_sizes=(1e-4, 0.1)),
    "adafactor": lambda optim, weights: optim.Adafactor(weights, lr=0.1, weight_decay=0.1),
    "adafactor_up": lambda optim, weights: optim.Adafactor(weights, lr=0.1, eps=(1e-20, 1e-2), d=2.0, maximize=True),
    "lbfgs": lambda optim, weights: optim.LBFGS(weights, lr=0.1, max_iter=4, history_size=3),
    "lbfgs_search": lambda optim, weights: optim.LBFGS(weights, max_iter=3, line_search_fn="strong_wolfe"),
    "adam_decoupled": lambda optim, weights: optim.Adam(weights, weight_decay=0.1, decoupled_weight_decay=True),
    "rate_as_tensor": lambda optim, weights: optim.Adamax(weights, lr=(torch if optim is torch.optim else rustorch).tensor(0.02)),
}


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_optimizers(name):
    expected, actual = (Problem(lib, OPTIMIZERS[name]) for lib in LIBRARIES)
    assert repr(expected.optimizer) == repr(actual.optimizer)
    for left, right in zip(expected.steps(5), actual.steps(5)):
        np.testing.assert_allclose(right, left, rtol=1e-8, atol=1e-8)
    # A saved state of PyTorch continues in Rustorch, and one of Rustorch in a copy.
    state = expected.optimizer.state_dict()
    assert list(state["param_groups"][0])[-1] == list(actual.optimizer.state_dict()["param_groups"][0])[-1] == "params"
    copied = Problem(rustorch, OPTIMIZERS[name])
    for weight, value in zip(copied.weights, expected.weights):
        weight.data.copy_(moved(value))
    copied.optimizer.load_state_dict(moved(state))
    again = pickle.loads(pickle.dumps(actual.optimizer.state_dict()))
    actual.optimizer.load_state_dict(again)
    wanted = expected.steps(3)
    for problem in (actual, copied):
        for left, right in zip(wanted, problem.steps(3)):
            np.testing.assert_allclose(right, left, rtol=1e-7, atol=1e-7)


def test_muon():
    # PyTorch calculates its directions with 16 bits.
    for options in ({}, {"nesterov": False, "adjust_lr_fn": "match_rms_adamw"}):
        results = [Problem(lib, lambda optim, weights: optim.Muon(weights, lr=0.05, **options)).steps(5) for lib in LIBRARIES]
        for left, right in zip(*results):
            np.testing.assert_allclose(right, left, atol=2e-2)
    with pytest.raises(ValueError, match="only supports 2D"):
        rustorch.optim.Muon([rustorch.ones(3, requires_grad=True)])


@pytest.mark.parametrize("name,options,text", [
    ("Rprop", {"etas": (1.5, 1.2)}, "Invalid eta values"), ("Adafactor", {"beta2_decay": 0.8}, "beta2_decay should be"),
    ("Adafactor", {"d": 0.5}, "Clipping threshold d"), ("Muon", {"adjust_lr_fn": "other"}, "is not supported"), ("ASGD", {"weight_decay": -1}, "Invalid weight_decay"),
])
def test_wrong_options(name, options, text):
    for lib in LIBRARIES:
        with pytest.raises(ValueError, match=text):
            getattr(lib.optim, name)([lib.ones(2, 2, requires_grad=True)], **options)


def test_named_and_repeated_parameters():
    states = []
    for lib in LIBRARIES:
        model = lib.nn.Linear(2, 2)
        optimizer = lib.optim.SGD(model.named_parameters(), lr=0.1)
        states.append(optimizer.state_dict())
        with pytest.raises(ValueError, match="with/without names"):
            lib.optim.SGD([("weight", model.weight), model.bias])
        with pytest.warns(UserWarning, match="duplicate parameters"):
            lib.optim.Rprop([model.weight, model.weight])
        with pytest.raises(ValueError, match="more than one parameter group"):
            lib.optim.SGD([{"params": [model.weight]}, {"params": [model.weight]}])
    assert states[0] == states[1]


def test_hooks_of_optimizers():
    logs = []
    for lib in LIBRARIES:
        log = []
        problem = Problem(lib, lambda optim, weights: optim.RMSprop(weights))
        optimizer = problem.optimizer
        optimizer.register_step_pre_hook(lambda optimizer, args, options: log.append(("before", len(args), sorted(options))))
        handle = optimizer.register_step_post_hook(lambda optimizer, args, options: log.append("after"))
        optimizer.register_state_dict_pre_hook(lambda optimizer: log.append("save"))
        optimizer.register_state_dict_post_hook(lambda optimizer, state: {**state, "more": 1})
        optimizer.register_load_state_dict_pre_hook(lambda optimizer, state: log.append(state.pop("more")))
        optimizer.register_load_state_dict_post_hook(lambda optimizer: log.append("loaded"))
        problem.steps(1)
        handle.remove()
        problem.loss()
        optimizer.step()
        optimizer.load_state_dict(optimizer.state_dict())
        logs.append(log)
    assert len(logs[0]) == 6 and logs[0][1:3] == logs[1][1:3]
    assert [entry if isinstance(entry, (str, int)) else entry[0] for entry in logs[0]] == [entry if isinstance(entry, (str, int)) else entry[0] for entry in logs[1]]


SCHEDULES = {
    "cyclic": lambda lib, optimizer: lib.optim.lr_scheduler.CyclicLR(optimizer, 0.01, 0.1, 3), "cyclic_half": lambda lib, optimizer: lib.optim.lr_scheduler.CyclicLR(optimizer, 0.01, 0.1, 3, 5, "triangular2"),
    "cyclic_power": lambda lib, optimizer: lib.optim.lr_scheduler.CyclicLR(optimizer, 0.01, [0.1, 0.2], 4, mode="exp_range", gamma=0.9),
    "cyclic_own": lambda lib, optimizer: lib.optim.lr_scheduler.CyclicLR(optimizer, 0.01, 0.1, 3, scale_fn=lambda x: 1 / x, cycle_momentum=False),
    "chained": lambda lib, optimizer: lib.optim.lr_scheduler.ChainedScheduler([lib.optim.lr_scheduler.ConstantLR(optimizer, 0.5, 3), lib.optim.lr_scheduler.ExponentialLR(optimizer, 0.9)]),
    "swa": lambda lib, optimizer: lib.optim.swa_utils.SWALR(optimizer, 0.05, 5), "swa_linear": lambda lib, optimizer: lib.optim.swa_utils.SWALR(optimizer, [0.05, 0.07], 4, "linear"),
}


@pytest.mark.parametrize("name", SCHEDULES)
@pytest.mark.parametrize("kind,options", [("SGD", {"momentum": 0.5}), ("AdamW", {})])
def test_schedules(name, kind, options):
    traces = []
    for lib in LIBRARIES:
        groups = [{"params": [lib.ones(2, requires_grad=True)]}, {"params": [lib.ones(2, requires_grad=True)], "lr": 0.3}]
        optimizer = getattr(lib.optim, kind)(groups, lr=0.2, **options)
        schedule, trace = SCHEDULES[name](lib, optimizer), []
        for step in range(18):
            trace.append([(group["lr"], group.get("momentum", 0), *group.get("betas", ())) for group in optimizer.param_groups])
            optimizer.step()
            schedule.step()
            if step == 9:
                schedule.load_state_dict(copy.deepcopy(schedule.state_dict()))
        traces.append(trace + [[(rate,) * len(trace[0][0]) for rate in schedule.get_last_lr()]])
    np.testing.assert_allclose(*map(np.array, traces), rtol=1e-12)


def test_averages_of_models():
    results = []
    for lib in LIBRARIES:
        for average in (None, "ema"):
            model = lib.nn.Sequential(lib.nn.Linear(4, 3, bias=False), lib.nn.BatchNorm1d(3)).double()
            tools = lib.optim.swa_utils
            averaged = tools.AveragedModel(model, multi_avg_fn=tools.get_ema_multi_avg_fn(0.9) if average else None)
            for step in range(4):
                model[0].weight.data.copy_(lib.tensor(FIRST.T * (step + 1)))
                averaged.update_parameters(model)
            assert averaged.n_averaged.item() == 4 and next(iter(averaged.state_dict())) == "n_averaged"
            tools.update_bn([(lib.tensor(X), 0), (lib.tensor(X * 2 + 1), 0)], averaged)
            assert averaged.training and averaged.module[1].momentum == 0.1
            results.append([value.numpy() for value in averaged.eval().state_dict().values()] + [averaged(lib.tensor(X)).detach().numpy()])
    for left, right in zip(results[:2], results[2:]):
        for expected, actual in zip(left, right):
            np.testing.assert_allclose(actual, expected, rtol=1e-9)


def test_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Problem(rustorch, lambda optim, weights: optim.ASGD(weights)).steps(1)


def test_lbfgs_keeps_no_lists_of_another_one():
    results = []
    for lib in LIBRARIES:

        def run(optimizer, param):
            def closure():
                optimizer.zero_grad()
                loss = ((param - 1) ** 4).sum()
                loss.backward()
                return loss

            optimizer.step(closure)

        first = lib.nn.Parameter(lib.tensor([3.0, -2.0, 0.5], dtype=lib.float64))
        one = lib.optim.LBFGS([first], max_iter=3)
        run(one, first)
        second = lib.nn.Parameter(first.detach().clone())
        two = lib.optim.LBFGS([second], max_iter=3)
        # PyTorch still shares the last gradient, and so changes the first optimizer by accident.
        state = one.state_dict()
        two.load_state_dict(copy.deepcopy(state) if lib is torch else state)
        run(two, second)
        count = len(one.state_dict()["state"][0]["old_dirs"])
        run(one, first)
        results.append((count, first.detach().numpy()))
    assert results[0][0] == results[1][0]
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=1e-9)


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW", "RMSprop"])
def test_learning_rate_as_a_tensor(name):
    results = []
    for lib in LIBRARIES:
        rate = lib.tensor(0.1, dtype=lib.float64)
        problem = Problem(lib, lambda optim, weights, rate=rate: getattr(optim, name)(weights, lr=rate))
        schedule = lib.optim.lr_scheduler.StepLR(problem.optimizer, 2, 0.5)
        for step in range(6):
            problem.steps(1)
            schedule.step()
            if step == 3:
                rate.fill_(0.3)
        other = Problem(lib, lambda optim, weights: getattr(optim, name)(weights))
        other.optimizer.load_state_dict(problem.optimizer.state_dict())
        rate.fill_(0.7)
        assert problem.optimizer.param_groups[0]["lr"] is rate
        results.append([other.optimizer.param_groups[0]["lr"].item(), *(weight.detach().numpy() for weight in problem.weights)])
        for wrong in (lib.tensor([0.1, 0.2]), lib.tensor(-0.1)):
            with pytest.raises(ValueError):
                getattr(lib.optim, name)([lib.nn.Parameter(lib.ones(1))], lr=wrong)
    for expected, actual in zip(*results):
        np.testing.assert_allclose(actual, expected, rtol=1e-9)
