"""Mistakes that reviews found in the everyday names, compared with official PyTorch 2.9.1."""

import copy
import io
import pickle
import struct
import sys
import tracemalloc
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy
import pytest
import rustorch
import torch
from test_everyday_parity import LIBRARIES
from test_everyday_parity import both as both_gradients


def both(run):
    both_gradients(run, gradient=False)


def leaf(lib, *shape):
    count = int(numpy.prod(shape))
    return lib.tensor([(place * 7 % 11 - 5) / 4 for place in range(count)], dtype=lib.float64).reshape(shape).requires_grad_()


def gradients(run, *shapes):
    """The result and the gradients of all inputs."""
    def compute(lib, _):
        inputs = [leaf(lib, *shape) for shape in shapes]
        result = run(lib, *inputs)
        (result * lib.arange(1, result.numel() + 1).reshape(tuple(result.shape))).sum().backward()
        return [result.detach(), *(lib.zeros(1) if item.grad is None else item.grad for item in inputs)]

    both(compute)


def put(*index):
    def run(lib, x, w):
        y = x * 2
        y[tuple(lib.tensor(item) if isinstance(item, list) else item for item in index)] = w
        return y

    return run


def loop(lib, x, w):
    y = lib.zeros(5, 3, dtype=lib.float64)
    for row in range(5):
        y[row] = w * row
    return y


def from_itself(lib, x, w):
    y = x * 1
    y[0] = y[1]
    y[:, 0] = y[:, 1]
    y[lib.tensor([2, 3])] = y[0] * 2
    return y


def masked(lib, x, w):
    y = x * 1
    y[x > 0] = w[0]
    return y


@pytest.mark.parametrize("run,shapes", [
    (put(1), [(4, 3), (3,)]), (put(slice(None), 1), [(4, 3), (4,)]), (put(slice(1, None, 2)), [(4, 3), (1, 3)]), (put(0), [(4, 3), (1, 1, 3)]), (put([0, 0, 1]), [(4,), (3,)]),
    (put([0, 0, 2], slice(1, 3)), [(4, 3), (3, 1)]), (put(slice(0, 0)), [(4, 3), (3,)]), (put(...), [(4, 3), (4, 3)]), (put(2, 1), [(4, 3), ()]),
    (loop, [(1,), (3,)]), (from_itself, [(4, 3), (1,)]), (masked, [(4, 3), (1,)]),
])
def test_gradients_of_index_assignment(run, shapes):
    gradients(run, *shapes)


def test_index_assignment_errors():
    for lib in LIBRARIES:
        with pytest.raises(IndexError):
            y = lib.zeros(2)
            y[5] = lib.ones(1, requires_grad=True)[0]
    y = rustorch.ones(3, 3, requires_grad=True) * 2
    with pytest.raises(ValueError):
        y[:] = y.t()
    kept = y[0]
    with pytest.raises(ValueError, match="shares its memory"):
        y[0] = 1.0
    assert kept.tolist() == [2.0] * 3


def test_whole_numbers_never_get_a_gradient():
    for lib in LIBRARIES:
        x = lib.zeros(3, dtype=lib.int64)
        x[0] = lib.tensor([2.5], requires_grad=True)[0]
        assert x.tolist() == [2, 0, 0] and not x.requires_grad
        file = io.BytesIO()
        lib.save(x, file)
        file.seek(0)
        assert lib.load(file).tolist() == [2, 0, 0]


def test_generators_in_several_threads():
    def numbers(seed):
        generator = rustorch.Generator().manual_seed(seed)
        return [rustorch.rand(3, generator=generator).tolist() for _ in range(200)]

    expected = [numbers(seed) for seed in range(4)]
    rustorch.manual_seed(5)
    shared = rustorch.rand(4).tolist()
    rustorch.manual_seed(5)
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(numbers, range(4))) == expected
    finally:
        sys.setswitchinterval(before)
    assert rustorch.rand(4).tolist() == shared


@pytest.mark.parametrize("change", ["squeeze_", "unsqueeze_"])
def test_reshaping_in_place_keeps_gradients(change):
    def run(lib, x):
        arguments = () if change == "squeeze_" else (0,)
        parameter = lib.nn.Parameter(lib.ones(1, 3, dtype=lib.float64))
        parameter.sum().backward()
        result = leaf(lib, 1, 3) * 3
        with lib.no_grad():
            getattr(parameter, change)(*arguments)
            getattr(result, change)(*arguments)
        assert parameter.requires_grad and parameter.is_leaf and parameter.grad.tolist() == [[1.0] * 3]
        assert result.requires_grad
        return result.detach()

    both(run)
    x = rustorch.ones(1, 3, requires_grad=True)
    y = x * 3
    with rustorch.no_grad():
        y.squeeze_()
    y.sum().backward()
    assert x.grad.tolist() == [[3.0] * 3]


def test_copies_keep_requires_grad():
    for lib in LIBRARIES:
        x = lib.ones(2, requires_grad=True)
        assert copy.copy(x).requires_grad and pickle.loads(pickle.dumps(x)).requires_grad
        assert not copy.copy(lib.ones(2)).requires_grad
        shared = lib.zeros(2)
        copy.copy(shared)[0] = 1.0
        assert shared.tolist() == [1.0, 0.0]
        assert type(copy.copy(lib.nn.Parameter(shared))) is lib.nn.Parameter


# Schedules


def rates(lib, make, change=None):
    optimizer = lib.optim.SGD([lib.ones(1, requires_grad=True)], lr=0.1)
    schedules = make(lib.optim.lr_scheduler, optimizer)
    found = [optimizer.param_groups[0]["lr"]]
    for step in range(12):
        optimizer.step()
        for schedule in schedules:
            schedule.step()
        if step == change:
            optimizer.param_groups[0]["lr"] = 0.01
        found.append(optimizer.param_groups[0]["lr"])
    return found


SCHEDULES = {
    "step": lambda s, o: [s.StepLR(o, 3, 0.5)], "milestones": lambda s, o: [s.MultiStepLR(o, [2, 2, 7], 0.5)], "exponential": lambda s, o: [s.ExponentialLR(o, 0.9)],
    "linear": lambda s, o: [s.LinearLR(o, 0.1, total_iters=4)], "constant": lambda s, o: [s.ConstantLR(o, 0.5, 4)], "polynomial": lambda s, o: [s.PolynomialLR(o, 5, 2.0)],
    "cosine": lambda s, o: [s.CosineAnnealingLR(o, 5, 0.001)], "restarts": lambda s, o: [s.CosineAnnealingWarmRestarts(o, 3, 2)], "factor": lambda s, o: [s.MultiplicativeLR(o, lambda epoch: 0.9)],
    "two": lambda s, o: [s.LinearLR(o, 0.1, total_iters=4), s.StepLR(o, 3, 0.5)], "both": lambda s, o: [s.ExponentialLR(o, 0.9), s.MultiStepLR(o, [2, 5], 0.5)],
    "sequence": lambda s, o: [s.SequentialLR(o, [s.LinearLR(o, 0.1, total_iters=3), s.CosineAnnealingLR(o, 6), s.StepLR(o, 1, 0.5)], [3, 8])],
}


@pytest.mark.parametrize("change", [None, 2])
@pytest.mark.parametrize("name", SCHEDULES)
def test_schedules_together_and_with_changes_by_hand(name, change):
    expected, found = (rates(lib, SCHEDULES[name], change) for lib in LIBRARIES)
    assert found == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_one_cycle_leaves_its_rates_in_the_groups():
    found = []
    for lib in LIBRARIES:
        optimizer = lib.optim.Adam([lib.ones(1, requires_grad=True)], lr=0.1)
        cycle = lib.optim.lr_scheduler.OneCycleLR(optimizer, 1.0, total_steps=10)
        step = lib.optim.lr_scheduler.StepLR(optimizer, 3, 0.5)
        for _ in range(7):
            cycle.step()
            step.step()
        group = optimizer.param_groups[0]
        found.append([step.base_lrs[0], group["lr"], group["betas"][0], *(group[key] for key in ("initial_lr", "max_lr", "min_lr", "max_momentum", "base_momentum"))])
    assert found[1] == pytest.approx(found[0], rel=1e-9)


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("threshold_mode", ["rel", "abs"])
def test_plateaus(mode, threshold_mode):
    found = []
    for lib in LIBRARIES:
        optimizer = lib.optim.SGD([lib.ones(1, requires_grad=True)], lr=1.0)
        schedule = lib.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode, 0.5, 0, 0.1, threshold_mode)
        rates = []
        for value in (float("nan"), 1.0, 1.05, 1.05, 0.95, 0.5, -1.0, -1.05, 2.0, float("inf"), 3.0):
            schedule.step(value)
            rates += [optimizer.param_groups[0]["lr"], schedule.best]
        found.append(rates)
    assert found[0] == found[1]


@pytest.mark.parametrize("name", ["lambda", "factor", "cycle"])
def test_pytorch_continues_our_schedules(name):
    class Halves:
        def __init__(self, share):
            self.share = share

        def __call__(self, epoch):
            return self.share**epoch

    make = {"lambda": lambda s, o, share: s.LambdaLR(o, Halves(share)), "factor": lambda s, o, share: s.MultiplicativeLR(o, lambda epoch: 0.9), "cycle": lambda s, o, share: s.OneCycleLR(o, 1.0, total_steps=12)}[name]
    made = []
    for lib, share in ((rustorch, 0.5), (torch, 0.9)):
        optimizer = lib.optim.SGD([lib.ones(1, requires_grad=True)], lr=0.1, momentum=0.9)
        made.append((optimizer, make(lib.optim.lr_scheduler, optimizer, share)))
    (ours, first), (official, second) = made
    for _ in range(3):
        ours.step()
        first.step()
    official.load_state_dict(ours.state_dict())
    second.load_state_dict(first.state_dict())
    for _ in range(4):
        first.step()
        official.step()
        second.step()
        assert ours.param_groups[0]["lr"] == pytest.approx(official.param_groups[0]["lr"], rel=1e-9)


def test_own_entries_in_the_state():
    for name in ("SGD", "Adam", "RMSprop"):
        for lib in LIBRARIES:
            parameters = [lib.ones(2, requires_grad=True) for _ in range(2)]
            optimizer = getattr(lib.optim, name)(parameters, lr=0.1)
            if name != "SGD":  # The others see from an empty state that this is the first step.
                parameters[0].grad = lib.ones(2)
                optimizer.step()
            held = optimizer.state[parameters[0]]
            held["mine"], held["slow"] = 7, lib.ones(2)
            for _ in range(2):
                parameters[0].grad = lib.ones(2)
                optimizer.step()
            assert optimizer.state[parameters[0]] is held and held["mine"] == 7 and held["slow"].tolist() == [1.0, 1.0]
            saved = optimizer.state_dict()
            assert saved["state"][0]["mine"] == 7
            other = getattr(lib.optim, name)(parameters, lr=0.1)
            other.load_state_dict(saved)
            assert other.state[parameters[0]]["mine"] == 7
            twin = copy.deepcopy(optimizer)
            assert twin.state[twin.param_groups[0]["params"][0]]["mine"] == 7


def test_tensors_in_the_state_stay_the_same_ones():
    for name, key in (("SGD", "momentum_buffer"), ("Adam", "exp_avg"), ("RMSprop", "square_avg")):
        found = []
        for lib in LIBRARIES:
            parameter = lib.ones(2, requires_grad=True)
            optimizer = getattr(lib.optim, name)([parameter], lr=0.1, **({"momentum": 0.9} if name == "SGD" else {}))
            parameter.grad = lib.ones(2)
            optimizer.step()
            held = optimizer.state[parameter][key]
            optimizer.step()
            found.append(held.tolist())
            held.zero_()
            optimizer.step()
            other = copy.deepcopy(optimizer)
            other.param_groups[0]["params"][0].grad = lib.ones(2)
            other.step()
            found[-1] += parameter.tolist() + other.param_groups[0]["params"][0].tolist()
        assert found[1] == pytest.approx(found[0], rel=1e-5)


@pytest.mark.parametrize("name", ["milestones", "constant", "factor", "sequence", "cosine"])
def test_schedules_continue_from_pytorch(name):
    made = []
    for lib in LIBRARIES:
        optimizer = lib.optim.SGD([lib.ones(1, requires_grad=True)], lr=0.1)
        made.append((optimizer, SCHEDULES[name](lib.optim.lr_scheduler, optimizer)[0]))
    (official, first), (ours, second) = made
    for _ in range(4):
        official.step()
        first.step()
    ours.load_state_dict(official.state_dict())
    second.load_state_dict(first.state_dict())
    for _ in range(6):
        first.step()
        second.step()
        assert ours.param_groups[0]["lr"] == pytest.approx(official.param_groups[0]["lr"], rel=1e-9)


# Optimizers


def test_state_of_an_optimizer():
    def run(lib, x):
        parameter = lib.nn.Parameter(x.detach().clone())
        found = []
        for name, options in (("SGD", {"momentum": 0.9}), ("Adam", {}), ("RMSprop", {})):
            optimizer = getattr(lib.optim, name)([parameter], lr=0.1, **options)
            for step in range(5):
                parameter.grad = parameter.detach() * 2 + 1
                optimizer.step()
                state = optimizer.state[parameter]
                found += [state[key].clone() for key in sorted(state) if key != "step"]
                if step == 2:
                    optimizer.state.clear()
                if step == 3:
                    for key in set(state) - {"step"}:
                        state[key].mul_(0.5)
            found += [parameter.detach().clone(), len(optimizer.state_dict()["state"])]
        return found

    both(run)


@pytest.mark.parametrize("name", ["RMSprop", "Adagrad", "Adadelta", "Adamax", "NAdam", "RAdam"])
def test_options_without_sense(name):
    for option, value in (("lr", -1.0), ("eps", -1.0), ("weight_decay", -1.0), ("betas", (1.5, 0.9)), ("alpha", -1.0), ("rho", 2.0), ("momentum", -1.0), ("lr_decay", -1.0)):
        errors = []
        for lib in LIBRARIES:
            with pytest.raises((ValueError, TypeError)) as error:
                getattr(lib.optim, name)([lib.ones(1, requires_grad=True)], **{option: value})
            errors.append(error.type)
        assert errors[0] is errors[1]


def test_clipping_changes_the_gradient_itself():
    for lib in LIBRARIES:
        parameter = lib.nn.Parameter(lib.ones(4))
        parameter.grad = lib.ones(4)
        held = parameter.grad
        lib.nn.utils.clip_grad_norm_([parameter], 1.0)
        assert held.tolist() == pytest.approx([0.5] * 4, abs=1e-5)
        lib.nn.utils.clip_grad_value_([parameter], 0.25)
        assert held.tolist() == [0.25] * 4


# Operations


def norms(lib, x):
    x = lib.cat([x.detach(), lib.zeros(2, x.shape[1], dtype=x.dtype)]).requires_grad_()
    F, found = lib.nn.functional, []
    for run in (
        lambda x: x.norm(dim=1), lambda x: lib.linalg.norm(x, dim=1), lambda x: lib.linalg.vector_norm(x, dim=1), lambda x: (x * 0).norm(), F.normalize,
        lambda x: F.pairwise_distance(x, x), lambda x: F.cosine_similarity(x, x.flip(0)),
    ):
        found += lib.autograd.grad(run(x).sum(), x)
    return found


OPERATIONS = {
    "norms": norms, "cross": lambda lib, x: [lib.cross(x[:, :3], x[:, 1:]), x[:, :3].cross(x[:, 1:], dim=1)],
    "einsum": lambda lib, x: [lib.einsum("i,i->", x[0], x[1]), lib.einsum("ij,ij->", x, x), lib.einsum(",i->i", x[0, 0], x[1])],
    "alpha": lambda lib, x: [x.add(x, alpha=2), lib.add(x, 1, alpha=3), x.sub(x, alpha=2), lib.sub(x, x, alpha=0.5)],
    "div": lambda lib, x: [x.div(0.7, rounding_mode="floor"), lib.div(x, 0.7, rounding_mode="trunc"), x.div(x * x + 0.1, rounding_mode="trunc"), lib.div((x * 9).long(), 4, rounding_mode="trunc"), x.div(3)],
    "div_exact": lambda lib, x: [lib.div(lib.tensor([1.0, -1.0, float("inf"), -7.0]), other, rounding_mode="trunc") for other in (0.1, 2.0, 0.0, float("inf"))],
    "div_gradient": lambda lib, x: [lib.autograd.grad((x.div(0.7, rounding_mode=mode) + x).sum(), x)[0] for mode in ("floor", "trunc")] + [lib.autograd.grad(lib.div(x, x * 0, rounding_mode="floor").sum(), x)[0]],
    "init": lambda lib, x: [getattr(lib.nn.init, name)(lib.empty(4, 5), generator=lib.Generator().manual_seed(2)) for name in ("normal_", "uniform_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_")],
    "multinomial": lambda lib, x: lib.multinomial(lib.ones(9), 6, True, generator=lib.Generator().manual_seed(2)),
    "pow": lambda lib, x: [lib.pow(2, x), lib.pow(x, 2), lib.pow(input=x, exponent=2)], "round": lambda lib, x: [x.round(decimals=1), lib.round(x * 100, decimals=-1), x.round()],
    "dtypes": lambda lib, x: [lib.zeros(2, dtype=float), lib.ones(2, dtype=int), lib.tensor([0, 1], dtype=bool), x.to(int), x.to(dtype=float), lib.full((2,), 1, dtype=float), x.type(lib.FloatTensor), x.type(lib.LongTensor)],
    "numpy": lambda lib, x: [lib.tensor([numpy.ones(2), numpy.ones(2)]), lib.tensor([numpy.float64(1.5)]), lib.tensor([numpy.float32(1.5), 2]), lib.tensor([1.5, 2]), lib.tensor([numpy.int64(3)])],
    "generator": lambda lib, x: [make(generator=lib.Generator().manual_seed(3)) for make in (lambda **o: lib.randn(20, **o), lambda **o: lib.rand(3, **o), lambda **o: lib.randint(0, 9, (5,), **o), lambda **o: lib.zeros(17).normal_(**o))],
    "like": lambda lib, x: [lib.randint_like(x, 1), lib.randint_like(x.long(), 1)], "keywords": lambda lib, x: [lib.sqrt(input=x * x), lib.softmax(input=x, dim=1)],
    "hinge": lambda lib, x: [lib.nn.functional.hinge_embedding_loss(x, target, reduction="none") for target in ((x > 0).long(), (x > 0).long() * 2 - 1)],
    "cosine": lambda lib, x: [lib.nn.functional.cosine_embedding_loss(x, x + 1, lib.tensor(target), reduction="none") for target in ([0, 1, 0], [-1, 1, -1])],
    "int_power": lambda lib, x: lib.autograd.grad((lib.arange(1, 5) ** x[0]).sum(), x)[0],
}


@pytest.mark.parametrize("name", OPERATIONS)
def test_operations(name):
    both(lambda lib, x: OPERATIONS[name](lib, leaf(lib, 3, 4)))


def test_weighted_sampler_with_a_generator():
    def draw():
        return list(rustorch.utils.data.WeightedRandomSampler([1.0, 2.0, 3.0], 20, generator=rustorch.Generator().manual_seed(4)))

    assert draw() == draw()


def test_sizes_modes_and_wrong_options():
    for lib in LIBRARIES:
        assert tuple(lib.Tensor(2, 3).shape) == (2, 3) and tuple(lib.Tensor(lib.Size([2, 1])).shape) == (2, 1) and tuple(lib.Tensor().shape) == (0,)
        assert lib.Tensor(data=[2.0]).tolist() == [2.0] and lib.Tensor([2, 3]).tolist() == [2.0, 3.0] and str(lib.Tensor(1).dtype).endswith("float32")
        with lib.inference_mode():
            assert not (lib.ones(1, requires_grad=True) * 2).requires_grad
            for wrap in (lib.inference_mode, lib.inference_mode(), lib.no_grad(), lib.inference_mode(True)):
                assert not wrap(lambda: lib.ones(1, requires_grad=True) * 2)().requires_grad
        assert not lib.inference_mode()(lambda: lib.ones(1, requires_grad=True) * 2)().requires_grad
        with lib.no_grad():
            assert lib.enable_grad()(lambda: lib.ones(1, requires_grad=True) * 2)().requires_grad
        assert tuple(lib.Tensor(numpy.int64(3), 2).shape) == (3, 2)
        with pytest.raises(TypeError):
            lib.Tensor(3, data=[1.0])
        assert lib.nn.init.normal_(lib.empty(3), 0.0, 1.0, lib.Generator().manual_seed(1)).tolist() == lib.randn(3, generator=lib.Generator().manual_seed(1)).tolist()
        with lib.inference_mode(False):
            assert (lib.ones(1, requires_grad=True) * 2).requires_grad

        class Stream(lib.utils.data.IterableDataset):
            def __iter__(self):
                return iter(range(3))

        with pytest.raises(ValueError, match="IterableDataset"):
            lib.utils.data.DataLoader(Stream(), shuffle=True)
        encoder = lib.nn.TransformerEncoder(lib.nn.TransformerEncoderLayer(4, 2, 8), 1)
        with pytest.raises(RuntimeError, match="Need attn_mask"):
            encoder(lib.ones(2, 1, 4), is_causal=True)
        lib.manual_seed(1)
        dropped = lib.nn.Dropout1d(0.5)(lib.ones(8, 5))
        assert {len(set(row)) for row in dropped.tolist()} == {1} and set(dropped.sum(1).tolist()) == {0.0, 10.0}


# Files


def test_files_keep_plain_values_and_shared_memory(tmp_path):
    path = tmp_path / "saved.pt"
    for writer, reader in ((torch, rustorch), (rustorch, torch), (rustorch, rustorch)):
        tied = writer.arange(6.0)
        plain = {"bytes": b"a\x00\xff", "set": {1, 2}, "complex": 1 + 2j, "array": bytearray(b"xy"), "long": 2**70, "none": None}
        writer.save({**plain, "dtype": writer.float32, "device": writer.device("cpu"), "size": writer.Size([2, 3]), "wide": writer.ones(1, 4).expand(3, 4), "a": tied, "b": tied}, path)
        loaded = reader.load(path, weights_only=True)
        assert {key: loaded[key] for key in plain} == plain
        assert loaded["dtype"] == reader.float32 and str(loaded["device"]) == "cpu" and type(loaded["size"]) is reader.Size and tuple(loaded["size"]) == (2, 3) and loaded["wide"].tolist() == [[1.0] * 4] * 3
        loaded["a"][0] = 9.0
        assert loaded["b"][0].item() == 9.0
    large = {"bytes": bytes(17_000_000), "array": bytearray(9_000_000)}
    rustorch.save(large, path)
    assert rustorch.load(path) == large
    rustorch.save({"nothing": b""}, path)
    assert rustorch.load(path) == {"nothing": b""}  # PyTorch refuses its own file here.
    for value in (len, slice(1), rustorch.nn.Linear, numpy.float64(1)):
        with pytest.raises(TypeError, match="cannot save"):
            rustorch.save({"a": value}, path)


def test_files_that_need_much_more_than_their_size():
    text = b"\x80\x02]."
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as made:
        made.writestr("archive/data.pkl", text)
        made.writestr("archive/byteorder", bytes(2**25), zipfile.ZIP_DEFLATED)
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="compressed"):
            rustorch.load(file)
        assert tracemalloc.get_traced_memory()[1] < 2**20
    finally:
        tracemalloc.stop()
    # Two entries at the same place, the second one inside of the data of the first.
    inner = struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, 33, zlib.crc32(text), len(text), len(text), 16, 0) + b"archive/data.pkl" + text
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as made:
        made.writestr("archive/data/0", inner)
        entry = zipfile.ZipInfo("archive/data.pkl")
        entry.CRC, entry.file_size, entry.compress_size, entry.header_offset = zlib.crc32(text), len(text), len(text), 30 + 14
        made.filelist.append(entry)
        # A second name for the large entry, so that the sizes add up to more than the file.
        again = zipfile.ZipInfo("archive/data/0")
        again.CRC, again.file_size, again.compress_size, again.header_offset = zlib.crc32(inner), len(inner), len(inner), 0
        made.filelist.append(again)
    with pytest.raises(RuntimeError, match="overlap"):
        rustorch.load(file)


def test_deep_tuples_do_not_crash():
    def nested(depth, start, end):
        return archive(b"\x80\x04" + start + b")" + b"\x85" * (depth - 1) + end)

    key = rustorch.load(nested(100, b"}", b"Ns."))
    assert list(key.values()) == [None]
    for start, end in ((b"}", b"Ns."), (b"\x8f(", b"\x90."), (b"", b".")):
        for depth in (101, 1_000_000):
            with pytest.raises(pickle.UnpicklingError, match="100 tuples"):
                rustorch.load(nested(depth, start, end))
    # Also with two and three elements, any number of them, and a tuple from the memo.
    for wrap in (b"N\x86", b"NN\x87", b"q\x000(Nh\x00Nt"):
        with pytest.raises(pickle.UnpicklingError, match="100 tuples"):
            rustorch.load(archive(b"\x80\x02)" + wrap * 100 + b"."))
    with pytest.raises(pickle.UnpicklingError, match="whole numbers"):
        rustorch.load(archive(b"\x80\x02" + b"ctorch\nSize\n" * 200 + b")" + b"\x85\x85R" * 200 + b"."))


def test_files_cannot_repeat_work_forever():
    """Each file is small, and took minutes or hundreds of megabytes before."""
    start, forever = b"\x80\x04", b")" + b"2\x86" * 99  # A tuple with the same tuple twice, 99 times.
    number = lambda value: b"J" + struct.pack("<i", value)
    size = 4000
    storage = b"(X\x07\x00\x00\x00storagectorch\nFloatStorage\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpu" + number(size) + b"tQ"
    view = lambda shape: b"ctorch._utils\n_rebuild_tensor_v2\n(" + storage + b"K\x00" + shape + b"K\x01K\x01\x86\x89NtR"
    column, row = view(number(size) + b"K\x01\x86"), view(b"K\x01" + number(size) + b"\x86")
    entries = b"(" + b"".join(number(key) + b"N" for key in range(100_000)) + b"u"
    large = b"\x8b" + struct.pack("<i", 400_000) + b"\x01" * 400_000
    bad = {
        "a key": b"}" + forever + b"Ns.", "equal keys": b"}(" + forever + b"N" + forever + b"Nu.", "DICT": b"(" + forever + b"Nd.",
        "a set": b"\x8f(" + forever + b"\x90.", "OrderedDict": b"ccollections\nOrderedDict\n](" + b"]" + forever + b"aNae\x85R.",
        "a wide key": b"}(" + b"N" * 200_000 + b"tq\x00Ns" + b"h\x00Ns" * 100_000 + b".",
        "a large number": b"}" + large + b"q\x00Ns" + b"h\x00Ns" * 100_000 + b".",
        "a long shape": b"(" + storage + b"q\x02(" + b"K\x01" * 10_000 + b"tq\x03ctorch._utils\n_rebuild_tensor_v2\nq\x04(h\x02K\x00h\x03h\x03\x89Ntq\x050" + b"h\x04h\x05R" * 2000 + b"t.",
        "ADDITEMS": column + b"(" + row + b"\x90.", "SETITEM": column + b"K\x00Ns.", "SETITEMS": column + b"(K\x00Nu.",
        "APPEND": column + b"Na.", "APPENDS": column + b"(Ne.",
        "BUILD": b"(}" + entries + b"q\x01ccollections\nOrderedDict\nq\x02" + b"h\x02)Rh\x01b" * 60 + b"t.",
        "Counter": b"(}" + entries + b"\x85q\x01ccollections\nCounter\nq\x02" + b"h\x02h\x01R" * 60 + b"t.",
    }
    # All of these have the hash 0, so that a dict or a set would compare each with all others.
    equal = [b"\x8a\x0a" + (key * (2**61 - 1)).to_bytes(10, "little") for key in range(1, 20_000)]
    wide = b"(" + b"N" * 200_000 + b"t"
    bad.update({
        "equal hashes in a dict": b"}(" + b"N".join(equal) + b"Nu.", "in a set": b"\x8f(" + b"".join(equal) + b"\x90.",
        "in set()": b"c__builtin__\nset\n](" + b"".join(equal) + b"e\x85R.", "in tuples": b"}(" + b"\x85N".join(equal) + b"\x85Nu.",
        "in the memo": b"]" + b"".join(b"p%d\n" % (key * (2**61 - 1)) for key in range(1, 20_000)) + b".",
        "BUILD compares": b"(ccollections\nOrderedDict\n)R}" + wide + b"Nsb}" + wide + b"Nsq\x010" + b"h\x01b" * 40_000 + b"t.",
        "many sets": b"(" + b"\x8f" * 1_000_000 + b"t.", "many dicts": b"(ccollections\nOrderedDict\nq\x010" + b"h\x01)R" * 300_000 + b"t.",
    })
    shape = b"(" + large + b"q\x01" + b"h\x01" * 100 + b"t("  # Multiplied, these numbers have 40 MB.
    bad["a huge shape"] = b"ctorch._utils\n_rebuild_tensor_v2\n(" + storage + b"K\x00" + shape + b"K\x00" * 101 + b"t\x89NtR."
    for name, data in bad.items():
        with pytest.raises((pickle.UnpicklingError, RuntimeError, KeyError), match="huge ones|too much memory|cannot change|unexpected|same hash|^112$"):
            rustorch.load(archive(start + data, bytes(4 * size)))
            pytest.fail(name)
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as made:
        made.writestr("archive/data.pkl", b"\x80\x02].")
        made.getinfo("archive/data.pkl").compress_size = 200_000_000
    with pytest.raises(RuntimeError, match="compressed"):
        rustorch.load(file)


def test_large_honest_files(tmp_path):
    path = tmp_path / "saved.pt"
    pairs = tuple((index, str(index)) for index in range(100_000))
    value = {
        "pairs": pairs, "by pair": dict.fromkeys(pairs, 1), "words": Counter({str(index): index for index in range(200_000)}),
        "set": set(range(200_000)), "number": 3**100_000, "large keys": {2**64 + key: key for key in range(1000)},
        "places": {(x, y, z, w): 1 for x in range(-3, 3) for y in range(-3, 3) for z in range(-3, 3) for w in range(-3, 3)},
        "small": [[key] for key in range(100_000)], "floats": {key / 7: key for key in range(10_000)}, "tensors": [[1.0, 2.0]] * 3,
    }
    for writer in (torch, rustorch):
        writer.save({**value, "tensors": [writer.tensor(row) for row in value["tensors"]]}, path)
        loaded = rustorch.load(path)
        loaded["tensors"] = [tensor.tolist() for tensor in loaded["tensors"]]
        assert loaded == value


def archive(data, storage=b"", compression=zipfile.ZIP_STORED):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w", compression) as made:
        made.writestr("archive/data.pkl", data)
        made.writestr("archive/data/0", storage)
    file.seek(0)
    return file


def test_bad_files_change_nothing_and_use_little_memory():
    text = b"X\x05\x00\x00\x00numel"
    bad = {
        "a class": b"\x80\x02ctorch\nSize\nN}" + text + b"ccollections\nOrderedDict\ns\x86b.", "a device": b"\x80\x02ctorch\ndevice\n}" + text + b"K\x01sb.",
        "a big array": b"\x80\x02cbuiltins\nbytearray\nJ\xff\xff\xff\x7f\x85R.", "eval": b"\x80\x02cbuiltins\neval\nX\x01\x00\x00\x001\x85R.", "reserved bytes": b"\x80\x05\x96\x00\x00\x00\x00\x10\x00\x00\x00.",
    }
    for data in bad.values():
        with pytest.raises((pickle.UnpicklingError, KeyError)):
            rustorch.load(archive(data))
    def nested(start, end):
        return b"\x80\x02" + start + b"X\x01\x00\x00\x00a" + b"q\x000h\x00h\x00\x86" * 12 + end

    text = b"X\x20\x4e\x00\x00" + b"a" * 20000 + b"q\x01"
    encode, array = b"c_codecs\nencode\n", b"cbuiltins\nbytearray\n"
    many = b"\x80\x02" + encode + b"q\x02(" + text + b"X\x06\x00\x00\x00latin1q\x030" + b"h\x02h\x01h\x03\x86R" * 1000 + b"t."
    large = [
        nested(b"ctorch\ndevice\n", b"\x85R."), nested(encode + b"X\x01\x00\x00\x00a", b"\x86R."), many,
        b"\x80\x02" + array + b"(" + text + b"h\x01" * 1000 + b"tR.",
    ]
    for data in large:
        tracemalloc.start()
        try:
            with pytest.raises((pickle.UnpicklingError, RuntimeError)):
                rustorch.load(archive(data))
            assert tracemalloc.get_traced_memory()[1] < 2**25
        finally:
            tracemalloc.stop()
    assert rustorch.Size([2, 3]).numel() == 6
    assert rustorch.load(archive(b"\x80\x02]r\xff\xff\xff\x7f.")) == []  # A large place in the memo.
    with pytest.raises(RuntimeError, match="compressed"):
        rustorch.load(archive(b"\x80\x02].", bytes(1000), zipfile.ZIP_DEFLATED))
