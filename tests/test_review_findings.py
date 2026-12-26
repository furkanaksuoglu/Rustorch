"""Mistakes that reviews found in the everyday names, compared with official PyTorch 2.9.1."""

import copy
import io
import pickle
import zipfile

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


def test_sizes_modes_and_wrong_options():
    for lib in LIBRARIES:
        assert tuple(lib.Tensor(2, 3).shape) == (2, 3) and tuple(lib.Tensor(lib.Size([2, 1])).shape) == (2, 1) and tuple(lib.Tensor().shape) == (0,)
        assert lib.Tensor([2, 3]).tolist() == [2.0, 3.0] and str(lib.Tensor(1).dtype).endswith("float32")
        with lib.inference_mode():
            assert not (lib.ones(1, requires_grad=True) * 2).requires_grad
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
        writer.save({**plain, "dtype": writer.float32, "device": writer.device("cpu"), "wide": writer.ones(1, 4).expand(3, 4), "a": tied, "b": tied}, path)
        loaded = reader.load(path, weights_only=True)
        assert {key: loaded[key] for key in plain} == plain
        assert loaded["dtype"] == reader.float32 and str(loaded["device"]) == "cpu" and loaded["wide"].tolist() == [[1.0] * 4] * 3
        loaded["a"][0] = 9.0
        assert loaded["b"][0].item() == 9.0
    for value in (len, slice(1), rustorch.nn.Linear, numpy.float64(1)):
        with pytest.raises(TypeError, match="cannot save"):
            rustorch.save({"a": value}, path)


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
    assert rustorch.Size([2, 3]).numel() == 6
    assert rustorch.load(archive(b"\x80\x02]r\xff\xff\xff\x7f.")) == []  # A large place in the memo.
    with pytest.raises(RuntimeError, match="compressed"):
        rustorch.load(archive(b"\x80\x02].", bytes(1000), zipfile.ZIP_DEFLATED))
