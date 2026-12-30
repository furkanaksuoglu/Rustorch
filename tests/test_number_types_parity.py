"""The number types beside float32, float64, int64 and bool, compared with the official PyTorch."""

import io
import itertools
import json
import operator

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
SMALL = ("uint8", "int8", "int16", "int32")
HALVES = ("float16", "bfloat16")
UNSIGNED = ("uint16", "uint32", "uint64")
ALL = ("bool", *SMALL, "int64", *UNSIGNED, *HALVES, "float32", "float64")
STEP = {"float16": 2**-10, "bfloat16": 2**-7}


def described(value):
    """A result that is the same for both libraries if it is right."""
    if isinstance(value, (tuple, list)):
        return [described(item) for item in value]
    if isinstance(value, (torch.Tensor, rustorch.Tensor)):
        return str(value.dtype).split(".")[-1], tuple(value.shape), str(value.tolist())
    return str(value).replace("rustorch.", "").replace("torch.", "")


def agree(run, *options):
    """Runs the same code with both libraries. Either both fail, or the results are equal."""
    results = []
    for lib in LIBRARIES:
        try:
            results.append(described(run(lib, *options)))
        except (RuntimeError, TypeError, ValueError, IndexError, OverflowError, NotImplementedError) as error:
            results.append(("error", str(error) if lib is None else ""))
    assert results[0] == results[1], options
    return results[0]


def near(run, dtype, steps=2):
    """The same for float results that may differ by a few steps of their precision."""
    want, got = (run(lib).detach() for lib in LIBRARIES)
    assert str(want.dtype) == "torch." + str(got.dtype) == "torch." + dtype and want.shape == got.shape
    want, got = numpy.array(want.tolist()), numpy.array(got.tolist())
    numpy.testing.assert_allclose(got, want, rtol=steps * STEP.get(dtype, 1e-6), atol=steps * STEP.get(dtype, 1e-6))


def test_every_dtype_knows_itself():
    for name in ALL:
        def facts(lib, name):
            dtype = getattr(lib, name)
            return [dtype, dtype.is_floating_point, dtype.is_signed, dtype.is_complex, dtype.itemsize, lib.zeros(1, dtype=dtype).element_size(), lib.ones(2, dtype=dtype)]

        assert agree(facts, name)[0] == name
    for name in SMALL + ("int64",) + UNSIGNED:
        agree(lambda lib, name: [getattr(lib.iinfo(getattr(lib, name)), key) for key in ("min", "max", "bits", "dtype")], name)
    for name in HALVES + ("float32", "float64"):
        agree(lambda lib, name: [getattr(lib.finfo(getattr(lib, name)), key) for key in ("min", "max", "eps", "tiny", "smallest_normal", "resolution", "bits", "dtype")], name)
    for short in ("byte", "char", "short", "int", "long", "half", "bfloat16", "float", "double", "bool"):
        agree(lambda lib, short: getattr(lib.tensor([0.0, 1.0, 3.0]), short)(), short)


def test_promotion():
    for first, second in itertools.product(ALL, ALL):
        agree(lambda lib, first, second: lib.promote_types(getattr(lib, first), getattr(lib, second)), first, second)
        agree(lambda lib, first, second: lib.can_cast(getattr(lib, first), getattr(lib, second)), first, second)
        # A tensor without dimensions only counts if its kind is higher.
        for shapes in (((2,), (2,)), ((2,), ())):
            agree(lambda lib, first, second, shapes: lib.ones(shapes[0], dtype=getattr(lib, first)) * lib.ones(shapes[1], dtype=getattr(lib, second)), first, second, shapes)
    for name in ALL:
        for number in (True, 2, 2.5):
            agree(lambda lib, name, number: lib.ones(2, dtype=getattr(lib, name)) * number, name, number)


@pytest.mark.parametrize("name", SMALL + UNSIGNED)
def test_whole_numbers(name):
    low = 0 if name.startswith("u") else -7
    operators = (operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.mod, operator.eq, operator.ne, operator.lt,
                 operator.ge, operator.and_, operator.or_, operator.xor)
    for operation in operators:
        agree(lambda lib, operation: operation(lib.tensor([low, 1, 100, 13], dtype=getattr(lib, name)), lib.tensor([3, 1, 100, 5], dtype=getattr(lib, name))), operation)
        agree(lambda lib, operation: operation(lib.tensor([low, 1, 100, 13], dtype=getattr(lib, name)), 3), operation)
    for method in ("sum", "prod", "max", "min", "argmax", "abs", "neg", "sqrt", "sign", "sort", "unique", "mean", "any", "all", "t", "cumsum", "bitwise_not", "square"):
        options = (0,) if method == "cumsum" else ()
        agree(lambda lib, method: getattr(lib.tensor([low, 1, 100, 13], dtype=getattr(lib, name)), method)(*options), method)
    agree(lambda lib: lib.cat([lib.ones(2, dtype=getattr(lib, name)), lib.zeros(1, dtype=getattr(lib, name))]))
    if name in SMALL:
        agree(lambda lib: lib.arange(3, 9, 2, dtype=getattr(lib, name)))
    agree(lambda lib: lib.tensor([[1, 2], [3, 4]], dtype=getattr(lib, name)) @ lib.tensor([[5, 6], [7, 8]], dtype=getattr(lib, name)))


def test_too_large_numbers():
    for name, limit in (("uint8", 255), ("int8", 127), ("int16", 32767), ("int32", 2**31 - 1)):
        # The arithmetic goes around, but a constant that does not fit is an error.
        for run in (
            lambda lib, dtype: lib.tensor([limit, 1], dtype=dtype) + 1,
            lambda lib, dtype: lib.tensor([limit, 3], dtype=dtype) * lib.tensor([2, 3], dtype=dtype),
            lambda lib, dtype: -lib.tensor([1, limit], dtype=dtype),
            lambda lib, dtype: lib.tensor([limit, limit], dtype=dtype).sum(),
            lambda lib, dtype: lib.tensor([limit + 1], dtype=dtype),
            lambda lib, dtype: lib.full((1,), limit + 1, dtype=dtype),
            lambda lib, dtype: lib.zeros(2, dtype=dtype).fill_(limit + 1),
            lambda lib, dtype: lib.tensor([limit + 3]).to(dtype),
        ):
            agree(lambda lib, name: run(lib, getattr(lib, name)), name)
        # In comparisons PyTorch cuts the number to the dtype, so that 44 == 300 for uint8. Here it stays 300.
        small = rustorch.tensor([1, 44], dtype=getattr(rustorch, name))
        assert (small == limit + 45).tolist() == [False, False] and (small < limit + 45).tolist() == [True, True]
    agree(lambda lib: lib.tensor([-1, 2], dtype=lib.uint8))
    agree(lambda lib: lib.tensor([-1], dtype=lib.uint64))
    # PyTorch can only make this one from a NumPy array.
    assert rustorch.tensor([2**64 - 1], dtype=rustorch.uint64).tolist() == [2**64 - 1]
    for name in HALVES:
        agree(lambda lib, name: lib.tensor([1e10, 1.0], dtype=getattr(lib, name)), name)
        agree(lambda lib, name: lib.tensor([1e39, 1.0], dtype=lib.float64).to(getattr(lib, name)).isinf(), name)


def test_nothing_rounds_or_goes_around_too_early():
    for name in SMALL + HALVES:
        for operation in (operator.floordiv, operator.mod, operator.add, operator.truediv):
            # Without dimensions, the dtype of the tensor still wins.
            agree(lambda lib, name, operation: operation(lib.tensor(7, dtype=getattr(lib, name)), 3), name, operation)
    agree(lambda lib: lib.isclose(lib.tensor([-128, 5], dtype=lib.int8), lib.tensor([127, 5], dtype=lib.int8), atol=5))
    for name in ("addcmul", "addcdiv"):
        def mixed(lib, name):
            tensors = lib.tensor([200, 3], dtype=lib.uint8), lib.tensor([1.7, 0.3], dtype=lib.bfloat16), lib.tensor([0.9, 2.1])
            return getattr(lib, name)(*tensors, value=3.14)

        near(lambda lib: mixed(lib, name), "float32")


@pytest.mark.parametrize("name", HALVES)
def test_halves(name):
    values, others = [0.1, -2.7, 33.3, 1e-3], [1.7, 0.3, -5.5, 2.0]

    def pair(lib):
        return lib.tensor(values, dtype=getattr(lib, name)), lib.tensor(others, dtype=getattr(lib, name))

    # One operation computes in float32 and rounds once, so that these are exactly equal.
    dtype = getattr(rustorch, name)
    x = pair(rustorch)[0]
    for operation in (operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.mod, operator.lt, operator.eq):
        agree(lambda lib, operation: operation(*pair(lib)), operation)
        # Multiplication and division use a plain number as it is, the others round it first.
        exact = operation in (operator.mul, operator.truediv, operator.floordiv)
        want = operation(x.float(), 0.1 if exact else rustorch.tensor(0.1, dtype=dtype).item())
        assert operation(x, 0.1).tolist() == (want if want.dtype == "bool" else want.to(dtype)).tolist()
    agree(lambda lib: lib.nextafter(*pair(lib)))
    near(lambda lib: lib.linspace(4.3, -3, 50, dtype=getattr(lib, name)), name)
    near(lambda lib: lib.tensor([1000.5, 0.25], dtype=getattr(lib, name)).round(decimals=1), name)
    near(lambda lib: lib.ldexp(lib.tensor([1.5, 2.5], dtype=getattr(lib, name)), lib.tensor([1, 2])), name)

    def with_out(lib):
        out = lib.zeros(2, dtype=getattr(lib, name))
        lib.nn.functional.normalize(lib.tensor([3.0, 4.0], dtype=getattr(lib, name)), dim=0, out=out)
        return out

    near(with_out, name)
    for run in (
        lambda x, y: x.exp(), lambda x, y: x.sigmoid(), lambda x, y: x.sum(), lambda x, y: x.mean(), lambda x, y: x.var(), lambda x, y: x.norm(),
        lambda x, y: x.softmax(0), lambda x, y: x.cumsum(0), lambda x, y: x @ y, lambda x, y: x.outer(y), lambda x, y: x.logsumexp(0), lambda x, y: x.clamp(-1, 1),
    ):
        near(lambda lib: run(*pair(lib)), name)


@pytest.mark.parametrize("name", HALVES)
def test_random_numbers_of_halves(name):
    for run in (
        lambda lib, dtype: lib.rand(40, dtype=dtype), lambda lib, dtype: lib.randn(40, dtype=dtype), lambda lib, dtype: lib.randn(7, dtype=dtype),
        lambda lib, dtype: lib.zeros(33, dtype=dtype).uniform_(-2.3, 5.1), lambda lib, dtype: lib.zeros(33, dtype=dtype).normal_(1.3, 3.1),
        lambda lib, dtype: lib.zeros(9, dtype=dtype).normal_(1.3, 3.1), lambda lib, dtype: lib.nn.functional.dropout(lib.ones(40, dtype=dtype), 0.3),
        lambda lib, dtype: lib.nn.Linear(5, 4, dtype=dtype).weight.detach(),
    ):
        def seeded(lib):
            lib.manual_seed(3)
            return run(lib, getattr(lib, name))

        near(seeded, name)  # The logarithm and the cosine are not the same on all systems.
    # Random numbers of the type itself would be too coarse for this.
    rustorch.manual_seed(0)
    share = rustorch.bernoulli(rustorch.full((100_000,), 0.001, dtype=getattr(rustorch, name))).float().mean().item()
    assert 0.0005 < share < 0.0015


def test_random_whole_numbers():
    for name in SMALL:
        def draw(lib, name):
            lib.manual_seed(5)
            dtype = getattr(lib, name)
            return [lib.randint(0, 100, (20,), dtype=dtype), lib.randperm(20, dtype=dtype), lib.zeros(20, dtype=dtype).random_(3, 90)]

        assert agree(draw, name)[0] != "error"
    for name in SMALL + ("int64",):
        agree(lambda lib, name: (lib.manual_seed(3), lib.zeros(6, dtype=getattr(lib, name)).random_())[1], name)
    agree(lambda lib: lib.randint(0, 300, (2,), dtype=lib.uint8))
    agree(lambda lib: lib.randperm(300, dtype=lib.uint8))


def test_positions():
    for name in ALL:
        for run in (
            lambda lib, index: lib.arange(5.0)[index],
            lambda lib, index: lib.arange(5.0).gather(0, index),
            lambda lib, index: lib.arange(5.0).index_select(0, index),
            lambda lib, index: lib.arange(5.0).take(index),
            lambda lib, index: lib.zeros(5).scatter(0, index, 1.0),
            lambda lib, index: lib.zeros(5).scatter_add(0, index, lib.ones(5)),
            lambda lib, index: lib.zeros(5).index_fill(0, index, 1.0),
            lambda lib, index: lib.zeros(5).index_copy(0, index, lib.ones(5)),
            lambda lib, index: lib.zeros(5).put(index, lib.ones(5)),
            lambda lib, index: lib.arange(5.0).take_along_dim(index, 0),
            lambda lib, index: lib.nn.functional.one_hot(index, 2),
            lambda lib, index: lib.nn.functional.cross_entropy(lib.zeros(5, 2), index),
            lambda lib, index: lib.nn.functional.nll_loss(lib.ones(5, 2), index),
            lambda lib, index: lib.arange(5.0).repeat_interleave(index),
            lambda lib, index: lib.bincount(index),
            lambda lib, index: lib.zeros(5).index_add(0, index, lib.ones(5)),
            lambda lib, index: lib.nn.functional.embedding(index, lib.arange(10.0).reshape(5, 2)),
            lambda lib, index: lib.where(index, 1.0, 2.0),
        ):
            # As a mask, uint8 warns in PyTorch, because it is old.
            agree(lambda lib, name: run(lib, lib.tensor([1, 0, 1, 1, 0], dtype=getattr(lib, name))), name)
    agree(lambda lib: lib.gather(lib.arange(5.0), 0, lib.zeros(2, 0, dtype=lib.uint8)))


def test_uint8_images():
    image = numpy.random.default_rng(0).integers(0, 256, (2, 3, 9, 7), dtype="uint8")
    for mode in ("nearest", "nearest-exact", "bilinear", "bicubic", "area"):
        for options in ({"size": (5, 11)}, {"scale_factor": 1.7}, {"size": (20, 3), "antialias": True}, {"size": (4, 4), "align_corners": True}):
            if ("antialias" in options or "align_corners" in options) and not mode.startswith("bi"):
                continue
            if mode == "area":
                assert agree(lambda lib, options: lib.nn.functional.interpolate(lib.from_numpy(image), mode="area", **options), options)[0] == "error"
                continue
            want, got = (lib.nn.functional.interpolate(lib.from_numpy(image), mode=mode, **options).to(lib.int64) for lib in LIBRARIES)
            # PyTorch has other code for other processors, so that a color may differ by 1.
            assert abs(want.numpy() - got.numpy()).max() <= (0 if "nearest" in mode else 1)


def test_default_dtype():
    def results(lib, name):
        lib.set_default_dtype(getattr(lib, name))
        try:
            made = [lib.get_default_dtype(), lib.tensor([1.5]), lib.zeros(1), lib.ones(1), lib.full((1,), 2.0), lib.eye(1), lib.arange(0.0, 2.0), lib.linspace(0, 1, 3)]
            computed = [lib.tensor([1, 2]) / 2, lib.tensor([4]).sqrt(), lib.tensor([1]) + 0.5, lib.hann_window(1), lib.tensor([1.5]).numpy().dtype if name != "bfloat16" else ""]
            return made + computed + [lib.rand(1).dtype, lib.nn.Linear(1, 1).weight.dtype, lib.nn.BatchNorm1d(1).running_mean.dtype]
        finally:
            lib.set_default_dtype(lib.float32)

    for name in HALVES + ("float32", "float64"):
        assert agree(results, name)[0] == name
    # The counters of the optimizers can count further than these dtypes.
    rustorch.set_default_dtype(rustorch.bfloat16)
    try:
        parameter = rustorch.nn.Parameter(rustorch.ones(1))
        optimizer = rustorch.optim.NAdam([parameter])
        for _ in range(300):
            parameter.grad = rustorch.ones(1)
            optimizer.step()
        assert int(optimizer.state[parameter]["step"]) == 300
    finally:
        rustorch.set_default_dtype(rustorch.float32)
    for wrong in ("int32", "bool"):
        assert agree(results, wrong)[0] == "error"
    assert rustorch.get_default_dtype() == rustorch.float32


@pytest.mark.parametrize("name", ALL)
def test_numpy_and_files(name, tmp_path):
    values = [[0, 1, 1], [1, 0, 1]] if name == "bool" else [[0, 1, 100], [7, 5, 2]]
    ours, theirs = (lib.tensor(values, dtype=getattr(lib, name)) for lib in reversed(LIBRARIES))
    if name == "bfloat16":
        for tensor in (ours, theirs):
            with pytest.raises(TypeError, match="(?i)bfloat16"):
                tensor.numpy()
    else:
        assert ours.numpy().dtype == theirs.numpy().dtype == numpy.dtype(name) and (ours.t().numpy() == theirs.t().numpy()).all()
        assert described(rustorch.from_numpy(theirs.numpy())) == described(theirs)
    # Each library reads the files of the other one.
    path = tmp_path / "x.pt"
    torch.save({"a": theirs, "b": theirs.t()}, path)
    assert [described(item) for item in rustorch.load(path).values()] == [described(theirs), described(theirs.t())]
    rustorch.save({"a": ours, "b": ours.t()}, path)
    assert [described(item) for item in torch.load(path, weights_only=True).values()] == [described(theirs), described(theirs.t())]
    memory = io.BytesIO()
    rustorch.save(ours, memory)
    memory.seek(0)
    assert described(rustorch.load(memory)) == described(theirs)


def test_safetensors_of_all_dtypes(tmp_path):
    from rustorch.safetensors import load_file, save_file

    codes = ("BOOL", "U8", "I8", "I16", "I32", "I64", "U16", "U32", "U64", "F16", "BF16", "F32", "F64")
    tensors = {name: rustorch.tensor([[0, 1], [1, 1]], dtype=getattr(rustorch, name)) for name in ALL}
    save_file(tensors, tmp_path / "x")
    content = (tmp_path / "x").read_bytes()
    start = 8 + int.from_bytes(content[:8], "little")
    header = json.loads(content[8:start])
    for name, code in zip(ALL, codes):
        first, last = header[name]["data_offsets"]
        same = torch.tensor([[0, 1], [1, 1]], dtype=getattr(torch, name)).flatten().view(torch.uint8).numpy().tobytes()
        assert header[name]["dtype"] == code and content[start + first : start + last] == same
    assert {name: described(tensor) for name, tensor in load_file(tmp_path / "x").items()} == {name: described(tensor) for name, tensor in tensors.items()}


@pytest.mark.parametrize("name", HALVES)
def test_training_in_half_precision(name):
    generator = numpy.random.default_rng(1)
    images, labels = generator.standard_normal((8, 2, 8, 8)).astype("float32"), generator.integers(0, 3, 8)
    outputs = []
    for lib in LIBRARIES:
        nn = lib.nn
        lib.manual_seed(0)
        model = nn.Sequential(
            nn.Conv2d(2, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(36, 8), nn.LayerNorm(8), nn.GELU(), nn.Linear(8, 3)
        )
        model = model.to(getattr(lib, name))
        optimizer, losses = lib.optim.AdamW(model.parameters(), lr=0.01, eps=1e-3), []
        for _ in range(4):
            loss = nn.functional.cross_entropy(model(lib.from_numpy(images).to(getattr(lib, name))), lib.from_numpy(labels))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert {str(parameter.grad.dtype).split(".")[-1] for parameter in model.parameters()} == {name}
        outputs.append(losses)
    numpy.testing.assert_allclose(outputs[1], outputs[0], atol=12 * STEP[name])
    assert outputs[1][-1] < outputs[1][0]


def test_dtypes_of_nested_numbers():
    for numbers in (
        [numpy.uint8(3), numpy.int8(4)], [numpy.float16(1.5)], [numpy.uint8(3), 2], [numpy.uint8(3), 2.5], [True, numpy.uint8(2)], [True, 2],
        [numpy.float64(1), 1], [numpy.zeros(2, "int16"), numpy.ones(2, "int16")], [numpy.bool_(True), False], [], [1, 2.5], [[True], [False]],
    ):
        agree(lambda lib: lib.tensor(numbers))
    agree(lambda lib: lib.tensor([lib.tensor(1, dtype=lib.int8), lib.tensor(2, dtype=lib.int8)]))
    agree(lambda lib: lib.linspace(-3, 3, 4, dtype=lib.uint8))
    for name in SMALL + ("bool",):
        for equation in ("ij->i", "ij->", "ii->", "ij,k->k", "ij,j->j", "i,j->ij"):
            shapes = [(2,) * len(labels) for labels in equation.split("->")[0].split(",")]
            agree(lambda lib, name, equation: lib.einsum(equation, *(lib.full(shape, 100, dtype=getattr(lib, name)) for shape in shapes)), name, equation)
    for name in UNSIGNED:
        agree(lambda lib, name: lib.tensor([1, 2], dtype=getattr(lib, name)).trunc(), name)
    assert agree(lambda lib: lib.repeat_interleave(lib.tensor([1, 2], dtype=lib.int32)))[0] == "int32"


def test_places_on_the_border_have_no_gradient():
    for padding in ("border", "reflection"):
        def slopes(lib, padding):
            image = lib.arange(16.0).reshape(1, 1, 4, 4) ** 2
            grid = lib.tensor([[[[-1.0, 0.25], [1.0, 1.0], [0.5, -1.0]]]], requires_grad=True)
            lib.nn.functional.grid_sample(image, grid, padding_mode=padding, align_corners=True).sum().backward()
            return grid.grad

        near(lambda lib: slopes(lib, padding), "float32")


def test_mixed_dtypes_are_errors():
    for run in (
        lambda lib: lib.ones(2, 2, dtype=lib.float16) @ lib.ones(2, 2),
        lambda lib: lib.nn.functional.linear(lib.ones(2, 2, dtype=lib.bfloat16), lib.ones(2, 2)),
        lambda lib: lib.nn.functional.prelu(lib.ones(2, dtype=lib.float16), lib.ones(1)),
        lambda lib: lib.nn.functional.conv2d(lib.ones(1, 1, 3, 3, dtype=lib.float16), lib.ones(1, 1, 2, 2)),
    ):
        assert agree(run)[0] == "error"


@pytest.mark.parametrize("name", HALVES)
def test_norms_of_many_numbers(name):
    """The sum of the squares does not fit into `float16`, but the norm does."""
    for value in (200.0, 1e-4):
        norms = []
        for lib in LIBRARIES:
            x = lib.full((100, 100), value, dtype=getattr(lib, name))
            norms.append([norm.item() for norm in (x.norm(), x.norm(3), lib.linalg.norm(x), lib.linalg.vector_norm(x), lib.linalg.matrix_norm(x), lib.dist(x, x * 0))])
        assert norms[1] == pytest.approx(norms[0], rel=2 * STEP[name])
