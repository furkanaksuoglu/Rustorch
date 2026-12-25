"""Official PyTorch 2.9.1 comparisons for argmax, argmin, randint and multinomial."""

import pytest
import rustorch
import rustorch.nn
import torch
from test_autograd_parity import make
from test_dropout_parity import SAME_GENERATOR
from test_index_assign_parity import compare
from test_nn_parity import dtype_of

INF, NAN = float("inf"), float("nan")
# The data, shape, dtype and arguments; "!" marks an error.
POSITIONS = {
    "all": ([1, 5, 3, 5], (2, 2), "float32", {}), "dim": ([1, 5, 3, 5, 0, 5], (2, 3), "float32", {"dim": 1}),
    "first_dim": ([1, 5, 3, 5, 0, 3], (2, 3), "float64", {"dim": 0}), "middle": (list(range(24)), (2, 3, 4), "int64", {"dim": 1}),
    "negative": ([1, 5, 3, 5], (2, 2), "int64", {"dim": -1, "keepdim": True}), "keepdim": ([1, 2, 3, 4], (2, 2), "int64", {"keepdim": True}),
    "nan": ([1, NAN, 9, NAN, INF, -INF], (2, 3), "float32", {"dim": 1}), "nan_all": ([1, 9, NAN, NAN], (4,), "float64", {}),
    "long": ([(i * 37) % 50 for i in range(300)], (3, 100), "float32", {"dim": 1}), "long_all": ([(i * 37) % 50 for i in range(200)], (200,), "float64", {}),
    "long_nan": ([NAN if i in (70, 90, 250) else (i * 37) % 50 for i in range(300)], (3, 100), "float32", {"dim": 1}),
    "zeros": ([0.0, -0.0, 0.0], (3,), "float32", {}), "zero_dim": ([3], (), "float32", {}), "zero_dim_dim": ([3], (), "int64", {"dim": -1, "keepdim": True}),
    "no_rows": ([], (0, 3), "float32", {"dim": 1}), "nothing!": ([], (0,), "float32", {}), "empty_dim!": ([], (0, 3), "float32", {"dim": 0}),
    "bool!": ([True, False], (2,), "bool", {}), "range!": ([1, 2], (2,), "float32", {"dim": 1}), "dims!": ([1, 2], (2,), "float32", {"dim": (0,)}),
    "bool_dim!": ([1, 2], (2,), "float32", {"dim": True}),
}


@pytest.mark.parametrize("function", ["argmax", "argmin"])
@pytest.mark.parametrize("name", POSITIONS)
def test_positions(request, function, name):
    data, shape, dtype, arguments = POSITIONS[name]

    def run(lib):
        x = make(lib, [float(value) if dtype.startswith("float") else value for value in data], shape, dtype, False)
        return getattr(lib, function)(x, **arguments)

    if name in ("range!", "empty_dim!", "nothing!"):  # PyTorch raises an IndexError.
        for lib in (torch, rustorch):
            with pytest.raises((IndexError, ValueError)):
                run(lib)
        return
    compare(request, f"{function}.{name}", {"case": repr(POSITIONS[name])}, lambda: run(torch), lambda: run(rustorch))


def test_positions_of_views(request):
    def run(lib):
        x = make(lib, [(i * 7) % 12 for i in range(24)], (4, 6), "float32", False)
        return x.transpose(0, 1)[1:, ::2].argmax(0)

    compare(request, "argmax.views", {}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("low,high", [(0, 10), (-5, 1000), (0, 2**28 - 1), (0, 2**28), (0, 2**40), (-2**63, 2**63 - 1), (7, 8)])
def test_randint(request, low, high):
    def run(lib):
        lib.manual_seed(3)
        return lib.cat([lib.randint(low, high, (2, 3)).reshape(6), lib.randint(0, 100, (2,))])

    compare(request, "randint", {"low": low, "high": high}, lambda: run(torch), lambda: run(rustorch))


def test_randint_arguments():
    for lib in (torch, rustorch):
        for x in (lib.randint(5, (2, 3)), lib.randint(0, 5, [2, 3]), lib.randint(high=5, size=(2, 3)), lib.randint(0, 5, size=(2, 3)), lib.randint(0, high=5, size=(2, 3))):
            assert tuple(x.shape) == (2, 3) and all(0 <= value < 5 for value in x.reshape(6).tolist())
        assert tuple(lib.randint(5, ()).shape) == () and tuple(lib.randint(5, (0,)).shape) == (0,)
        for wrong in (lambda: lib.randint(3, 3, (2,)), lambda: lib.randint(0, (0,)), lambda: lib.randint(5, (-1,))):
            with pytest.raises((RuntimeError, ValueError)):
                wrong()
        for wrong in (lambda: lib.randint(1.5, (2,)), lambda: lib.randint(2, 5), lambda: lib.randint(5), lambda: lib.randint((2,)), lambda: lib.randint(1, 2, 3, (2,))):
            with pytest.raises(TypeError):
                wrong()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("rows", [None, 3])
def test_multinomial_with_replacement(request, dtype, rows):
    def run(lib):
        weights = make(lib, [0.1, 0.2, 0.0, 0.3, 1.4] * (rows or 1), (rows, 5) if rows else (5,), dtype, False)
        lib.manual_seed(8)
        out = lib.multinomial(weights, 20, replacement=True)
        return lib.cat([out.reshape(20 * (rows or 1)), lib.randint(0, 1000, (1,))])

    compare(request, "multinomial.replacement", {"dtype": dtype, "rows": rows}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("count,replacement", [(1, False), (3, False), (1, True)])
@pytest.mark.parametrize("rows", [None, 6])
def test_multinomial(request, dtype, count, replacement, rows):
    def run(lib):
        weights = make(lib, [0.1, 0.2, 0.7, 0.3, 1.4] * (rows or 1), (rows, 5) if rows else (5,), dtype, False)
        lib.manual_seed(8)
        return lib.multinomial(weights, count, replacement)

    if SAME_GENERATOR:
        compare(request, "multinomial.once", {"dtype": dtype, "count": count, "replacement": replacement, "rows": rows}, lambda: run(torch), lambda: run(rustorch))
    out = run(rustorch).reshape(rows or 1, count).tolist()
    assert all(len(set(row)) == count and set(row) <= set(range(5)) for row in out)


@pytest.mark.parametrize("replacement", [False, True])
def test_multinomial_frequencies(replacement):
    rustorch.manual_seed(1)
    weights = rustorch.Tensor([1.0, 0.0, 3.0, 6.0] * 20_000, [20_000, 4])
    first = weights.multinomial(2, replacement)[:, 0]
    single = rustorch.multinomial(weights, 1, replacement)[:, 0]
    for out in (first, single):
        for position, share in enumerate((0.1, 0.0, 0.3, 0.6)):
            assert abs((out == position).to("float32").mean().item() - share) < 0.02


def test_multinomial_errors():
    for lib in (torch, rustorch):
        def weights(*values, dtype="float32"):
            return make(lib, list(values), (len(values),), dtype, False)

        assert sorted(lib.multinomial(weights(1.0, 0.0), 2).tolist()) == [0, 1]
        assert lib.multinomial(weights(1.0, 0.0), 3, True).tolist() == [0, 0, 0]
        assert tuple(lib.multinomial(lib.ones(0, 3), 1).shape) == (0, 1)
        for wrong in (lambda: lib.multinomial(weights(1.0, 2.0), 3), lambda: lib.multinomial(weights(0.0, 0.0), 1), lambda: lib.multinomial(weights(0.0, 0.0), 2, True),
                      lambda: lib.multinomial(weights(1.0, -1.0), 1), lambda: lib.multinomial(weights(1.0, NAN), 1), lambda: lib.multinomial(weights(1.0, INF), 1),
                      lambda: lib.multinomial(weights(1, 2, dtype="int64"), 1), lambda: lib.multinomial(lib.ones(()), 1), lambda: lib.multinomial(lib.ones(2, 2, 2), 1),
                      lambda: lib.multinomial(lib.ones(2), 0), lambda: lib.multinomial(lib.ones(2), -1), lambda: lib.multinomial(lib.ones(2, 0), 1)):
            with pytest.raises((RuntimeError, ValueError)):
                wrong()
        with pytest.raises(TypeError):
            lib.multinomial(lib.ones(2), 1.0)


def test_training_and_writing_text(request):
    """The loop of a GPT: random pieces of text, training, then writing one letter at a time."""
    def run(lib):
        lib.manual_seed(9)
        text = make(lib, [i % 5 for i in range(60)], (60,), "int64", False)
        model = lib.nn.Embedding(5, 5, dtype=dtype_of(lib, "float64"))
        optimizer = lib.optim.AdamW(model.parameters(), lr=0.3)
        for _ in range(60):
            starts = lib.randint(0, 60 - 8, (4,)).tolist()
            x, y = (lib.stack([text[i + shift:i + shift + 8] for i in starts]) for shift in (0, 1))
            optimizer.zero_grad()
            lib.nn.functional.cross_entropy(model(x).view(32, 5), y.view(32)).backward()
            optimizer.step()
        written = text[:1]
        with lib.no_grad():
            for step in range(11):
                scores = model(written)[-1]
                letter = scores.argmax(-1, keepdim=True) if step % 2 else lib.multinomial(scores.softmax(-1), 1)
                written = lib.cat([written, letter])
        return written

    assert run(rustorch).tolist()[:4] == [0, 1, 2, 3]
    if SAME_GENERATOR:
        compare(request, "sampling.text", {}, lambda: run(torch), lambda: run(rustorch))
