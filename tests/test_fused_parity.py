"""Kernels that do several operations at once, compared with PyTorch: values, gradients, and gradients of these."""

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
RANDOM = numpy.random.default_rng(0)


def leaf(lib, data):
    return lib.tensor(data).requires_grad_()


def check(run, limit=1e-9):
    """`run(lib)` gives a list of tensors."""
    for want, found in zip(*(run(lib) for lib in LIBRARIES), strict=True):
        assert tuple(found.shape) == tuple(want.shape)
        numpy.testing.assert_allclose(found.detach().numpy(), want.detach().numpy(), rtol=limit, atol=limit)


def twice(lib, result, inputs):
    """The result, its gradients with and without a graph, and the gradients of the gradients."""
    loss = (result * result * result).sum()
    first = lib.autograd.grad(loss, inputs, retain_graph=True)
    again = lib.autograd.grad(loss, inputs, create_graph=True)
    return [result, *first, *again, *lib.autograd.grad(sum((part * part).sum() for part in again), inputs)]


@pytest.mark.parametrize(("shape", "groups"), [((2, 6, 5), 2), ((4, 8, 3, 3), 8), ((3, 8), 2), ((1, 4, 7), 1)])
@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_group_norm(shape, groups, offset):
    data = [RANDOM.normal(size=size) for size in (shape, shape[1], shape[1])]

    def run(lib):
        inputs = [leaf(lib, data[0] + offset), leaf(lib, data[1]), leaf(lib, data[2])]
        return twice(lib, lib.nn.functional.group_norm(inputs[0], groups, *inputs[1:]), inputs)

    check(run, 1e-6)


def test_group_norm_of_an_input_without_a_gradient():
    data = RANDOM.normal(size=(2, 4, 3))

    def run(lib):
        x, weight, bias = lib.tensor(data), leaf(lib, data[0, :, 0]), leaf(lib, data[1, :, 0])
        loss = (lib.nn.functional.group_norm(x, 2, weight, bias) ** 2).sum()
        loss.backward()
        return [weight.grad, bias.grad]

    check(run)


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_gru(bidirectional, bias):
    torch.manual_seed(0)
    layers = [lib.nn.GRU(3, 5, 2, bias=bias, bidirectional=bidirectional, dtype=lib.float64) for lib in LIBRARIES]
    layers[1].load_state_dict({name: rustorch.tensor(value.numpy()) for name, value in layers[0].state_dict().items()})
    data = RANDOM.normal(size=(6, 4, 3))

    def run(lib):
        layer, x = layers[LIBRARIES.index(lib)], leaf(lib, data)
        output, last = layer(x)
        return [last, *twice(lib, output, [x, *layer.parameters()])]

    check(run)


def test_gru_cell_without_a_batch():
    torch.manual_seed(0)
    cells = [lib.nn.GRUCell(3, 5, dtype=lib.float64) for lib in LIBRARIES]
    cells[1].load_state_dict({name: rustorch.tensor(value.numpy()) for name, value in cells[0].state_dict().items()})
    data, state = RANDOM.normal(size=3), RANDOM.normal(size=5)

    def run(lib):
        inputs = [leaf(lib, data), leaf(lib, state)]
        return twice(lib, cells[LIBRARIES.index(lib)](*inputs), inputs)

    check(run)


@pytest.mark.parametrize(
    ("shape", "index", "dim"),
    [((5, 6), (5, 6), 0), ((5, 6), (3, 9), 1), ((5, 6), (9, 4), 0), ((4, 5, 6), (2, 3, 8), 2), ((4, 5, 6), (4, 9, 2), 1),
     ((7,), (20,), 0), ((), (), 0), ((90, 100), (90, 100), 1), ((90, 100), (80, 100), 1)],
)
@pytest.mark.parametrize("index_dtype", ["int64", "int32"])
def test_gather(shape, index, dim, index_dtype):
    data = numpy.asarray(RANDOM.normal(size=shape))
    places = numpy.asarray(RANDOM.integers(0, shape[dim] if shape else 1, size=index))

    def run(lib):
        x = leaf(lib, data)
        return twice(lib, x.gather(dim, lib.tensor(places).to(getattr(lib, index_dtype))), [x])

    check(run)


def test_gather_keeps_its_positions():
    """A later write to the index does not change the gradient."""
    x, index = leaf(rustorch, numpy.arange(6.0).reshape(2, 3)), rustorch.tensor([[0, 0], [2, 1]])
    result = x.gather(1, index)
    index.fill_(0)
    result.sum().backward()
    assert x.grad.tolist() == [[2.0, 0.0, 0.0], [0.0, 1.0, 1.0]]


@pytest.mark.parametrize("position", [-1, 3, 2**40])
@pytest.mark.parametrize("dim", [0, 1])
def test_gather_outside(position, dim):
    with pytest.raises((RuntimeError, ValueError, IndexError), match=f"index {position} is out of bounds for dimension {dim} with size 3"):
        rustorch.zeros(3, 3).gather(dim, rustorch.tensor([[0, 1, position]]))


def matrix(shape, share, dtype):
    numbers = RANDOM.normal(size=shape) * 4 + (1j * RANDOM.normal(size=shape) if dtype.startswith("complex") else 0)
    return numpy.where(RANDOM.random(shape) < share, numbers, 0).astype(dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("sizes", [(1, 1, 1), (7, 5, 9), (120, 60, 80), (3, 0, 4)], ids=str)
@pytest.mark.parametrize("share", [0.0, 0.1, 1.0])
def test_sparse_product(dtype, sizes, share):
    left, right = matrix(sizes[:2], share, dtype), matrix(sizes[1:], share, dtype)
    product = rustorch.sparse.mm(*(rustorch.tensor(part).to_sparse() for part in (left, right)))
    assert product.is_coalesced()
    # The same positions as from the general way, which records each operation.
    recorded = rustorch.sparse.mm(rustorch.tensor(left).to_sparse().requires_grad_(), rustorch.tensor(right).to_sparse()).detach()
    assert product.indices().tolist() == recorded.indices().tolist()
    limit = 1e-4 if dtype in ("float32", "complex64") else 1e-12
    numpy.testing.assert_allclose(product.to_dense().numpy(), (torch.tensor(left) @ torch.tensor(right)).numpy(), rtol=limit, atol=limit)


def test_sparse_product_keeps_a_sum_of_zero():
    left = rustorch.sparse_coo_tensor([[0, 0, 0], [1, 0, 1]], [2.0, 1.0, -1.0], (1, 2))
    right = rustorch.sparse_coo_tensor([[0, 1], [0, 0]], [1.0, -1.0], (2, 1))
    product = rustorch.sparse.mm(left, right)
    assert (product.indices().tolist(), product.values().tolist()) == ([[0], [0]], [0.0])


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int8", "int32", "int64", "float16", "bfloat16"])
def test_sparse_product_of_other_dtypes(dtype):
    left, right = (rustorch.tensor(part).to(dtype) for part in ([[1, 0, 1], [0, 1, 1]], [[1, 1], [0, 1], [1, 0]]))
    product = left.to_sparse() @ right.to_sparse()
    assert str(product.dtype) == str(left.dtype)
    assert product.to_dense().long().tolist() == ([[1, 1], [1, 1]] if dtype == "bool" else [[2, 1], [1, 1]])


def test_sparse_product_after_a_wrong_write():
    """Positions that a program has changed are an error, not a crash."""
    left, right = rustorch.eye(3).to_sparse(), rustorch.eye(3).to_sparse()
    left.indices().fill_(7)
    with pytest.raises((RuntimeError, ValueError), match="outside of its shape"):
        rustorch.sparse.mm(left, right)


@pytest.mark.parametrize("dims", [1, 2, 3, 4])
def test_parts_that_are_not_zero(dims):
    data = matrix((4, 3, 5, 2), 0.3, "float64")
    want, found = (lib.tensor(data).to_sparse(dims) for lib in LIBRARIES)
    assert found.indices().tolist() == want.indices().tolist()
    assert found.values().tolist() == want.values().tolist()


VIEWS = {
    "column": lambda x: x[1, 0, :, 1],
    "steps": lambda x: x.reshape(-1)[::3],
    "columns": lambda x: x[0, 1, :, 1:],
    "turned": lambda x: x.permute(3, 1, 0, 2),
    "diagonal": lambda x: x[:, 0, :, 0].diagonal(),
}


@pytest.mark.parametrize("name", VIEWS)
@pytest.mark.parametrize("dims", [1, None])
def test_parts_of_a_view_that_are_not_zero(name, dims):
    data = matrix((4, 3, 5, 2), 0.6, "float64")

    def run(lib):
        x = leaf(lib, data)
        view = VIEWS[name](x)
        part = view.to_sparse(dims or view.ndim)
        (part.to_dense() ** 2).sum().backward()
        return [part.detach().indices(), part.detach().values(), x.grad]

    check(run)


def test_wrong_positions_still_have_their_messages():
    wrong = "size is inconsistent with indices"
    for indices, size, message in (([[0, -1]], 3, "found negative index -1 for dim 0"), ([[0, 5]], 3, wrong), ([[0, 1]], -1, wrong)):
        with pytest.raises(RuntimeError, match=message):
            rustorch.sparse_coo_tensor(indices, [1.0, 2.0], (size,))
