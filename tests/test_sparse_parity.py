"""Sparse tensors, compared with PyTorch: layouts, functions, gradients, optimizers, files and errors."""

import copy
import io
import pickle
import warnings

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
RANDOM = numpy.random.default_rng(0)
A, B = (numpy.round(RANDOM.normal(size=(4, 6)) * (RANDOM.random((4, 6)) < 0.5), 3) + 0.0 for _ in range(2))
DENSE = RANDOM.normal(size=(6, 3))
KINDS = ("coo", "uncoalesced", "csr", "csc", "bsr", "bsc")
warnings.filterwarnings("ignore", message="Sparse .* tensor support is in beta state")


def make(lib, kind, matrix=A, dtype="float64"):
    dense = lib.tensor(matrix, dtype=getattr(lib, dtype))
    if kind == "uncoalesced":
        # The first two values are there twice, and nothing is in order.
        coo = dense.to_sparse()
        indices, values = coo.indices(), coo.values()
        indices, values = (lib.cat([part, part[..., :2]], -1).flip(-1) for part in (indices, values))
        return lib.sparse_coo_tensor(indices, values, dense.shape)
    if kind in ("bsr", "bsc"):
        return getattr(dense, f"to_sparse_{kind}")((2, 3))
    return dense.to_sparse() if kind == "coo" else getattr(dense, f"to_sparse_{kind}")()


def described(result):
    """Everything that a program can see of a result."""
    if isinstance(result, (tuple, list)):
        return [described(item) for item in result]
    if not isinstance(result, LIBRARIES[0].Tensor) and not isinstance(result, LIBRARIES[1].Tensor):
        return result
    kind = str(result.layout).removeprefix("torch.")
    parts = [str(result.dtype).removeprefix("torch.").removeprefix("rustorch."), kind, tuple(result.shape), result.requires_grad]
    if kind != "strided":
        parts += [result.dense_dim(), result.sparse_dim()]
        result = result.to_dense()
    return parts, result.detach().resolve_conj().numpy()


def same(want, found):
    if isinstance(want, list):
        assert len(want) == len(found)
        for pair in zip(want, found):
            same(*pair)
    elif isinstance(want, tuple) and len(want) == 2 and isinstance(want[1], numpy.ndarray):
        assert want[0] == found[0]
        close = 1e-9 if want[1].dtype in ("float64", "complex128") else 1e-6
        numpy.testing.assert_allclose(found[1], want[1], rtol=close, atol=close)
    else:
        assert want == found


def agree(function):
    same(*(described(function(lib)) for lib in LIBRARIES))


def both_fail(function, *errors):
    for lib in LIBRARIES:
        with pytest.raises(errors or (RuntimeError, ValueError, NotImplementedError)):
            function(lib)


@pytest.mark.parametrize("kind", KINDS)
def test_layouts_and_their_parts(kind):
    def parts(lib):
        x = make(lib, kind)
        if x.is_sparse:
            names = ("_indices", "_values", "coalesce")
        else:
            names = ("crow_indices", "col_indices", "values") if kind.endswith("sr") else ("ccol_indices", "row_indices", "values")
        result = [getattr(x, name)() for name in names]
        return [*result, x, x._nnz(), x.is_sparse, x.is_sparse_csr, x.numel(), x.clone(), x.detach(), copy.deepcopy(x) if x.is_sparse else x, x.to(lib.float32), x.is_coalesced() if x.is_sparse else None]

    agree(parts)
    for to in ("coo", "csr", "csc"):
        if kind in ("bsr", "bsc"):
            # Only here, PyTorch cannot do that.
            assert getattr(make(rustorch, kind), f"to_sparse_{to}")().to_dense().tolist() == A.tolist()
            continue
        agree(lambda lib: getattr(make(lib, kind), f"to_sparse_{to}")())
    for to in ("bsr", "bsc"):
        agree(lambda lib: getattr(make(lib, "coo", numpy.kron(A, numpy.ones((2, 2)))), f"to_sparse_{to}")((4, 2)))


def test_constructors():
    def created(lib):
        index = lib.tensor([[0, 1, 1], [2, 0, 0]])
        starts, others = lib.tensor([0, 1, 3]), lib.tensor([1, 0, 2])
        batches = lib.tensor([[0, 1, 2], [0, 0, 2]]), lib.tensor([[1, 0], [0, 1]])
        return [
            lib.sparse_coo_tensor(index, [3.0, 4.0, 5.0], (2, 3)), lib.sparse_coo_tensor(index, [3.0, 4.0, 5.0]), lib.sparse_coo_tensor(index, lib.tensor([3, 4, 5])),
            lib.sparse_coo_tensor(index, lib.ones(3, 2), (2, 4, 2), dtype=lib.float64), lib.sparse_coo_tensor((3, 4)), lib.sparse_coo_tensor(index, lib.ones(3), requires_grad=True),
            lib.sparse_csr_tensor(starts, others, [1.0, 2.0, 3.0]), lib.sparse_csr_tensor(starts, others, [1.0, 2.0, 3.0], (2, 5)), lib.sparse_csc_tensor(starts, others, [1.0, 2.0, 3.0], (3, 2)),
            lib.sparse_bsr_tensor(starts, others, lib.arange(12.0).reshape(3, 2, 2), (4, 6)), lib.sparse_bsc_tensor(starts, others, lib.arange(6.0).reshape(3, 1, 2), (3, 4)),
            lib.sparse_compressed_tensor(starts, others, [1.0, 2.0, 3.0], (2, 3), layout=lib.sparse_csr), lib.sparse_csr_tensor(*batches, lib.arange(4.0).reshape(2, 2), (2, 2, 3)),
            lib.zeros(2, 3, layout=lib.sparse_coo), lib.zeros(2, 3, layout=lib.sparse_csr), lib.ones(3, 2, 2).to_sparse(1), lib.eye(3).to_sparse(layout=lib.sparse_csc),
            lib.sparse.spdiags(lib.arange(6.0).reshape(2, 3), lib.tensor([0, -1]), (3, 3)),
        ]

    agree(created)


UNARY = """abs asin asinh atan atanh ceil deg2rad erf erfinv expm1 floor frac isinf isnan log1p neg rad2deg relu round sgn sign signbit sin sinh
    sqrt square tan tanh trunc nan_to_num positive""".split()


@pytest.mark.parametrize("kind", ("coo", "uncoalesced", "csr"))
def test_functions_of_each_element(kind):
    # `square` of a compressed tensor is an error in PyTorch.
    names = [name for name in UNARY if hasattr(torch, name) and name not in ("square", "nan_to_num")]
    matrix = numpy.tanh(A) if kind != "uncoalesced" else numpy.tanh(A) / 4
    agree(lambda lib: [getattr(lib, name)(make(lib, kind, matrix.__abs__())) for name in names])


FUNCTIONS = {
    "numbers": lambda lib, x: [x * 2, 2 * x, -x, x * lib.tensor(3.0, dtype=lib.float64)] + ([x / 4, x.div(2)] if x.is_sparse else []),
    "powers": lambda lib, x: [x**2, x.pow(3), x.floor_divide(2) if x.is_sparse else x],
    "sparse": lambda lib, x: [x + x, x - x, lib.add(x, x, alpha=3), x * x],
    "dense": lambda lib, x: [lib.tensor(B) + x, x * lib.tensor(B), lib.tensor(B) * x],
    "products": lambda lib, x: [x @ lib.tensor(DENSE), x @ lib.tensor(DENSE[:, 0]), lib.mm(x, lib.tensor(DENSE)), lib.sparse.mm(x, lib.tensor(DENSE)), lib.addmm(lib.ones(4, 3, dtype=lib.float64), x, lib.tensor(DENSE), beta=2, alpha=0.5)],
    "sums": lambda lib, x: [x.sum(), x.sum(dtype=lib.float32), x.norm()],
    "likes": lambda lib, x: [lib.zeros_like(x), x.clone().zero_()],
    "turned": lambda lib, x: [x.t(), x.transpose(0, 1), x.mT, x.t().t()],
}
ONLY_COO = {
    "sums of dimensions": lambda lib, x: [x.sum(0), x.sum(1), x.sum((0, 1)), x.sum(0, keepdim=True), lib.sparse.sum(x, 1), lib.sparse.sum(x), lib.sparse.sum(x, 0, dtype=lib.float32)],
    "shapes": lambda lib, x: [x.unsqueeze(0), x.unsqueeze(-1), x.permute(1, 0), lib.cat([x, x]), lib.cat([x, x], 1), lib.stack([x, x]), x.transpose(-1, 0)],
    "places": lambda lib, x: [x[0], x[1, 2], x.select(1, 3), x.index_select(0, lib.tensor([2, 0, 0])), x.index_select(1, lib.tensor([1])), x.narrow_copy(1, 1, 2)],
    "softmax": lambda lib, x: [lib.sparse.softmax(x, 1), lib.sparse.log_softmax(x, 0)],
    "masks": lambda lib, x: [x.sparse_mask(make(lib, "coo", B)), lib.tensor(B).sparse_mask(x.coalesce())],
    "sparse products": lambda lib, x: [x @ make(lib, "coo", B.T), lib.sparse.mm(make(lib, "coo", B.T), x), lib.smm(x, lib.tensor(DENSE)), lib.hspmm(x, lib.tensor(DENSE)), lib.sspaddmm(make(lib, "coo", A[:, :3]), x, lib.tensor(DENSE), alpha=2)],
    "in place": lambda lib, x: [x.clone().mul_(2), x.clone().add_(x), x.clone().sub_(x, alpha=2), x.clone().div_(2), x.clone().neg_(), lib.tensor(B).add_(x), lib.tensor(B).sub_(x, alpha=3), x.clone().copy_(make(lib, "coo", B))],
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions(name, kind):
    if name == "dense" and kind not in ("coo", "uncoalesced"):
        # PyTorch cannot do all of these with compressed tensors either.
        x, y = make(rustorch, kind), rustorch.tensor(B)
        for result, dense in ((x + y, A + B), (x * y, A * B), (y * x, A * B)):
            numpy.testing.assert_allclose(result.to_dense().numpy(), dense, atol=1e-12)
        return
    elif kind in ("csr", "csc", "bsr", "bsc") and name in ("sparse", "products", "powers", "sums"):
        # Without MKL, PyTorch cannot do these, so that the dense results decide.
        for function in (lambda x: x + x, lambda x: x - x, lambda x: x @ rustorch.tensor(DENSE), lambda x: x @ rustorch.tensor(DENSE[:, 0]), lambda x: x.sum(), lambda x: x.norm(), lambda x: x**2):
            result, dense = function(make(rustorch, kind)), function(rustorch.tensor(A))
            numpy.testing.assert_allclose(result.to_dense().numpy(), dense.numpy(), atol=1e-12)
        return
    else:
        function = FUNCTIONS[name]
    agree(lambda lib: function(lib, make(lib, kind)))


@pytest.mark.parametrize("kind", ("coo", "uncoalesced"))
@pytest.mark.parametrize("name", ONLY_COO)
def test_functions_of_coo(name, kind):
    agree(lambda lib: ONLY_COO[name](lib, make(lib, kind)))


@pytest.mark.parametrize("left", KINDS)
def test_products_and_sums_of_all_layouts(left):
    for right in KINDS:
        x, y = make(rustorch, left), make(rustorch, right, B)
        numpy.testing.assert_allclose((x @ y.t()).to_dense().numpy(), (x.to_dense() @ y.to_dense().t()).numpy(), atol=1e-12)
        numpy.testing.assert_allclose((x + y).to_dense().numpy(), (x.to_dense() + y.to_dense()).numpy(), atol=1e-12)
        numpy.testing.assert_allclose((x * y).to_dense().numpy(), (x.to_dense() * y.to_dense()).numpy(), atol=1e-12)


def test_batches():
    for lib in LIBRARIES:
        x = lib.arange(1.0, 13.0).reshape(2, 2, 3)
        for other in (x.to_sparse_csr(), x.to_sparse_csc(), x.to_sparse_bsr((2, 1)), x.to_sparse_csr(dense_dim=0)):
            assert other.to_dense().tolist() == x.tolist()
        y = lib.ones(2, 3, 2)
        assert lib.bmm(x.to_sparse(), y).tolist() == lib.bmm(x, y).tolist()


GRADIENTS = {
    "dense": lambda lib, x: x.to_dense(),
    "arithmetic": lambda lib, x: (x * 2 + x / 3 - x).to_dense(),
    "sine": lambda lib, x: x.sin().to_dense(),
    "sum": lambda lib, x: x.sum() ** 2,
    "sum of rows": lambda lib, x: lib.sparse.sum(x, 1).to_dense() ** 2,
    "product": lambda lib, x: x @ lib.tensor(DENSE),
    "with dense": lambda lib, x: (x * lib.tensor(B)).to_dense() + lib.add(lib.tensor(B), x),
    "turned": lambda lib, x: x.t().to_dense() ** 2,
    "stack": lambda lib, x: lib.stack([x, x * 2]).to_dense(),
    "place": lambda lib, x: x.index_select(0, lib.tensor([1, 0, 1])).to_dense(),
    "softmax": lambda lib, x: lib.sparse.softmax(x, 1).to_dense(),
}


@pytest.mark.parametrize("name", GRADIENTS)
def test_gradients(name):
    def gradient(lib):
        x = make(lib, "coo").requires_grad_()
        y = GRADIENTS[name](lib, x)
        (y * lib.arange(1.0, y.numel() + 1, dtype=lib.float64).reshape(y.shape)).sum().backward()
        # PyTorch gives some of them for all elements, so only those of the sparse tensor are compared.
        return [y, x.grad.to_dense()[x.detach().to_dense() != 0], x.is_leaf, y.requires_grad]

    if name in ("sine", "place"):
        # PyTorch has no gradient for these, but its dense tensors have one.
        x = rustorch.tensor(A, requires_grad=True)
        y = x.sin() if name == "sine" else x[[1, 0, 1]]
        (y * rustorch.arange(1.0, y.numel() + 1, dtype=rustorch.float64).reshape(y.shape)).sum().backward()
        same(described(x.grad[x.detach() != 0]), described(gradient(rustorch)[1]))
    else:
        agree(gradient)


def test_gradients_of_products():
    def gradients(lib):
        x, y = make(lib, "coo").requires_grad_(), lib.tensor(DENSE, requires_grad=True)
        (lib.sparse.mm(x, y) ** 2).sum().backward()
        return [x.grad.to_dense()[x.detach().to_dense() != 0], y.grad]

    agree(gradients)
    x, y = make(rustorch, "csr").requires_grad_(), rustorch.tensor(DENSE, requires_grad=True)
    pattern = make(rustorch, "csr")
    function = lambda values, y: rustorch.sparse_csr_tensor(pattern.crow_indices(), pattern.col_indices(), values, pattern.shape) @ y  # noqa: E731
    assert rustorch.autograd.gradcheck(function, (x.detach().values().requires_grad_(), y))
    assert rustorch.autograd.gradgradcheck(function, (x.detach().values().requires_grad_(), y))
    assert rustorch.autograd.gradcheck(rustorch.mv, (rustorch.tensor(A, requires_grad=True), y[:, 0].detach().requires_grad_()))


def test_softmax_counts_dimensions_from_both_ends():
    # The gradient of PyTorch 2.9.1 is wrong for a negative dimension.
    weight = rustorch.arange(24.0, dtype=rustorch.float64).reshape(4, 6)
    found = []
    for dim in (1, -1):
        x = make(rustorch, "coo").requires_grad_()
        (rustorch.sparse.softmax(x, dim).to_dense() * weight).sum().backward()
        found.append(x.grad.to_dense().tolist())
    assert found[0] == found[1]


def embeddings(lib, kind):
    F, index = lib.nn.functional, lib.tensor([[1, 3, 1], [0, 2, 3]])
    weights = lib.arange(6.0, dtype=lib.float64)
    return {
        "plain": lambda w: F.embedding(index, w, sparse=True),
        "padding": lambda w: F.embedding(index, w, padding_idx=-3, sparse=True),
        "one": lambda w: F.embedding(lib.tensor(2), w, sparse=True),
        "none": lambda w: F.embedding(index[:0], w, sparse=True),
        "sum": lambda w: F.embedding_bag(index, w, mode="sum", sparse=True, per_sample_weights=weights.reshape(2, 3)),
        "mean": lambda w: F.embedding_bag(index.reshape(-1), w, lib.tensor([0, 2, 2, 5]), mode="mean", sparse=True, padding_idx=1),
        "gather": lambda w: lib.gather(w, 0, lib.tensor([[1, 0], [1, 3]]), sparse_grad=True),
        "gather by columns": lambda w: w.gather(1, lib.tensor([[1, 0], [1, 1]]), sparse_grad=True),
        "twice": lambda w: F.embedding(index, w, sparse=True) + F.embedding(index + 1, w, sparse=True),
        "mixed": lambda w: F.embedding(index, w, sparse=True) + F.embedding(index, w),
    }[kind]


@pytest.mark.parametrize("kind", ("plain", "padding", "one", "none", "sum", "mean", "gather", "gather by columns", "twice", "mixed"))
def test_sparse_gradients(kind):
    def gradient(lib):
        weight = lib.nn.Parameter(lib.arange(12.0, dtype=lib.float64).reshape(6, 2) / 7)
        result = embeddings(lib, kind)(weight)
        (result * lib.arange(1.0, result.numel() + 1, dtype=lib.float64).reshape(result.shape)).sum().backward()
        first = weight.grad.clone()
        result = embeddings(lib, kind)(weight)
        result.sum().backward()
        return [result, first, weight.grad]

    agree(gradient)


def train(lib, name, options, dtype="float64"):
    layer = lib.nn.Embedding(6, 2, sparse=True, dtype=getattr(lib, dtype))
    with lib.no_grad():
        layer.weight.copy_(lib.arange(12.0).reshape(6, 2) / 7)
    optimizer = getattr(lib.optim, name)(layer.parameters(), **options)
    for index in ([1, 1, 3], [0, 3], [1], [1, 2, 5, 5]):
        optimizer.zero_grad()
        (layer(lib.tensor(index)) ** 2).sum().backward()
        optimizer.step()
    # The state goes on in a new optimizer.
    other = getattr(lib.optim, name)(layer.parameters(), **options)
    other.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    other.step()
    return [layer.weight, *(value for key, value in sorted(other.state[layer.weight].items()) if key != "step")]


OPTIMIZERS = [
    ("SparseAdam", {}), ("SparseAdam", {"lr": 0.1, "betas": (0.5, 0.9), "eps": 1e-3, "maximize": True}), ("SGD", {"lr": 0.1}), ("SGD", {"lr": 0.1, "maximize": True}),
    ("SGD", {"lr": 0.1, "momentum": 0.9}), ("SGD", {"lr": 0.1, "momentum": 0.9, "nesterov": True}), ("SGD", {"lr": 0.1, "momentum": 0.5, "dampening": 0.3}),
    ("Adagrad", {}), ("Adagrad", {"lr": 0.1, "lr_decay": 0.1, "maximize": True}),
]


@pytest.mark.parametrize("name, options", OPTIMIZERS)
def test_optimizers(name, options):
    agree(lambda lib: train(lib, name, options))
    want, found = (train(lib, name, options, "float32")[0].detach().numpy() for lib in LIBRARIES)
    numpy.testing.assert_allclose(found, want, rtol=1e-5, atol=1e-6)


def test_optimizers_that_need_dense_gradients():
    for name in ("Adam", "AdamW", "RMSprop", "Adadelta", "Adamax", "NAdam", "RAdam", "ASGD", "Rprop", "Adafactor"):
        both_fail(lambda lib: train(lib, name, {}))
    both_fail(lambda lib: train(lib, "SGD", {"lr": 0.1, "weight_decay": 0.1}))
    both_fail(lambda lib: train(lib, "Adagrad", {"weight_decay": 0.1}))
    for options in ({"lr": 0.0}, {"eps": 0.0}, {"betas": (1.0, 0.9)}):
        both_fail(lambda lib: lib.optim.SparseAdam([lib.ones(2, requires_grad=True)], **options), ValueError)
    both_fail(lambda lib: lib.optim.SparseAdam([lib.eye(2).to_sparse().requires_grad_()]), ValueError)
    both_fail(lambda lib: lib.optim.SparseAdam([lib.ones(2, dtype=lib.complex64, requires_grad=True)]), ValueError)

    def dense(lib):
        weight = lib.ones(2, requires_grad=True)
        weight.sum().backward()
        lib.optim.SparseAdam([weight]).step()

    both_fail(dense)


def test_a_momentum_does_not_grow_forever():
    layer = rustorch.nn.Embedding(5, 2, sparse=True)
    optimizer = rustorch.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9)
    for _ in range(20):
        optimizer.zero_grad()
        layer(rustorch.tensor([1, 1, 4])).sum().backward()
        optimizer.step()
    assert optimizer.state[layer.weight]["momentum_buffer"]._nnz() <= 5


def test_loss_scaler_with_sparse_gradients():
    def scaled(lib):
        layer = lib.nn.Embedding(6, 2, sparse=True, dtype=lib.float64)
        with lib.no_grad():
            layer.weight.fill_(0.5)
        scaler, optimizer = lib.amp.GradScaler("cpu", init_scale=8.0), lib.optim.SGD(layer.parameters(), lr=0.1)
        scaler.scale(layer(lib.tensor([1, 1, 3])).sum()).backward()
        scaler.unscale_(optimizer)
        gradient = layer.weight.grad.clone()
        scaler.step(optimizer)
        scaler.update()
        return [gradient, layer.weight, scaler.get_scale()]

    agree(scaled)


@pytest.mark.parametrize("kind", KINDS)
def test_files(kind):
    for writer, reader in (LIBRARIES, LIBRARIES[::-1], (rustorch, rustorch)):
        file = io.BytesIO()
        writer.save({"x": make(writer, kind), "layout": writer.sparse_csr}, file)
        file.seek(0)
        found = reader.load(file)
        same(described(make(reader, kind)), described(found["x"]))
        assert found["layout"] == reader.sparse_csr
    same(described(make(rustorch, kind)), described(pickle.loads(pickle.dumps(make(rustorch, kind)))))


class Damaged:
    def __init__(self, *parts):
        self.parts = parts

    def __reduce__(self):
        return torch._utils._rebuild_sparse_tensor, self.parts


@pytest.mark.parametrize("parts", [
    (torch.sparse_coo, (torch.tensor([[0, 5]]), torch.ones(2), torch.Size([3]), True)), (torch.sparse_coo, (torch.tensor([[2, 0]]), torch.ones(2), torch.Size([3]), True)),
    (torch.sparse_coo, (torch.tensor([[-1, 0]]), torch.ones(2), torch.Size([3]), False)), (torch.sparse_coo, (torch.tensor([[0, 1]]), torch.ones(3), torch.Size([3]), False)),
    (torch.sparse_coo, (torch.tensor([[0, 1]]), torch.ones(2))), (torch.strided, (torch.tensor([[0, 1]]), torch.ones(2), torch.Size([3]), True)), (3, 4),
    (torch.sparse_csr, (torch.tensor([0, 9]), torch.tensor([0]), torch.ones(1), torch.Size([1, 1]))), (torch.sparse_csr, (torch.tensor([0, 1]), torch.tensor([4]), torch.ones(1), torch.Size([1, 1]))),
])
def test_damaged_files(parts):
    file = io.BytesIO()
    torch.save(Damaged(*parts), file)
    file.seek(0)
    with pytest.raises((RuntimeError, ValueError, pickle.UnpicklingError)):
        rustorch.load(file)


def test_errors():
    index = [[0, 1], [1, 0]]
    both_fail(lambda lib: lib.sparse_coo_tensor(index, [1.0], (2, 2)))
    both_fail(lambda lib: lib.sparse_coo_tensor(index, [1.0, 2.0], (2, 2, 2)))
    both_fail(lambda lib: lib.sparse_coo_tensor(index, [1.0, 2.0], (2, 1)).coalesce().to_dense() if lib is rustorch else lib.sparse_coo_tensor(index, [1.0, 2.0], (2, 1), check_invariants=True))
    for bad in (([0, 3], [0]), ([1, 1], [0]), ([0, 1], [5])):
        both_fail(lambda lib: lib.sparse_csr_tensor(*bad, [1.0], (1, 2), check_invariants=True))
    both_fail(lambda lib: make(lib, "coo") + lib.tensor(B))
    both_fail(lambda lib: make(lib, "coo") ** 0)
    both_fail(lambda lib: make(lib, "coo").view(24))
    both_fail(lambda lib: make(lib, "coo").numpy(), TypeError, RuntimeError)
    both_fail(lambda lib: make(lib, "uncoalesced").indices())
    both_fail(lambda lib: make(lib, "uncoalesced").values())
    both_fail(lambda lib: make(lib, "csr")._indices())
    both_fail(lambda lib: make(lib, "coo").crow_indices())
    both_fail(lambda lib: make(lib, "coo") @ lib.ones(5, 2, dtype=lib.float64))
    both_fail(lambda lib: make(lib, "coo") @ lib.ones(6, 2))


@pytest.mark.parametrize("name", ("exp", "cos", "softmax", "isfinite", "isreal", "cumsum", "sort", "max", "mean", "log", "nansum", "logsumexp", "std", "reshape"))
def test_functions_that_need_the_zeros_fail(name):
    arguments = {"softmax": (1,), "cumsum": (0,), "logsumexp": (0,), "reshape": ((24,),)}.get(name, ())
    for kind in ("coo", "csr"):
        with pytest.raises((RuntimeError, ValueError)):
            getattr(rustorch, name)(make(rustorch, kind), *arguments)


def test_positions_that_a_program_breaks_later():
    x = rustorch.eye(3).to_sparse()
    x._indices()[0, 0] = 7
    y = rustorch.eye(3).to_sparse_csr()
    y.crow_indices()[1] = 7
    z = rustorch.eye(3).to_sparse_csr()
    z.col_indices()[1] = -7
    for broken in (x, y, z):
        for function in (rustorch.Tensor.to_dense, lambda broken: broken @ rustorch.ones(3)):
            with pytest.raises((ValueError, IndexError)):
                function(broken)


@pytest.mark.parametrize("dtype", ("float64", "int32", "float32"))
def test_text(dtype):
    want, found = (repr(lib.zeros(2, 2, dtype=getattr(lib, dtype)).to_sparse()) for lib in LIBRARIES)
    assert want == found


def test_programs_can_write_to_the_values():
    def changed(lib):
        x = make(lib, "coo")
        x.values().mul_(2)
        y = make(lib, "coo")
        y._values()[0] = 9.0
        z = lib.ones(3, 3).to_sparse()
        z.sparse_resize_((4, 5), 2, 0)
        return [x, y, z]

    agree(changed)


def test_out():
    def outs(lib, function, *layouts):
        return [function(lib.zeros(0, dtype=lib.float64) if kind == "strided" else lib.sparse_coo_tensor(size=(0, 0), dtype=lib.float64)) for kind in layouts]

    def results(lib):
        a, b, dense = make(lib, "coo"), make(lib, "coo", B), lib.tensor(DENSE)
        found = outs(lib, lambda out: [lib.add(lib.tensor(B), a, out=out), out], "strided")
        found += outs(lib, lambda out: [lib.mm(a, dense, out=out), out], "strided")
        found += outs(lib, lambda out: [lib.matmul(a, dense, out=out), out], "strided")
        found += outs(lib, lambda out: [lib.addmm(lib.ones(4, 3, dtype=lib.float64), a, dense, out=out), out], "strided")
        for function in (lib.neg, lib.sin, lambda x, out: lib.mul(x, 2, out=out), lambda x, out: lib.add(x, b, out=out), lambda x, out: lib.sub(x, b, out=out), lambda x, out: lib.pow(x, 2, out=out)):
            found += outs(lib, lambda out: [function(a, out=out), out], "coo")  # noqa: B023
        return found

    agree(results)
    both_fail(lambda lib: lib.neg(make(lib, "coo"), out=lib.zeros(4, 6, dtype=lib.float64)))
    both_fail(lambda lib: lib.mm(make(lib, "coo"), lib.tensor(DENSE), out=make(lib, "coo")))


@pytest.mark.parametrize("options", [{}, {"momentum": 0.9}, {"momentum": 0.9, "nesterov": True}, {"maximize": True}])
@pytest.mark.parametrize("kind", ["coo", "uncoalesced"])
def test_sparse_parameters(kind, options):
    results = []
    for lib in LIBRARIES:
        parameter = lib.nn.Parameter(make(lib, kind))
        optimizer = lib.optim.SGD([parameter], lr=0.1, **options)
        steps = []
        for _ in range(3):
            optimizer.zero_grad()
            (lib.sparse.mm(parameter, lib.tensor(DENSE)) ** 2).sum().backward()
            optimizer.step()
            steps.append(parameter.detach().to_dense().numpy())
        assert parameter.is_leaf and parameter.requires_grad
        results.append(steps)
    numpy.testing.assert_allclose(results[1], results[0], rtol=1e-9, atol=1e-12)
    values = rustorch.nn.Parameter(make(rustorch, "csr"))
    values.grad = make(rustorch, "csr")
    with pytest.raises((RuntimeError, ValueError), match="coo"):
        rustorch.optim.SGD([values], lr=0.1).step()


def test_the_gradient_of_a_tensor_that_is_not_coalesced():
    leaf = make(rustorch, "uncoalesced").requires_grad_()
    scaler = rustorch.amp.GradScaler("cpu", init_scale=1024.0)
    scaler.scale(leaf.to_dense().sum()).backward()
    before = leaf.grad.to_dense()
    for change in (lambda x: x.mul_(2), lambda x: x.zero_(), lambda x: x.neg_()):
        with pytest.raises(RuntimeError, match="copy"):
            change(leaf.grad)
    scaler.unscale_(rustorch.optim.SGD([leaf], lr=1.0))
    assert rustorch.equal(leaf.grad.to_dense() * 1024, before) and before.max() == 1024
    leaf.grad = leaf.grad * 2
    assert rustorch.equal(leaf.grad.to_dense() * 512, before)
    with pytest.raises(RuntimeError, match="positions"):
        leaf.grad = rustorch.ones(4, 6, dtype=rustorch.float64).to_sparse()
    both_fail(lambda lib: setattr(make(lib, "coo").requires_grad_(), "grad", lib.ones(4, 6, dtype=lib.float64)))


def test_shapes_and_leaves_that_change():
    def results(lib):
        leaf = make(lib, "coo").requires_grad_()
        leaf.detach_()
        model, other = lib.nn.Module(), lib.nn.Module()
        model.register_buffer("mask", make(lib, "coo"))
        other.register_buffer("mask", make(lib, "coo", B))
        other.load_state_dict(model.state_dict())
        return [leaf, other.mask]

    agree(results)
    # Turning one tensor leaves the other one alone. PyTorch changes the positions of both, but only one shape.
    weight, gradient = rustorch.zeros(4, 6, dtype=rustorch.float64, requires_grad=True), make(rustorch, "coo")
    weight.grad = gradient
    gradient.t_()
    numpy.testing.assert_array_equal(weight.grad.to_dense().numpy(), A)
    numpy.testing.assert_array_equal(gradient.to_dense().numpy(), A.T)
    # A leaf that got new values without recording can still tell which tensor it is.
    leaf = make(rustorch, "coo").requires_grad_()
    with rustorch.no_grad():
        leaf.mul_(2)
    leaf.to_dense().sum().backward()
    assert rustorch.equal(leaf.grad.to_dense(), (leaf.detach().to_dense() != 0).double())


def test_a_small_file_cannot_ask_for_much_memory():
    parts = torch.arange(50_000)[None], torch.ones(50_000), torch.Size([50_000]), True
    for repeated, indices in ((400, parts[0]), (1, parts[0].int())):
        file = io.BytesIO()
        torch.save([Damaged(torch.sparse_coo, (indices, *parts[1:])) for _ in range(repeated)], file)
        file.seek(0)
        with pytest.raises((RuntimeError, pickle.UnpicklingError), match="too much|int64"):
            rustorch.load(file)


def test_a_list_that_contains_itself_is_an_error():
    """From the first sparse tensor on, all functions look for others in their arguments."""
    rustorch.eye(2).to_sparse()
    nested = []
    nested.append(nested)
    with pytest.raises(ValueError):
        rustorch.zeros(2, 2)[0, nested]
