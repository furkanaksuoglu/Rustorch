"""Complex numbers, compared with PyTorch: results, dtypes, gradients, views, layers, optimizers, files and errors."""

import cmath
import operator
import pickle

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
RANDOM = numpy.random.default_rng(0)
Z, W = (RANDOM.normal(size=(3, 4)) + 1j * RANDOM.normal(size=(3, 4)) for _ in range(2))
SQUARE = RANDOM.normal(size=(2, 3, 3)) + 1j * RANDOM.normal(size=(2, 3, 3))
REAL = RANDOM.normal(size=(3, 4))
IMAGE = RANDOM.normal(size=(1, 2, 5, 5)) + 1j * RANDOM.normal(size=(1, 2, 5, 5))


def listed(result):
    return list(result) if isinstance(result, (tuple, list)) else [result]


def same_dtype(want, found):
    return str(want.dtype).removeprefix("torch.") == str(found.dtype).removeprefix("torch.")


def close(want, found, tolerance):
    assert want.shape == found.shape and want.dtype == found.dtype
    numpy.testing.assert_allclose(found, want, rtol=tolerance, atol=tolerance)


def agree(function, *inputs, dtype=None, gradients=True, tolerance=1e-9):
    """The same results in both libraries, and the same gradients of a real number that depends on all of them."""
    outcomes = []
    for lib in LIBRARIES:
        tensors = [lib.tensor(value) if dtype is None else lib.tensor(value).to(getattr(lib, dtype) if value.dtype.kind == "c" else lib.float32) for value in inputs]
        tensors = [tensor.requires_grad_(gradients) for tensor in tensors]
        results = listed(function(lib, *tensors))
        parts = [part for part in results if part.requires_grad]
        if gradients:
            loss = 0
            for place, part in enumerate(parts):
                weight = numpy.cos(numpy.arange(part.numel()) + place).reshape(tuple(part.shape))
                loss = loss + (part * lib.tensor(weight * (1 + 0.5j) if part.is_complex() else weight).to(part.dtype)).real.sum()
            loss.backward()
            results += [tensor.grad for tensor in tensors]
        outcomes.append([part.detach().resolve_conj().numpy() for part in results])
    assert len(outcomes[0]) == len(outcomes[1])
    for want, found in zip(*outcomes):
        close(want, found, tolerance)


FUNCTIONS = {
    "arithmetic": lambda lib, z, w: [z + w, z - w, z * w, z / w, -z, z * 2, z * 2j, 1j - z, 2 / z, z + 1, z**2, z**0.5, z**w, 2**z, (1 + 1j) ** z],
    "mixed": lambda lib, z, x: [z * x, x * z, x / z, z / x, x + z, z.real * x, z.pow(x)],
    "parts": lambda lib, z: [z.real, z.imag, z.abs(), z.angle(), z.conj(), z.sgn(), lib.view_as_real(z), z.mH, z.adjoint(), z.conj_physical()],
    "made": lambda lib, x, y: [lib.complex(x, y), lib.polar(x.abs(), y), lib.view_as_complex(lib.stack([x, y], -1))],
    "exponents": lambda lib, z: [z.exp(), z.exp2(), z.expm1(), z.log(), z.log2(), z.log10(), z.log1p(), z.sqrt(), z.rsqrt(), z.square(), z.reciprocal()],
    "angles": lambda lib, z: [z.sin(), z.cos(), z.tan(), z.sinh(), z.cosh(), z.tanh(), z.sigmoid(), z.sinc()],
    "inverses": lambda lib, z: [z.asin(), z.acos(), z.atan(), z.asinh(), z.acosh(), z.atanh()],
    "sums": lambda lib, z: [z.sum(), z.sum(0), z.mean(1, True), z.prod(), z.prod(0), z.cumsum(1), z.cumprod(0), z.var(), z.std(1), z.var(0, correction=0), z.logsumexp(0).exp()],
    "norms": lambda lib, z: [z.norm(), z.norm(1), z.norm(3, 0), z.norm(float("inf")), lib.linalg.vector_norm(z, 2, 1), lib.dist(z, z * 2), lib.nn.functional.normalize(z)],
    "products": lambda lib, z, w: [z @ w.mT, lib.vdot(z[0], w[0]), lib.dot(z[0], w[0]), lib.linalg.vecdot(z, w), lib.einsum("ij,kj->ik", z, w.conj()), lib.kron(z, w), lib.outer(z[0], w[1]), lib.tensordot(z, w, 2)],
    "shapes": lambda lib, z, w: [lib.cat([z, w]), z.t(), z.reshape(2, 6), z.flip(0), z.roll(1, 0), z.tril(), z.diagonal(), z[1:, ::2], z.unfold(1, 2, 1), z.repeat(2, 1), lib.trapezoid(z), lib.diff(z)],
    "choices": lambda lib, z, w: [z.masked_fill(lib.eye(3, 4).bool(), 2j), z.index_select(0, lib.tensor([2, 0])), z.gather(1, lib.tensor([[1, 0], [2, 2], [3, 3]])), lib.lerp(z, w, 0.3), lib.addcmul(z, z, w, value=1j), z.index_add(0, lib.tensor([0, 0, 1]), w)],
    "layers": lambda lib, z, w: [lib.nn.functional.linear(z, w), lib.nn.functional.l1_loss(z, w), lib.nn.functional.tanhshrink(z), lib.nn.functional.pad(z, (1, 2)), lib.cov(z), lib.corrcoef(z)],
}
INPUTS = {"mixed": (Z, REAL), "made": (REAL, REAL + 1), **dict.fromkeys(("arithmetic", "products", "shapes", "choices", "layers"), (Z, W))}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions(name):
    inputs = INPUTS.get(name, (Z,))
    agree(FUNCTIONS[name], *inputs)
    agree(FUNCTIONS[name], *inputs, dtype="complex64", tolerance=2e-4)


def test_convolutions():
    kernel, line = IMAGE[:, :, :2, :3], IMAGE[0, :, :, :3]
    agree(lambda lib, x, k: [lib.nn.functional.conv2d(x, k, padding=1, stride=2), lib.nn.functional.conv_transpose2d(x, k.transpose(0, 1).expand(2, 2, 2, 3))], IMAGE, kernel)
    agree(lambda lib, x, k: [lib.nn.functional.conv1d(x[0], k, padding=1)], IMAGE, line)
    agree(lambda lib, x: [lib.nn.functional.adaptive_avg_pool2d(x, 1)], IMAGE)


def test_dtypes_of_results():
    dtypes = ("bool", "int32", "int64", "bfloat16", "float32", "float64", "complex64", "complex128")
    for first in dtypes:
        for second in ("complex64", "complex128"):
            for shape in ((2,), ()):
                results = [lib.ones(2, dtype=getattr(lib, first)) * lib.ones(shape, dtype=getattr(lib, second)) for lib in LIBRARIES]
                assert same_dtype(*results), (first, second, shape)
        assert same_dtype(*(lib.ones(2, dtype=getattr(lib, first)) + 1j for lib in LIBRARIES)), first
        for other in dtypes:
            kinds = [lib.can_cast(getattr(lib, first), getattr(lib, other)) for lib in LIBRARIES]
            assert kinds[0] == kinds[1], (first, other)
    for lib in LIBRARIES:
        assert lib.tensor([1j]).dtype == lib.complex64 and lib.tensor([1j, 2, True]).tolist() == [1j, 2, 1]
        assert lib.complex64.is_complex and not lib.complex64.is_floating_point and lib.complex64.to_real() == lib.float32 and lib.float64.to_complex() == lib.complex128
        assert lib.zeros(2, dtype=lib.cfloat).element_size() == 8 and lib.zeros(1, dtype=lib.cdouble).abs().dtype == lib.float64
        assert lib.ones(2, dtype=lib.chalf).real.dtype == lib.float16
        lib.set_default_dtype(lib.float64)
        try:
            assert lib.tensor([1j]).dtype == lib.complex128
        finally:
            lib.set_default_dtype(lib.float32)


def test_numbers_and_numpy():
    for lib in LIBRARIES:
        number = lib.tensor(3 - 4j)
        assert number.item() == complex(number) == 3 - 4j and abs(number) == 5 and bool(number) and float(lib.tensor(2 + 0j)) == 2
        assert lib.full((2,), 1j).tolist() == [1j, 1j] and lib.linspace(0, 1j, 3).tolist() == [0, 0.5j, 1j] and lib.eye(2, dtype=lib.complex64).trace() == 2
        assert (lib.tensor([1j, 2]) == lib.tensor([1j, 1])).tolist() == [True, False] and lib.tensor([0j, 2]).nonzero().tolist() == [[1]]
        assert lib.isreal(lib.tensor([1j, 2])).tolist() == [False, True] and lib.is_complex(number) and not lib.is_complex(number.real)
        array = numpy.array([[1j, 2], [3, 4 - 1j]], "complex64")
        tensor = lib.from_numpy(array.copy())
        assert tensor.dtype == lib.complex64 and (tensor.numpy() == array).all() and (tensor.mH.resolve_conj().numpy() == array.conj().T).all()
        with pytest.raises(RuntimeError if lib is torch else ValueError, match="without overflow"):
            float(number)
        with pytest.warns(UserWarning, match="discards the imaginary part"):
            assert lib.tensor([1 + 2j]).to(lib.float32).tolist() == [1]


def test_views_share_memory():
    for lib in LIBRARIES:
        z = lib.zeros(2, 2, dtype=lib.complex64)
        z.real[0, 1] = 3
        z.imag = lib.ones(2, 2)
        lib.view_as_real(z)[1, 1, 0] = 7
        z.view(lib.float32)[1, 0] = 5
        assert z.tolist() == [[1j, 3 + 1j], [5 + 1j, 7 + 1j]]
        x = lib.zeros(2, 4)
        x.view(lib.complex64)[0, 1] = 3 + 4j
        lib.view_as_complex(x.reshape(2, 2, 2))[1, 0] = 1j
        assert x.tolist() == [[0, 0, 3, 4], [0, 1, 0, 0]]
        z[0] = 2
        z[1] *= 1j
        z += 1
        assert z.tolist() == [[3, 3], [5j, 7j]]
        with pytest.raises((RuntimeError, ValueError), match="can't be cast|without overflow"):
            x += 1j
        with pytest.raises((RuntimeError, ValueError), match="divisible by 2"):
            lib.zeros(3).view(lib.complex64)
    # A change that the gradients could not follow is an error.
    z = rustorch.tensor([1 + 1j, 2 - 1j], requires_grad=True) * 1
    with pytest.raises(ValueError, match="shares its memory"):
        z.real.mul_(3)


ORDERED = """x.max() x.min() x.sort() x.argsort() x.argmax() x.topk(1) x.median() x.clamp(0) x.floor() x.round() x.sign() x.unique() x>x x<1 x%2 x//2
lib.maximum(x,x) lib.fmax(x,x) lib.atan2(x,x) lib.hypot(x,x) x.erf() x.lgamma() x.relu() lib.nn.functional.gelu(x) lib.nn.functional.softmax(x,0)
lib.nn.functional.log_softmax(x,0) lib.nn.functional.max_pool1d(x[None],1) lib.nn.functional.layer_norm(x,(2,)) lib.nn.functional.mse_loss(x,x) x.cummax(0) x.kthvalue(1)
x.quantile(0.5) x.histc() lib.bucketize(x,lib.ones(1)) x&x lib.arange(0,2,dtype=lib.complex64) x.sum().backward()
lib.set_default_dtype(lib.complex64)""".split()


@pytest.mark.parametrize("text", ORDERED)
def test_meaningless_operations_are_errors(text):
    for lib in LIBRARIES:
        x = lib.tensor([1j, 2], requires_grad=text.endswith("backward()"))
        with pytest.raises((RuntimeError, ValueError, TypeError, NotImplementedError)):
            eval(text, {"lib": lib, "x": x})
        assert lib.get_default_dtype() == lib.float32


def same_vectors(vectors, *others):
    """The phase of a complex vector is not defined: here, the largest number of each column of the first matrix is positive."""
    turn = vectors.gather(-2, vectors.detach().abs().argmax(-2, True)).sgn().conj()
    return [vectors * turn, *(other * turn for other in others)]


def svd(lib, a):
    U, S, Vh = lib.linalg.svd(a, full_matrices=False)
    return [S, *same_vectors(U, Vh.mH)]


def eigh(lib, a):
    values, vectors = lib.linalg.eigh(a + a.mH)
    return [values, *same_vectors(vectors)]


def positive(lib, a):
    return a @ a.mH + 2 * lib.eye(a.shape[-1], dtype=a.dtype)


MATRICES = {
    "inverse": lambda lib, a: [lib.linalg.inv(a), lib.linalg.det(a), *lib.linalg.slogdet(a), lib.logdet(a).exp(), lib.linalg.matrix_power(a, -2)],
    "equations": lambda lib, a: [lib.linalg.solve(a, a.mT), lib.linalg.solve(a, a.mT, left=False), lib.linalg.solve_triangular(a, a.mT, upper=True), lib.linalg.lu_solve(*lib.linalg.lu_factor(a), a, adjoint=True)],
    "old equations": lambda lib, a: [lib.triangular_solve(a, a.mT, transpose=True)[0], lib.cholesky_solve(a, lib.linalg.cholesky(positive(lib, a))), lib.linalg.lstsq(a, a.mT)[0]],
    "lu": lambda lib, a: lib.linalg.lu(a)[1:],
    "cholesky": lambda lib, a: [lib.linalg.cholesky(positive(lib, a)), lib.linalg.cholesky(positive(lib, a), upper=True)],
    "qr": lambda lib, a: [*lib.linalg.qr(a), *lib.linalg.qr(a[:, :2]), *lib.linalg.qr(a[..., :2])],
    "svd": lambda lib, a: [*svd(lib, a), *svd(lib, a[:, :2]), *svd(lib, a[..., :2]), lib.linalg.svdvals(a)],
    "eigh": lambda lib, a: [*eigh(lib, a), lib.linalg.eigvalsh(a + a.mH)],
    "pinv": lambda lib, a: [lib.linalg.pinv(a[:, :2]), lib.linalg.pinv(a[..., :2]), lib.linalg.pinv(a + a.mH, hermitian=True)],
    "norms": lambda lib, a: [lib.linalg.matrix_norm(a, kind) for kind in ("fro", "nuc", 2, -2, 1, -1, float("inf"))] + [lib.linalg.cond(a), lib.linalg.norm(a, dim=(1, 2))],
    "exponential": lambda lib, a: [lib.linalg.matrix_exp(a), lib.linalg.matrix_exp(5 * a) / 1e5],
}


@pytest.mark.parametrize("name", MATRICES)
def test_matrices(name):
    agree(MATRICES[name], SQUARE, tolerance=1e-7)


def test_matrices_without_gradients():
    def factors(lib, a):
        hermitian = a + a.mH
        results = [*lib.linalg.ldl_factor(a + a.mT), *lib.linalg.ldl_factor(hermitian, hermitian=True), *lib.geqrf(a), lib.linalg.matrix_rank(a)]
        solutions = [lib.linalg.ldl_solve(*lib.linalg.ldl_factor(hermitian, hermitian=True), a, hermitian=True), lib.linalg.ldl_solve(*lib.linalg.ldl_factor(a + a.mT), a)]
        vectors, factors = lib.geqrf(a)
        solutions += [lib.linalg.householder_product(vectors, factors)] + [lib.ormqr(vectors, factors, a, left, turned) for left in (True, False) for turned in (True, False)]
        return results + solutions

    agree(factors, SQUARE, gradients=False)
    large = RANDOM.normal(size=(40, 40)) + 1j * RANDOM.normal(size=(40, 40))
    agree(factors, large, gradients=False, tolerance=1e-8)
    agree(lambda lib, a: [lib.linalg.inv(a), *lib.linalg.qr(a), *lib.linalg.lu(a), *svd(lib, a), *eigh(lib, a)], large, gradients=False, tolerance=1e-7)


def in_order(values, vectors):
    """Both libraries find the eigenvalues in an order of their own."""
    order = numpy.lexsort((values.imag.round(6), values.real.round(6)), axis=-1)
    return numpy.take_along_axis(values, order, -1), numpy.take_along_axis(vectors, order[..., None, :], -1)


@pytest.mark.parametrize("size", (1, 2, 3, 6, 40))
@pytest.mark.parametrize("kind", ("real", "complex"))
def test_eig(kind, size):
    a = RANDOM.normal(size=(2, size, size))
    a = a + 1j * RANDOM.normal(size=a.shape) if kind == "complex" else a
    outcomes = []
    for lib in LIBRARIES:
        result = lib.linalg.eig(lib.tensor(a))
        assert result.eigenvalues.dtype == lib.complex128
        values, vectors = in_order(result[0].numpy(), same_vectors(result[1])[0].resolve_conj().numpy())
        numpy.testing.assert_allclose(a @ vectors, vectors * values[..., None, :], atol=1e-11)
        alone = lib.linalg.eigvals(lib.tensor(a)).numpy()
        numpy.testing.assert_allclose(in_order(alone, vectors)[0], values, atol=1e-10)
        outcomes.append((values, vectors))
        if kind == "real":
            assert sorted(values[0].imag[values[0].imag > 0]) == sorted(-values[0].imag[values[0].imag < 0])
    for want, found in zip(*outcomes):
        close(want, found, 1e-8)


def test_gradients_of_eig():
    for a in (SQUARE, SQUARE.real):
        agree(lambda lib, a: [lib.linalg.eigvals(a).abs().sum(-1), (lib.linalg.eig(a)[1].abs() ** 2 @ lib.linalg.eig(a)[0].abs().unsqueeze(-1))], a, tolerance=1e-7)
    for lib in LIBRARIES:
        a = lib.tensor(SQUARE, requires_grad=True)
        for vectors in (lib.linalg.eig(a)[1], lib.linalg.eigh(a)[1], lib.linalg.svd(a)[0]):
            with pytest.raises(RuntimeError, match="ill-defined"):
                (vectors * lib.tensor(SQUARE)).sum().abs().backward()
        for wrong, text in ((lib.ones(2, 3), "square"), (lib.ones(2, 2) * float("nan"), "infs or NaNs"), (lib.ones(2), "at least 2")):
            with pytest.raises(RuntimeError, match=text):
                lib.linalg.eig(wrong)


CHECKED = {
    "powers": lambda z, w: (z**w, z**3, (1 + z * z).log(), z.abs(), z.angle(), z.sgn()),
    "products": lambda z, w: (z @ w, z.prod(), z.cumprod(0), (z * w.conj()).sum(), z.var()),
    "transforms": lambda z, w: (rustorch.fft.fft(z), rustorch.fft.irfft(z, n=5), rustorch.fft.rfft(w.real, n=4)),
    "equations": lambda z, w: (rustorch.linalg.solve(z, w), rustorch.linalg.det(z), *rustorch.linalg.slogdet(w)),
    "decompositions": lambda z, w: (*rustorch.linalg.qr(z), *rustorch.linalg.lu(w)[1:], rustorch.linalg.pinv(z)),
    "eigenvalues": lambda z, w: ((rustorch.linalg.eigvals(z) ** 3).sum(), rustorch.linalg.eigh(z + z.mH)[1].abs(), rustorch.linalg.svd(w)[0].abs()),
}


@pytest.mark.parametrize("name", CHECKED)
def test_derivatives(name):
    check = rustorch.autograd
    inputs = tuple(rustorch.tensor(SQUARE[place], requires_grad=True) for place in range(2))
    assert check.gradcheck(CHECKED[name], inputs, check_forward_ad=True)
    assert check.gradgradcheck(CHECKED[name], inputs, atol=1e-3)


@pytest.mark.parametrize("matrix", ("zero", "one direction", "two directions", "equal numbers"))
def test_second_derivative_of_a_singular_determinant(matrix):
    first, second = RANDOM.normal(size=(2, 4, 2)), RANDOM.normal(size=(2, 2, 4))
    matrices = {"zero": numpy.zeros((3, 3)), "one direction": numpy.ones((3, 3)), "two directions": (first @ second)[0], "equal numbers": numpy.eye(3)}
    for dtype in ("float64", "complex128"):
        a = rustorch.tensor(matrices[matrix].astype(dtype), requires_grad=True)
        assert rustorch.autograd.gradcheck(rustorch.linalg.det, (a,), check_forward_ad=True)
        assert rustorch.autograd.gradgradcheck(rustorch.linalg.det, (a,))


OPTIMIZERS = (
    ("SGD", {"momentum": 0.9, "weight_decay": 0.1, "nesterov": True}), ("Adam", {"amsgrad": True}), ("AdamW", {}), ("Adamax", {}), ("NAdam", {}), ("RAdam", {}),
    ("Adagrad", {}), ("Adagrad", {"initial_accumulator_value": 0.1}), ("Adadelta", {}), ("RMSprop", {"centered": True, "momentum": 0.5}), ("Rprop", {}), ("ASGD", {}), ("LBFGS", {}),
)


@pytest.mark.parametrize("name, options", OPTIMIZERS, ids=[name for name, _ in OPTIMIZERS])
def test_optimizers(name, options):
    outcomes = []
    for lib in LIBRARIES:
        weight, data = lib.nn.Parameter(lib.tensor(W)), lib.tensor(Z)
        optimizer = getattr(lib.optim, name)([weight], lr=0.05, **options)

        def loss():
            optimizer.zero_grad()
            value = (lib.nn.functional.linear(data, weight).abs() ** 2).sum()
            value.backward()
            return value

        for turn in range(4):
            optimizer.step(loss)
            if turn == 1 and name != "LBFGS":  # What is saved in between has to be enough.
                saved = pickle.loads(pickle.dumps(optimizer.state_dict()))
                optimizer = getattr(lib.optim, name)([weight], lr=0.05, **options)
                optimizer.load_state_dict(saved)
        kinds = {key: (tuple(value.shape), str(value.dtype).removeprefix("torch.")) for key, value in optimizer.state[weight].items() if getattr(value, "ndim", 0)}
        outcomes.append((weight.detach().numpy(), kinds))
    close(outcomes[0][0], outcomes[1][0], 1e-9)
    if name != "LBFGS":
        assert outcomes[0][1] == outcomes[1][1]


def test_layers():
    outcomes = []
    for lib in LIBRARIES:
        lib.manual_seed(3)
        linear, conv = lib.nn.Linear(4, 2, dtype=lib.complex64), lib.nn.Conv2d(2, 3, 2, dtype=lib.complex64)
        assert linear.double().weight.dtype == lib.complex64 and linear.to(lib.complex128).bias.dtype == lib.complex128
        results = [linear(lib.tensor(Z)), conv(lib.tensor(IMAGE).to(lib.complex64)), lib.rand(3, dtype=lib.complex64), lib.randn(20, dtype=lib.complex128)]
        lib.nn.init.normal_(linear.weight)
        outcomes.append([part.detach().numpy() for part in [*results, linear.weight]])
    for want, found in zip(*outcomes):
        close(want, found, 1e-6)
    for name in ("Adafactor", "Muon"):
        weight = rustorch.ones(2, 2, dtype=rustorch.complex64).requires_grad_()
        weight.abs().sum().backward()
        with pytest.raises(RuntimeError, match="complex"):
            getattr(rustorch.optim, name)([weight]).step()


def test_files(tmp_path):
    for writer, reader in (LIBRARIES, LIBRARIES[::-1], (rustorch, rustorch)):
        saved = {"z": writer.tensor(Z), "part": writer.tensor(Z).to(writer.complex64)[1:, ::2], "layer": writer.nn.Linear(2, 2, dtype=writer.complex64).state_dict()}
        writer.save(saved, tmp_path / "numbers.pt")
        loaded = reader.load(tmp_path / "numbers.pt", weights_only=True)
        for want, found in ((saved["z"], loaded["z"]), (saved["part"], loaded["part"]), (saved["layer"]["weight"], loaded["layer"]["weight"])):
            assert same_dtype(want, found) and want.tolist() == found.tolist()
    # PyTorch only marks a conjugated tensor, and leaves the numbers in the file as they were.
    torch.save(torch.tensor(Z).conj(), tmp_path / "turned.pt")
    assert rustorch.load(tmp_path / "turned.pt").tolist() == Z.conj().tolist()


def test_extreme_numbers():
    """Formulas that are only right on paper lose all digits here, or overflow."""
    numbers = [1e200 + 1e200j, 1e-200 - 1e-200j, 1 + 1e-12j, 1e-12 + 1j, -1 + 1e-14j, 700 + 1j, 1e10 + 1e-10j]
    functions = {"sqrt": cmath.sqrt, "log": cmath.log, "atan": cmath.atan, "atanh": cmath.atanh, "asinh": cmath.asinh, "acosh": cmath.acosh, "tanh": cmath.tanh, "abs": abs}
    for name, function in functions.items():
        found = getattr(rustorch.tensor(numbers, dtype=rustorch.complex128), name)()
        numpy.testing.assert_allclose(found.numpy(), [function(number) for number in numbers], rtol=1e-13)
    divided = operator.truediv(*(rustorch.tensor([number], dtype=rustorch.complex128) for number in (1e200 + 1e200j, 1e200 - 1e200j)))
    assert divided.tolist() == [1j]


@pytest.mark.parametrize("matrix", [[[1.0, 0], [1, 1]], [[1, 1e200], [1e-200, 1]], [[0, 1e-200, 1], [1e200, 0, 1], [1e-200, 1, 1e-200]]], ids=["jordan", "sizes", "more_sizes"])
def test_unusual_eigenvalues(matrix):
    want, found = (sorted(lib.linalg.eigvals(lib.tensor(matrix, dtype=lib.float64)).tolist(), key=lambda z: (round(z.real / 1e60), z.imag, z.real)) for lib in LIBRARIES)
    numpy.testing.assert_allclose(found, want, rtol=1e-9, atol=1e-9)


def test_views_of_an_odd_count_of_numbers():
    outcomes = []
    for lib in LIBRARIES:
        memory = lib.arange(7, dtype=lib.float32)
        z = lib.view_as_complex(memory[:6].reshape(3, 2))
        z *= 2
        seen = [memory.tolist()]
        memory.copy_(lib.ones(7))
        z += 1j
        seen += [memory.tolist(), z.tolist()]
        z.copy_(lib.zeros(3, dtype=lib.complex64))
        outcomes.append([*seen, memory.tolist(), lib.view_as_real(z).tolist()])
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("name", ["eigh", "eig", "svd"])
def test_phase_after_a_gradient_of_a_gradient(name):
    """A loss that depends on the phase stays an error if the same vectors had a good loss before."""
    outcomes = []
    for lib in LIBRARIES:
        x = lib.tensor(SQUARE[0] + SQUARE[0].conj().T if name == "eigh" else SQUARE[0], requires_grad=True)
        vectors, weight = getattr(lib.linalg, name)(x)[0 if name == "svd" else 1], lib.tensor(REAL[:, :3])
        (first,) = lib.autograd.grad((vectors.abs() ** 3 * weight).abs().sum(), x, create_graph=True)
        (second,) = lib.autograd.grad(first.abs().square().sum(), x, retain_graph=True)
        outcomes.append((first.detach().resolve_conj().numpy(), second.resolve_conj().numpy()))
        with pytest.raises(RuntimeError, match="ill-defined"):
            lib.autograd.grad((vectors * weight).sum().abs(), x, create_graph=True)
    for want, found in zip(*outcomes):
        close(want, found, 1e-6 * abs(want).max())


def test_sum_of_slogdet():
    agree(lambda lib, x: lib.linalg.slogdet(x)[1].sum(), SQUARE.real)
