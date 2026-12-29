"""`rustorch.linalg` and the older names, compared with PyTorch: results, gradients, options and errors."""

import math

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
SHAPES = ((5, 5), (7, 3), (3, 7), (2, 6, 4), (2, 4, 6), (1, 4), (4, 1), (40, 40), (60, 20))


def numbers(*shape, seed=0):
    return numpy.random.default_rng(seed).standard_normal(shape)


SQUARE = numbers(5, 5)
POSITIVE = SQUARE @ SQUARE.T + numpy.eye(5)


def run(lib, function, inputs, gradients):
    tensors = [lib.tensor(value, requires_grad=gradients) for value in inputs]
    results = list(function(lib, *tensors))
    parts = [part for part in results if part.requires_grad]
    if gradients:
        weights = [lib.tensor(numpy.cos(numpy.arange(part.numel()) * 1.3 + place).reshape(tuple(part.shape))) for place, part in enumerate(parts)]
        sum((part * weight).sum() for part, weight in zip(parts, weights)).backward()
        results += [value.grad for value in tensors]
    return [part.detach().numpy() for part in results]


def agree(function, *inputs, gradients=True, tolerance=1e-7):
    wanted, found = (run(lib, function, inputs, gradients) for lib in LIBRARIES)
    assert len(wanted) == len(found)
    for want, result in zip(wanted, found):
        assert (want.shape, want.dtype) == (result.shape, result.dtype)
        numpy.testing.assert_allclose(result, want, rtol=tolerance, atol=tolerance)


def signed(vectors, *others):
    """Vectors have no fixed sign: here, the largest number of each column of the first matrix is positive."""
    known = vectors.detach()
    signs = known.gather(-2, known.abs().argmax(-2, True)).sign()
    return [vectors * signs, *(other * signs for other in others)]


def signed_svd(lib, x, full=False):
    U, S, Vh = lib.linalg.svd(x, full_matrices=full)
    k = S.shape[-1]
    return [S, *signed(U[..., :k], Vh[..., :k, :].mT)]


@pytest.mark.parametrize("shape", SHAPES)
def test_any_shape(shape):
    x = numbers(*shape)
    agree(signed_svd, x, tolerance=1e-6)
    agree(lambda lib, x: [lib.linalg.svdvals(x), lib.linalg.matrix_rank(x)], x)
    agree(lambda lib, x: [lib.linalg.pinv(x)], x)
    agree(lambda lib, x: lib.linalg.qr(x), x)
    agree(lambda lib, x: [*lib.linalg.qr(x, "complete"), *lib.geqrf(x), lib.linalg.qr(x, "r")[1]], x, gradients=False)
    agree(lambda lib, x: [*lib.linalg.lu(x), *lib.lu(x)], x)
    for order in ("fro", "nuc", 1, -1, 2, -2, math.inf, -math.inf):
        agree(lambda lib, x: [lib.linalg.matrix_norm(x, order), lib.linalg.matrix_norm(x, order, keepdim=True)], x)
    for driver in ("gels", "gelsy", "gelsd", "gelss"):
        agree(lambda lib, x, y: lib.linalg.lstsq(x, y, driver=driver), x, numbers(*shape[:-1], 2, seed=1))
    m, n = shape[-2:]
    U, S, Vh = rustorch.linalg.svd(rustorch.tensor(x))
    assert (U.shape[-1], Vh.shape[-2]) == (m, n)
    for vectors in (U, Vh):
        assert rustorch.allclose(vectors @ vectors.mT, rustorch.eye(vectors.shape[-1], dtype=rustorch.float64), atol=1e-12)
    assert rustorch.allclose((U[..., : S.shape[-1]] * S.unsqueeze(-2)) @ Vh[..., : S.shape[-1], :], rustorch.tensor(x), atol=1e-12)


@pytest.mark.parametrize("name", ["float32", "float64"])
def test_dtypes_and_batches(name):
    x = numbers(3, 2, 4, 4).astype(name)
    tolerance = 2e-3 if name == "float32" else 1e-7
    agree(lambda lib, x: [lib.linalg.inv(x), lib.linalg.det(x), *lib.linalg.slogdet(x), lib.linalg.matrix_exp(x)], x, tolerance=tolerance)
    agree(lambda lib, x, y: [lib.linalg.solve(x, y)], x, numbers(4, 3).astype(name), tolerance=tolerance)
    agree(lambda lib, x: [lib.linalg.eigvalsh(x)], x, tolerance=tolerance)


def test_systems_of_equations():
    for left in (True, False):
        agree(lambda lib, x, y: [lib.linalg.solve(x, y, left=left)], SQUARE, numbers(3, 5, 5))
        for first in (True, False):
            agree(lambda lib, x, y: [lib.linalg.lu_solve(*lib.linalg.lu_factor(x), y, left=left, adjoint=first)], SQUARE, numbers(5, 5, seed=2))
            agree(lambda lib, x, y, z: [lib.ormqr(x, z, y, left, first)], numbers(5, 3), numbers(5, 5), numbers(3))
            for unit in (True, False):
                agree(
                    lambda lib, x, y: [lib.linalg.solve_triangular(x, y, upper=first, left=left, unitriangular=unit)], POSITIVE, numbers(2, 5, 5)
                )
    agree(lambda lib, x, y: [lib.linalg.solve(x, y)], SQUARE, numbers(5))
    agree(lambda lib, x, y: [lib.linalg.solve(x, y)], numbers(3, 4, 4), numbers(3, 4))
    agree(lambda lib, x, y: lib.triangular_solve(y, x, upper=False, transpose=True), POSITIVE, numbers(5, 2))
    agree(lambda lib, x, y: [lib.linalg.householder_product(x, y)], numbers(5, 3), numbers(3))
    for upper in (True, False):
        agree(lambda lib, x: [lib.linalg.cholesky(x, upper=upper), lib.cholesky(x, upper)], POSITIVE)
        # PyTorch also gives a gradient to the half of the triangle that nothing reads.
        part = lambda x: x.triu() if upper else x.tril()  # noqa: E731
        agree(lambda lib, x, y: [lib.cholesky_inverse(part(x), upper), lib.cholesky_solve(y, part(x), upper)], POSITIVE, numbers(5, 2))
    for seed in range(20):
        # Half of the numbers are 0, so that LDL needs its pairs of pivots.
        x = numbers(7, 7, seed=seed) * (numbers(7, 7, seed=seed + 100) > 0)
        agree(lambda lib, x, y: (lambda parts: [*parts, lib.linalg.ldl_solve(*parts, y)])(lib.linalg.ldl_factor(x)), x + x.T, numbers(7, 2), gradients=False, tolerance=1e-6)


def test_eigenvalues_and_powers():
    for half in ("L", "U"):
        agree(lambda lib, x: (lambda values, vectors: [values, *signed(vectors)])(*lib.linalg.eigh(x, half)), SQUARE)
        agree(lambda lib, x: [lib.linalg.eigvalsh(x, half)], SQUARE)
    # Equal values are only a problem for gradients of the vectors.
    agree(lambda lib, x: [lib.linalg.eigvalsh(x), lib.linalg.svdvals(x)], numpy.eye(4))
    for power in (-3, -1, 0, 1, 5):
        agree(lambda lib, x: [lib.linalg.matrix_power(x, power)], SQUARE)
    scales = numpy.array([0.01, 1, 9])[:, None, None]
    agree(lambda lib, x: [lib.matrix_exp(x)], numbers(3, 4, 4) * scales)
    for p in (None, 2, -2, "nuc"):
        agree(lambda lib, x: [lib.linalg.cond(x, p)], SQUARE)
    for p in ("fro", 1, -1, math.inf, -math.inf):  # PyTorch fails for their gradients.
        agree(lambda lib, x: [lib.linalg.cond(x, p)], SQUARE, gradients=False)


def test_singular_matrices():
    low = numbers(6, 2) @ numbers(2, 4)
    agree(lambda lib, x: [lib.linalg.pinv(x), lib.linalg.matrix_rank(x)], low, gradients=False)
    for driver in ("gelsy", "gelsd", "gelss"):
        agree(lambda lib, x, y: list(lib.linalg.lstsq(x, y, driver=driver))[:3], low, numbers(6, 3), gradients=False)
    agree(lambda lib, x: [lib.det(x)], numpy.zeros((3, 3)))
    # The derivative of 1 * 2 * 3 * a * 5 is 30. PyTorch 2.9.1 returns 0.
    x = rustorch.tensor([1.0, 2.0, 3.0, 0.0, 5.0]).diag().requires_grad_()
    rustorch.det(x).backward()
    assert rustorch.allclose(x.grad, rustorch.tensor([0.0, 0.0, 0.0, 30.0, 0.0]).diag())
    for lib in LIBRARIES:
        assert [int(code) for code in lib.linalg.inv_ex(lib.zeros(2, 3, 3)).info] == [1, 1]
        assert int(lib.linalg.cholesky_ex(-lib.eye(3)).info) == 1
        assert lib.linalg.cond(lib.zeros(3, 3), 1) == math.inf
    for name in ("eigh", "eigvalsh", "svd", "svdvals"):
        with pytest.raises(rustorch.linalg.LinAlgError, match="failed to converge"):
            getattr(rustorch.linalg, name)(rustorch.full((3, 3), math.nan))


def test_matrices_of_low_rank():
    """What rounding leaves of them in the first steps gets smaller and smaller."""
    for name, limit in (("float32", 1e-5), ("float64", 1e-13)):
        for shape in ((20, 20), (100, 100), (150, 90), (90, 150)):
            x = rustorch.full(shape, 0.1, dtype=getattr(rustorch, name))
            for vectors in (rustorch.linalg.qr(x).Q, rustorch.linalg.svd(x, False).U, rustorch.linalg.svd(x, False).Vh.mT):
                one = rustorch.eye(vectors.shape[1], dtype=x.dtype)
                assert float((vectors.mT @ vectors - one).abs().max()) < limit
        for x in (numpy.ones((300, 300)), (lambda half: half @ half.T)(1.0 * (numbers(200, 2) > 0))):
            values, vectors = rustorch.linalg.eigh(rustorch.tensor(x.astype(name)))
            numpy.testing.assert_allclose((vectors * values @ vectors.mT).numpy(), x, atol=limit * 300)
            numpy.testing.assert_allclose(rustorch.linalg.eigvalsh(rustorch.tensor(x.astype(name))).numpy(), values.numpy(), atol=limit * 300)


def test_eigenvalues_that_need_many_rounds():
    for seed in (0, 32, 40, 56, 61, 77, 83):  # With a limit of 100 rounds for each value, these failed.
        a, b, c, d = numbers(4, 240, seed=seed)
        x = numpy.outer(a, b) + numpy.outer(c, d)
        numpy.testing.assert_allclose(rustorch.linalg.eigvalsh(rustorch.tensor(x + x.T)).numpy(), numpy.linalg.eigvalsh(x + x.T), atol=1e-11)


def test_numbers_that_are_not_finite():
    """Without PyTorch: what it does with them depends on the system, up to an internal error."""
    lost = rustorch.tensor([[0.0, 1.0], [math.nan, 1.0]])
    for result in (rustorch.linalg.det(lost), rustorch.linalg.slogdet(lost).logabsdet, rustorch.linalg.inv(lost)):
        assert bool(result.isnan().all())
    one, y = rustorch.eye(3, dtype=rustorch.float64), rustorch.tensor(numbers(3, 3, 2))
    solution = rustorch.linalg.lstsq(rustorch.stack([one, one * math.nan, one]), y).solution
    assert bool(solution[1].isnan().all())
    assert rustorch.allclose(solution[::2], y[::2])


def test_names_of_arguments():
    x, y = POSITIVE, numbers(5, 5)
    agree(lambda lib, x: [getattr(lib.linalg, name)(input=x) for name in ("cholesky", "matrix_exp", "matrix_norm", "norm", "vector_norm", "pinv", "eigvalsh", "cond")], x)
    agree(lambda lib, x: [getattr(lib.linalg, name)(A=x) for name in ("det", "inv")] + [getattr(lib, name)(input=x) for name in ("det", "inverse", "matrix_exp")], x)
    agree(lambda lib, x, y: [lib.linalg.lstsq(input=x, b=y).solution, lib.linalg.tensorsolve(input=x, other=y[0])], x, y)
    agree(lambda lib, x, y: [lib.linalg.solve_triangular(input=x, B=y, upper=True), lib.triangular_solve(input=y, A=x).solution], x, y)
    agree(lambda lib, x, y: [lib.cholesky_solve(input=y, input2=x.tril()), lib.cholesky_inverse(input=x.tril())], x, y)
    agree(lambda lib, x, y: [lib.orgqr(input=y, input2=x[0]), lib.ormqr(input=y, input2=x[0], input3=x)], x, y)


def test_empty_matrices():
    empty = numpy.zeros((0, 0))
    agree(lambda lib, x: [lib.det(x), *lib.linalg.slogdet(x), lib.linalg.inv(x), *lib.linalg.svd(x), *lib.linalg.eigh(x), *lib.linalg.qr(x)], empty, gradients=False)
    for shape in ((0, 3), (3, 0), (0, 2, 2), (2, 0, 3)):
        agree(lambda lib, x: [*lib.linalg.svd(x), *lib.linalg.svd(x, False), *lib.linalg.qr(x), *lib.linalg.lu(x), lib.linalg.pinv(x)], numpy.zeros(shape), gradients=False)


def test_products_and_norms():
    agree(lambda lib, a, b, c: [lib.linalg.multi_dot([a, b, c])], numbers(3), numbers(3, 4), numbers(4))
    agree(lambda lib, x: [lib.linalg.tensorinv(x)], numbers(2, 3, 6))
    agree(lambda lib, x, y: [lib.linalg.tensorsolve(x, y), lib.linalg.tensorsolve(x.movedim(2, 0), y, dims=(0,))], numbers(2, 3, 6), numbers(2, 3))
    agree(lambda lib, x: [lib.linalg.vander(x, N=4), lib.linalg.vander(x)], numbers(3))
    agree(lambda lib, x, y: [lib.linalg.vecdot(x, y), lib.linalg.vecdot(x, y, dim=0)], SQUARE, POSITIVE)
    agree(lambda lib, x, y: [lib.linalg.cross(x, y)], numbers(4, 3), numbers(1, 3))
    for order in (None, "fro", "nuc", 1, 2, math.inf):
        agree(lambda lib, x: [lib.linalg.norm(x, order), lib.linalg.norm(x, order, dim=(0, 1), keepdim=True)], SQUARE)
    for order in (None, 0.5, 1, 2, 3, math.inf):
        agree(lambda lib, x: [lib.linalg.norm(x, order, dim=1), lib.linalg.vector_norm(x, 2 if order is None else order)], SQUARE)


def test_approximations():
    low = numbers(20, 4) @ numbers(4, 12)
    for x in (low, low.T):
        agree(
            lambda lib, x: [(lambda U, S, V: (U * S) @ V.mT)(*(lib.manual_seed(2), lib.svd_lowrank(x, q=4))[1])], x, gradients=False
        )
        agree(lambda lib, x: [(lib.manual_seed(2), lib.pca_lowrank(x, q=4))[1][1]], x, gradients=False)
    x = numbers(12, 12) @ numbers(12, 12).T
    values, vectors = rustorch.lobpcg(rustorch.tensor(x), 2, B=2 * rustorch.eye(12, dtype=rustorch.float64))
    numpy.testing.assert_allclose(values.numpy(), numpy.linalg.eigvalsh(x)[::-1][:2] / 2)
    numpy.testing.assert_allclose(x @ vectors.numpy(), 2 * vectors.numpy() * values.numpy(), atol=1e-9)


ERRORS = {
    "singular": lambda lib, x: lib.linalg.inv(lib.stack([x, x * 0])), "not positive": lambda lib, x: lib.linalg.cholesky(-x @ x.T),
    "no solution": lambda lib, x: lib.linalg.solve(x * 0, x), "zero pivot": lambda lib, x: lib.linalg.lu_factor(x * 0),
    "rectangular": lambda lib, x: lib.linalg.inv(x[:2]), "vector": lambda lib, x: lib.linalg.svd(x[0]), "half": lambda lib, x: lib.linalg.inv(x.half()),
    "integers": lambda lib, x: lib.linalg.matrix_exp(x.int()), "triangle": lambda lib, x: lib.linalg.eigvalsh(x, "X"), "mode": lambda lib, x: lib.linalg.qr(x, "x"),
    "sizes": lambda lib, x: lib.linalg.solve(x, x[:2]), "dtypes": lambda lib, x: lib.linalg.solve(x, x.float()), "driver": lambda lib, x: lib.linalg.lstsq(x, x, driver="x"),
    "no pivots": lambda lib, x: lib.linalg.lu_factor(x, pivot=False), "norm": lambda lib, x: lib.linalg.matrix_norm(x, 3), "cond": lambda lib, x: lib.linalg.cond(x[:2], 1),
    "pivots": lambda lib, x: lib.linalg.lu_solve(x, lib.tensor([1, 2, 3, 4, 9]).int(), x), "power": lambda lib, x: lib.linalg.matrix_power(x[:2], 2),
    "one matrix": lambda lib, x: lib.linalg.multi_dot([x]), "cross": lambda lib, x: lib.linalg.cross(x, x), "tensorinv": lambda lib, x: lib.linalg.tensorinv(x[:2], 1),
    "reflections": lambda lib, x: lib.linalg.householder_product(x[:2], x[0, :2]), "rank": lambda lib, x: lib.linalg.matrix_rank(x[0]), "q": lambda lib, x: lib.pca_lowrank(x, 9),
    "unpacked": lambda lib, x: lib.lu_unpack(x, lib.tensor([1, 2, 3, 4, 9]).int()), "zero": lambda lib, x: lib.cholesky_inverse(lib.stack([lib.eye(2), lib.eye(2) * 0])),
    "batches": lambda lib, x: lib.linalg.lstsq(x, lib.stack([x, x])), "dimensions": lambda lib, x: lib.linalg.norm(lib.ones(2, 2, 2), dim=(0, 1, 2)),
    "nuclear": lambda lib, x: lib.ones(2, 2, 2).norm("nuc"), "whole numbers": lambda lib, x: lib.linalg.vector_norm(x.int(), dtype=lib.float32),
    "bool": lambda lib, x: lib.linalg.vander(x > 0), "old sizes": lambda lib, x: lib.cholesky_solve(x[:3], x), "old dtypes": lambda lib, x: lib.triangular_solve(x.float(), x),
    "factors": lambda lib, x: lib.ormqr(x, x[0, :2], x), "rows": lambda lib, x: lib.ormqr(x[:, :3], x[0, :3], x[:2]),
}


@pytest.mark.parametrize("name", ERRORS)
def test_errors(name):
    messages = []
    for lib in LIBRARIES:
        with pytest.raises((RuntimeError, ValueError)) as error:
            ERRORS[name](lib, lib.tensor(SQUARE))
        messages.append((isinstance(error.value, lib.linalg.LinAlgError), str(error.value)))
    assert messages[0] == messages[1]


def test_results_have_names_and_own_memory():
    x = rustorch.tensor(POSITIVE, requires_grad=True)
    result = rustorch.linalg.eigh(x)
    assert result._fields == ("eigenvalues", "eigenvectors") and result.eigenvalues is result[0]
    assert rustorch.svd(x)._fields == ("U", "S", "V") and rustorch.linalg.svd(x)._fields == ("U", "S", "Vh")
    # Changes after the computation do not reach the values that the gradient needs.
    gradients = []
    for change in (False, True):
        x = rustorch.tensor(POSITIVE, requires_grad=True)
        Q, R = rustorch.linalg.qr(x)
        loss = Q.sum() + R.sum()
        if change:
            with rustorch.no_grad():
                x.zero_()
                Q.zero_()
        loss.backward()
        gradients.append(x.grad.tolist())
    assert gradients[0] == gradients[1]
    out = rustorch.zeros(5, 5, dtype=rustorch.float64)
    assert rustorch.linalg.inv(rustorch.tensor(POSITIVE), out=out) is out and rustorch.allclose(out @ rustorch.tensor(POSITIVE), rustorch.eye(5, dtype=rustorch.float64))


@pytest.mark.parametrize("shape", [(5, 5), (7, 3), (3, 7)])
@pytest.mark.parametrize("name", [None, "matrix_exp", "cayley", "householder"])
def test_orthogonal_weights(shape, name):
    for based in (True, False) if name in (None, "householder") and shape != (5, 5) else (True,):
        results = []
        for lib in LIBRARIES:
            layer = lib.nn.Linear(shape[1], shape[0], bias=False, dtype=lib.float64)
            with lib.no_grad():
                layer.weight.copy_(lib.tensor(numbers(*shape)))
            lib.manual_seed(5)
            lib.nn.utils.parametrizations.orthogonal(layer, "weight", name, use_trivialization=based)
            optimizer = lib.optim.SGD(layer.parameters(), lr=0.1)
            weights = [layer.weight.detach().numpy().copy()]
            for _ in range(3):
                optimizer.zero_grad()
                (layer(lib.tensor(numbers(4, shape[1], seed=2))) ** 2 * lib.arange(shape[0])).sum().backward()
                optimizer.step()
            weight = layer.weight.detach()
            weights.append(weight.numpy().copy())
            product = weight @ weight.T if shape[0] < shape[1] else weight.T @ weight
            assert lib.allclose(product, lib.eye(min(shape), dtype=lib.float64), atol=1e-12)
            results.append((weights, sorted(layer.state_dict())))
        numpy.testing.assert_allclose(results[1][0], results[0][0], atol=1e-9)
        assert results[0][1] == results[1][1]
