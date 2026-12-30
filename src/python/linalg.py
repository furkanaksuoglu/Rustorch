"""`rustorch.linalg`: decompositions of matrices, equations, and their gradients.

Rust computes the decompositions. `with_formula` adds the formula of their gradient; everything else follows from its parts.
"""

import functools
import math
from collections import namedtuple

import rustorch._native as rt
from rustorch._functions import adjoint, chain_matmul, diag_embed, matrix_power, with_out
from rustorch._gradients import FREED
from rustorch._operations import TYPES, broadcast_shapes, cross as any_cross, derived, movedim, node_name, position, tracked
from rustorch._tensors import Tensor, full, inexact, kind_of_norm, is_grad_enabled, norm as any_norm, submodule, tensor

native = rt._matrix_operation


class LinAlgError(RuntimeError):
    """The numbers of a matrix do not allow this."""


FIELDS = {
    "cholesky_ex": "L info", "eig": "eigenvalues eigenvectors", "eigh": "eigenvalues eigenvectors", "inv_ex": "inverse info", "ldl_factor": "LD pivots", "ldl_factor_ex": "LD pivots info",
    "lstsq": "solution residuals rank singular_values", "lu": "P L U", "lu_factor": "LU pivots", "lu_factor_ex": "LU pivots info", "qr": "Q R",
    "slogdet": "sign logabsdet", "solve_ex": "result info", "svd": "U S Vh",
}
Results = {name: namedtuple(f"linalg_{name}", fields) for name, fields in FIELDS.items()}
OLD_FIELDS = {"geqrf": "a tau", "qr": "Q R", "svd": "U S V", "triangular_solve": "solution cloned_coefficient", "lu_unpack": "P L U", "slogdet": "sign logabsdet"}
OldResults = {name: namedtuple(name, fields) for name, fields in OLD_FIELDS.items()}


SUPPORTED = ("float32", "float64", "complex64", "complex128")


# Checks


def by(sizes):
    return " by ".join(map(str, sizes))


def check(name, *matrices, square=True, letters="AB"):
    """The errors for wrong shapes and dtypes. Only the first matrix can have to be square."""
    for letter, matrix in zip(letters, matrices):
        if matrix.ndim < 2:
            raise RuntimeError(f"{name}: The input tensor {letter} must have at least 2 dimensions.")
    first = matrices[0]
    if square and first.shape[-1] != first.shape[-2]:
        raise RuntimeError(f"{name}: A must be batches of square matrices, but they are {by(first.shape[-2:])} matrices")
    if first.dtype not in SUPPORTED:
        kind = TYPES[first.dtype][:-6]
        problem = f"Low precision dtypes not supported. Got {kind}" if inexact(first) else f"Expected a floating point or complex tensor as input. Got {kind}"
        raise RuntimeError(f"{name}: {problem}")
    for matrix in matrices[1:]:
        if matrix.dtype != first.dtype:
            kinds = [TYPES[item.dtype][:-6] for item in (first, matrix)]
            raise RuntimeError(f"{name}: Expected A and B to have the same dtype, but found A of type {kinds[0]} and B of type {kinds[1]} instead")


def check_equation(name, A, B, left):
    check(name, A, B)
    if A.shape[-1] != B.shape[-2 if left else -1]:
        raise RuntimeError(f"{name}: Incompatible shapes of A and B for the equation {'AX = B' if left else 'XA = B'} ({'x'.join(map(str, A.shape[-2:]))} and {'x'.join(map(str, B.shape[-2:]))})")


def fail(info, message, error=LinAlgError):
    """An error for the first matrix with an error code. `message` gets the function's part "(Batch element 1): " and the code."""
    if info.numel() and int(info.max()) > 0:
        place = next(place for place, code in enumerate(info.reshape(-1).tolist()) if code > 0)
        raise error(message(f"(Batch element {place}): " if info.ndim else "", int(info.reshape(-1)[place])))


def singular(name):
    return lambda batch, code: f"{name}: {batch}The diagonal element {code} is zero, the inversion could not be completed because the input matrix is singular."


def unsolvable(name):
    return lambda batch, code: f"torch.{name}: {batch}The solver failed because the input matrix is singular."


# Parts of a computation


def cut(record, shapes):
    """The results of an operation, which are one row for each matrix."""
    batch, parts, start = tuple(record.shape[:-1]), [], 0
    for shape in shapes:
        size = math.prod(shape)
        parts.append(record[..., start : start + size].reshape((*batch, *shape)))
        start += size
    return parts


def real(result):
    """A result that is real for every matrix, without the imaginary part that Rust stores with it for a complex one."""
    return result.real.contiguous() if result.is_complex() else result


def with_formula(name, function, results, inputs, backward):
    """The results of a computation without gradients, with one node for all of them.

    `backward(results, gradients, *inputs)` returns the gradient of each input. A gradient is None if nothing used that
    result. For gradients of gradients, all of these tensors have a graph, and `function(*inputs)` gives the results again."""
    if not tracked(*inputs):
        return results
    kept = [[rt._keep(value) for value in values] for values in (inputs, results)]

    def formula(gradients, retain):
        if not kept:
            raise RuntimeError(FREED)
        inputs, known = ([value() for value in values] for values in kept)
        if is_grad_enabled():
            known = function(*inputs)
        elif not retain:
            kept.clear()
        return list(backward(known, gradients, *inputs))

    # Copies, because a program can change the results in place.
    return rt._join_results([result.clone() for result in results], list(inputs), formula, node_name(f"linalg_{name}"), None)[0]


def unused(gradient):
    """Whether a gradient changes nothing. With a graph, also the number 0 does."""
    return gradient is None or not is_grad_enabled() and not gradient.any()


def or_zeros(results, gradients):
    return [rt.zeros_like(result) if gradient is None else gradient for result, gradient in zip(results, gradients)]


def constant(result, *inputs):
    """A result that does not depend on the numbers of the inputs. As in PyTorch, it still has a gradient: 0."""
    zeros = lambda gradient, _, *inputs: [rt.zeros_like(input) for input in inputs]  # noqa: E731
    return derived("linalg_constant", lambda *_: result, result, inputs, zeros, numbers="any")


def share_batch(*matrices):
    """Matrices with the same dimensions before the last two."""
    batch = broadcast_shapes(*(matrix.shape[:-2] for matrix in matrices))
    return [matrix if tuple(matrix.shape[:-2]) == tuple(batch) else matrix.expand(*batch, *matrix.shape[-2:]) for matrix in matrices]


def identity(like, rows, columns=None):
    """Identity matrices with the dtype and the batch of `like`."""
    columns = rows if columns is None else columns
    return rt.eye(rows, columns, dtype=like.dtype).expand(*like.shape[:-2], rows, columns)


def scaled(matrix, factors):
    """The columns of a matrix times these factors."""
    return matrix * factors.unsqueeze(-2)


def diagonal_of(matrix):
    return matrix.diagonal(dim1=-2, dim2=-1)


def triangular(T, B, upper, unit=False):
    """Solves `T X = B`."""
    if tracked(T, B):
        return solve_triangular(T, B, upper=upper, unitriangular=unit)
    return native("triangular", [T, B], upper, unit).reshape(tuple(B.shape))


def swapped(pivots, B, back=False):
    """The rows of `B` in the order of the pivots of an LU decomposition, or back again."""
    result = native("swap", [pivots.detach().to(B.dtype).unsqueeze(-2), B.detach()], back).reshape(tuple(B.shape))
    return derived("lu_unpack", lambda B: swapped(pivots, B, back), result, [B], lambda gradient, *_: [swapped(pivots, gradient, not back)], numbers="any")


def factorized(A):
    """LU decompositions with pivots and error codes, without gradients. The pivots are floats."""
    m, n = A.shape[-2:]
    LU, pivots, info = cut(native("lu", [A.detach()]), [(m, n), (min(m, n),), ()])
    return LU, real(pivots), real(info)


def solved(LU, pivots, B, transpose=False):
    """Solves `A X = B`, or with `transpose` the same for the adjoint of `A`, without gradients."""
    LU, B = share_batch(LU, B)
    return native("lu_solve", [LU, pivots.expand(*LU.shape[:-1]).to(LU.dtype).unsqueeze(-2), B.detach()], transpose).reshape(tuple(B.shape))


def solved_with(A, factors, B, transpose=False):
    """`solved` with the known factors of `A`, or while gradients are recorded, with an operation that has one."""
    if tracked(A, B):
        return solve_square(turned(A) if transpose else A, B)[0]
    return solved(*factors, B, transpose)


# LU, equations and determinants


def divided(M, U):
    """`M` times the inverse of the transposed upper triangle `U`."""
    return adjoint(triangular(U, adjoint(M), True))


def lu_backward(pivots, known, gradients, _):
    (LU,), (gradient,) = known, gradients
    m, n = LU.shape[-2:]
    k = min(m, n)
    lower, upper = LU[..., :k, :k].tril(-1) + identity(LU, k), LU[..., :k, :k].triu()
    for_lower, for_upper = gradient[..., :k, :k].tril(-1), gradient[..., :k, :k].triu()
    if m > n:
        below = divided(gradient[..., k:, :], upper)
        for_upper = for_upper - (adjoint(LU[..., k:, :]) @ below).triu()
    if n > m:
        beside = triangular(adjoint(lower), gradient[..., k:], True, True)
        for_lower = for_lower - (beside @ adjoint(LU[..., k:])).tril(-1)
    middle = (adjoint(lower) @ for_lower).tril(-1) + (for_upper @ adjoint(upper)).triu()
    result = divided(triangular(adjoint(lower), middle, True, True), upper)
    if m != n:
        result = rt.cat([result, below], -2) if m > n else rt.cat([result, beside], -1)
    return (swapped(pivots, result, True),)


def lu_factor_ex(A, *, pivot=True, check_errors=False):
    check("torch.linalg.lu_factor_ex", A, square=False)
    if not pivot:
        raise RuntimeError("linalg.lu_factor: LU without pivoting is not implemented on the CPU")
    LU, pivots, info = factorized(A)
    if check_errors:
        fail(info, singular_factor("torch.linalg.lu_factor_ex"), RuntimeError)
    LU = with_formula("lu_factor_ex", lambda A: lu_factor_ex(A)[:1], [LU], [A], functools.partial(lu_backward, pivots))[0]
    return Results["lu_factor_ex"](LU, pivots.int(), info.int())


def singular_factor(name):
    return lambda batch, code: (
        f"{name}: {batch}U[{code},{code}] is zero and using it on lu_solve would result in a division by zero. "
        "If you still want to perform the factorization, consider calling linalg.lu(A, pivot) or linalg.lu_factor_ex(A, pivot)"
    )


def lu_factor(A, *, pivot=True):
    LU, pivots, info = lu_factor_ex(A, pivot=pivot)
    fail(info, singular_factor("torch.linalg.lu_factor"), RuntimeError)
    return Results["lu_factor"](LU, pivots)


def lu_unpack(LU_data, LU_pivots, unpack_data=True, unpack_pivots=True):
    if unpack_pivots and LU_pivots.dtype != "int32":
        raise RuntimeError("torch.lu_unpack: LU_pivots is expected to be a contiguous tensor of torch.int32 dtype.\nNote: this function is intended to be used with the output produced by torch.linalg.lu_factor")
    m, n = LU_data.shape[-2:]
    P = L = U = LU_data.new_zeros(0)
    if unpack_pivots:
        right = LU_pivots.shape == (*LU_data.shape[:-2], min(m, n))
        if not right or LU_pivots.numel() and not 1 <= int(LU_pivots.min()) <= int(LU_pivots.max()) <= m:
            raise RuntimeError("pivots passed to lu_unpack must be between 1 and LU.size(-2) inclusive.Did you properly pass the result of lu_factor?")
        P = swapped(LU_pivots, identity(LU_data, m), True)
    if unpack_data:
        k = min(m, n)
        L, U = LU_data[..., :k].tril(-1) + identity(LU_data, m, k), LU_data[..., :k, :].triu()
    return OldResults["lu_unpack"](P, L, U)


def lu(A, *, pivot=True):
    LU, pivots, _ = lu_factor_ex(A, pivot=pivot)
    return Results["lu"](*lu_unpack(LU, pivots))


def old_lu(A, pivot=True, get_infos=False):
    """`rustorch.lu`"""
    return tuple(lu_factor_ex(A, pivot=pivot)) if get_infos else tuple(lu_factor(A, pivot=pivot))


def lu_solve(LU, pivots, B, *, left=True, adjoint=False):
    check_equation("linalg.lu_solve", LU, B, left)
    if pivots.dtype != "int32":
        raise RuntimeError("linalg.lu_solve: pivots should be a Tensor of scalar type torch.int32")
    if LU.shape[:-1] != pivots.shape:
        raise RuntimeError("linalg.lu_solve: Number of pivots per batch should be same as the dimension of the matrix")
    if pivots.numel() and not 1 <= int(pivots.min()) <= int(pivots.max()) <= LU.shape[-1]:
        raise RuntimeError("Pivots given to lu_solve must all be smaller or equal to LU.size(-2). Did you properly pass the result of lu_factor?")
    if not left:
        return turned(lu_solve(LU, pivots, turned(B), adjoint=not adjoint))
    LU, B = share_batch(LU, B)
    pivots = pivots.expand(*LU.shape[:-1])
    if adjoint:
        middle = solve_triangular(turned(LU), B, upper=False)
        return swapped(pivots, solve_triangular(turned(LU), middle, upper=True, unitriangular=True), True)
    return solve_triangular(LU, solve_triangular(LU, swapped(pivots, B), upper=False, unitriangular=True), upper=True)


def solve_ex(A, B, *, left=True, check_errors=False, name="linalg.solve_ex"):
    vector = B.ndim == 1 or A.ndim == B.ndim + 1 and A.shape[:-1] == B.shape
    if vector and left:
        B = B.unsqueeze(-1)
    elif vector:
        raise RuntimeError(f"{name}: Vector broadcasting of the left hand side is not supported for left=False. In this case linalg.solve is equivalent to B / A.squeeze(-1)")
    check_equation(name, A, B, left)
    X, info = solve_square(A, B) if left else solve_square(turned(A), turned(B))
    if check_errors:
        fail(info, unsolvable(name))
    return Results["solve_ex"](X.squeeze(-1) if vector else X if left else turned(X), info.int())


def solve_square(A, B):
    LU, pivots, info = factorized(A)

    def backward(known, gradients, A, _):
        for_b = solved_with(A, (LU, pivots), gradients[0], True)
        return -(for_b @ adjoint(known[0])), for_b

    A, B = share_batch(A, B)
    return with_formula("solve_ex", lambda A, B: solve_square(A, B)[:1], [solved(LU, pivots, B)], [A, B], backward)[0], info


def solve(A, B, *, left=True):
    return solve_ex(A, B, left=left, check_errors=True, name="linalg.solve").result


def inv_ex(A, *, check_errors=False, name="linalg.inv_ex"):
    check(name, A)
    LU, pivots, info = factorized(A)
    if check_errors:
        fail(info, singular(name))
    formula = lambda known, gradients, _: (-(adjoint(known[0]) @ gradients[0] @ adjoint(known[0])),)  # noqa: E731
    result = solved(LU, pivots, identity(A, A.shape[-1]))
    return Results["inv_ex"](with_formula("inv_ex", lambda A: inv_ex(A)[:1], [result], [A], formula)[0], info.int())


def inv(A):
    return inv_ex(A, check_errors=True, name="linalg.inv").inverse


def sign_and_diagonal(LU, pivots):
    """The sign of the determinant that the swaps of the rows give, and the diagonal of `U`."""
    moved = (pivots != rt.arange(1, pivots.shape[-1] + 1)).sum(-1)
    return (1 - 2 * (moved % 2)).to(LU.dtype), diagonal_of(LU)


def cofactors(A):
    """The derivative of the determinant, also for a singular matrix: the adjoint of `det(A) * inv(A)`.

    `B` is `A` with larger numbers in place of its smallest singular values. The formulas of Sherman, Morrison and Woodbury
    lead from it back to `A`, with polynomials of the small matrix `C`, so that nothing is divided by a small number."""
    n, (U, S, Vh, _) = A.shape[-1], singular_parts(A, False)
    size = S[..., :1].masked_fill(S[..., :1] == 0, 1)
    count = max(1, int((S < size * near_zero(S)).sum(-1).max()))
    U, Vh, size = U[..., n - count :], Vh[..., n - count :, :], size.unsqueeze(-1)
    B = A + size * (U @ Vh)
    inverse = inv_ex(B).inverse
    left, right = inverse @ U, Vh @ inverse
    one = identity(A, count)
    C = one - size * (Vh @ left)
    # The method of Faddeev and LeVerrier: `rest` becomes `det(C) * inv(C)`, and `last` the determinant, both up to a sign.
    rest = one
    for step in range(1, count + 1):
        product = C @ rest
        last = -diagonal_of(product).sum(-1)[..., None, None] / step
        rest = product + last * one if step < count else rest
    sign = (-1) ** (count - 1)
    return adjoint(det(B)[..., None, None] * sign * (size * (left @ rest @ right) - last * inverse))


def near_zero(numbers):
    """Which part of the largest number is so small that a gradient of a gradient should not divide by it."""
    return rt.finfo(numbers.dtype).eps ** 0.25


def det(A):
    check("linalg.det", A)
    LU, pivots, _ = factorized(A)
    sign, diagonal = sign_and_diagonal(LU, pivots)

    def backward(known, gradients, A):
        sizes = diagonal.abs()
        if (known[0] == 0).any() or sizes.numel() and is_grad_enabled() and (sizes.amin(-1) < sizes.amax(-1) * near_zero(sizes)).any():
            return (gradients[0][..., None, None] * cofactors(A),)
        factors = (gradients[0] * known[0].conj())[..., None, None]
        return (solved_with(A, (LU, pivots), factors * identity(LU, LU.shape[-1]), True),)

    return with_formula("det", lambda A: [det(A)], [sign * diagonal.prod(-1)], [A], backward)[0]


def slogdet(A, *, results=Results["slogdet"]):
    check("linalg.slogdet", A)
    LU, pivots, _ = factorized(A)
    sign, diagonal = sign_and_diagonal(LU, pivots)
    sign, size = sign * diagonal.sgn().prod(-1), diagonal.abs().log().sum(-1)

    def backward(known, gradients, A):
        factors = gradients[-1]
        if A.is_complex():
            for_sign, for_size = or_zeros(known, gradients)
            factors = rt.complex(for_size, -(for_sign.conj() * known[0]).imag)
        return (solved_with(A, (LU, pivots), factors[..., None, None] * identity(LU, LU.shape[-1]), True),)

    if A.is_complex():
        return results(*with_formula("slogdet", slogdet, [sign, size], [A], backward))
    return results(constant(sign, A), with_formula("slogdet", lambda A: slogdet(A)[1:], [size], [A], backward)[0])


def logdet(input):
    sign, size = slogdet(input)
    return sign.log() + size if input.is_complex() else size.masked_fill(sign == -1, math.nan)


# Triangles and Cholesky


def turned(matrix):
    """`adjoint`, but without a view, which in-place operations with gradients do not allow."""
    return adjoint(matrix).contiguous()


def solve_triangular(A, B, *, upper, left=True, unitriangular=False):
    name = "linalg.solve_triangular"
    check_equation(name, A, B, left)
    if not left:
        return turned(solve_triangular(turned(A), turned(B), upper=not upper, unitriangular=unitriangular))
    A, B = share_batch(A, B)

    def backward(known, gradients, A, _):
        for_b = triangular(turned(A), gradients[0], not upper, unitriangular)
        for_a, skipped = -(for_b @ adjoint(known[0])), int(unitriangular)
        return for_a.triu(skipped) if upper else for_a.tril(-skipped), for_b

    function = lambda A, B: [solve_triangular(A, B, upper=upper, unitriangular=unitriangular)]  # noqa: E731
    return with_formula("solve_triangular", function, [triangular(A.detach(), B.detach(), upper, unitriangular)], [A, B], backward)[0]


def check_old_equation(name, b, A):
    if A.dtype != b.dtype:
        raise RuntimeError(f"Expected b and A to have the same dtype, but found b of type {TYPES[b.dtype][:-6]} and A of type {TYPES[A.dtype][:-6]} instead.")
    if A.shape[-1] != A.shape[-2]:
        raise RuntimeError(f"A must be batches of square matrices, but they are {by(A.shape[-2:])} matrices")
    if A.shape[-1] != b.shape[-2]:
        raise RuntimeError(f"Incompatible matrix sizes for {name}: each A matrix is {by(A.shape[-2:])} but each b matrix is {by(b.shape[-2:])}")


def triangular_solve(b, A, upper=True, transpose=False, unitriangular=False):
    for letter, matrix in (("b", b), ("A", A)):
        if matrix.ndim < 2:
            raise RuntimeError(f"torch.triangular_solve: Expected {letter} to have at least 2 dimensions, but it has {matrix.ndim} dimensions instead")
    check_old_equation("triangular_solve", b, A)
    A, b = share_batch(A, b)
    solution = solve_triangular(A.transpose(-2, -1).contiguous() if transpose else A, b, upper=upper != transpose, unitriangular=unitriangular)
    return OldResults["triangular_solve"](solution, A.clone())


def cholesky_backward(known, gradients, _):
    L, up = known[0], turned(known[0])
    middle = (up @ gradients[0]).tril()
    middle = middle - diag_embed(diagonal_of(middle)) / 2
    result = adjoint(triangular(up, adjoint(triangular(up, middle, True)), True))
    return ((result + adjoint(result)) / 2,)


def cholesky_ex(A, *, upper=False, check_errors=False, name="linalg.cholesky_ex"):
    check(name, A)
    if upper:
        L, info = cholesky_ex(turned(A), check_errors=check_errors, name=name)
        return Results["cholesky_ex"](turned(L), info)
    n = A.shape[-1]
    L, info = cut(native("cholesky", [A.detach()]), [(n, n), ()])
    info = real(info)
    if check_errors:
        fail(info, lambda batch, code: (
            f"{name}: {batch}The factorization could not be completed because the input is not positive-definite "
            f"(the leading minor of order {code} is not positive-definite)."
        ))
    return Results["cholesky_ex"](with_formula("cholesky_ex", lambda A: cholesky_ex(A)[:1], [L], [A], cholesky_backward)[0], info.int())


def cholesky(A, *, upper=False):
    return cholesky_ex(A, upper=upper, check_errors=True, name="linalg.cholesky").L


def cholesky_solve(B, L, upper=False):
    for name, matrix in (("b", B), ("u", L)):
        if matrix.ndim < 2:
            raise RuntimeError(f"{name} should have at least 2 dimensions, but has {matrix.ndim} dimensions instead")
    check_old_equation("cholesky_solve", B, L)
    L = turned(L) if upper else L
    return solve_triangular(turned(L), solve_triangular(L, B, upper=False), upper=True)


def cholesky_inverse(L, upper=False):
    check("cholesky_inverse", L)
    zero = L.detach().diagonal(dim1=-2, dim2=-1) == 0
    if zero.any():
        fail(zero.any(-1) * (zero.long().argmax(-1) + 1), singular("cholesky_inverse"))
    return cholesky_solve(identity(L, L.shape[-1]), L, upper)


# LDL


def ldl_factor_ex(A, *, hermitian=False, check_errors=False):
    check("torch.linalg.ldl_factor_ex", A)
    n = A.shape[-1]
    LD, pivots, info = cut(native("ldl", [A.detach()], hermitian), [(n, n), (n,), ()])
    pivots, info = real(pivots), real(info)
    if check_errors:
        fail(info, lambda batch, code: f"torch.linalg.ldl_factor_ex: {batch}The diagonal element {code} of D is zero.")
    return Results["ldl_factor_ex"](LD._without_derivative([A], "linalg_ldl_factor_ex") if tracked(A) else LD, pivots.int(), info.int())


def ldl_factor(A, *, hermitian=False):
    LD, pivots, info = ldl_factor_ex(A, hermitian=hermitian)
    fail(info, lambda batch, code: f"torch.linalg.ldl_factor: {batch}The diagonal element {code} of D is zero.", RuntimeError)
    return Results["ldl_factor"](LD, pivots)


def ldl_solve(LD, pivots, B, *, hermitian=False):
    check_equation("torch.linalg.ldl_solve", LD, B, True)
    if pivots.shape != LD.shape[:-1]:
        raise RuntimeError(f"torch.linalg.ldl_solve: Expected LD.shape[:-1] and pivots.shape to be the same, but got pivots with shape {list(pivots.shape)} instead")
    if pivots.is_floating_point() or pivots.dtype == "bool":
        raise RuntimeError(f"torch.linalg.ldl_solve: Expected pivots to be integers. Got {TYPES[pivots.dtype][:-6]}")
    LD, B = share_batch(LD, B)
    result = native("ldl_solve", [LD.detach(), pivots.expand(*LD.shape[:-1]).to(LD.dtype).unsqueeze(-2), B.detach()], hermitian).reshape(tuple(B.shape))
    return result._without_derivative([LD, B], "linalg_ldl_solve") if tracked(LD, B) else result


# QR


def reflections(name, A):
    check(name, A, square=False)
    m, n = A.shape[-2:]
    return cut(native("qr", [A.detach()]), [(m, n), (min(m, n),)])


def reflect(vectors, factors, matrix, transpose=False):
    """`Q @ matrix`, without gradients."""
    return native("reflect", [vectors.detach(), factors.detach().unsqueeze(-2), matrix.detach()], transpose).reshape(tuple(matrix.shape))


def with_mirror(M):
    """The lower triangle, and the same numbers in the upper one, so that the adjoint of the result is the same matrix."""
    below = M.tril(-1)
    return below + adjoint(below) + diag_embed(rt.real(diagonal_of(M))).to(M.dtype)


def qr_backward(known, gradients, _):
    (Q, R), (for_q, for_r) = known, or_zeros(known, gradients)
    m, n = Q.shape[-2], R.shape[-1]
    if m < n:
        # The columns after the first `m` only change `R`.
        beside = Q @ for_r[..., m:]
        for_q = for_q + (Q @ R[..., m:]) @ adjoint(for_r[..., m:])
        R, for_r = R[..., :m], for_r[..., :m]
    result = divided(for_q + Q @ with_mirror(R @ adjoint(for_r) - adjoint(for_q) @ Q), R)
    return (rt.cat([result, beside], -1) if m < n else result,)


def qr(A, mode="reduced"):
    if mode not in ("reduced", "complete", "r"):
        raise RuntimeError(f"qr received unrecognized mode '{mode}' but expected one of 'reduced' (default), 'r', or 'complete'")
    vectors, factors = reflections("linalg.qr", A)
    m, n = A.shape[-2:]
    rows = m if mode == "complete" else min(m, n)
    R = vectors[..., :rows, :].triu()
    if mode == "r":
        return Results["qr"](A.new_zeros(0), R._without_derivative([A], "linalg_qr with mode='r'") if tracked(A) else R)
    Q = reflect(vectors[..., : min(m, n)], factors, identity(A, m, rows))
    if rows > n and tracked(A):
        name = "linalg_qr with mode='complete' and nrows > ncols"
        return Results["qr"](Q._without_derivative([A], name), R._without_derivative([A], name))
    return Results["qr"](*with_formula("qr", lambda A: qr(A, mode), [Q, R], [A], qr_backward))


def geqrf(input):
    if input.ndim < 2:
        raise RuntimeError("torch.geqrf: input must have at least 2 dimensions.")
    vectors, factors = reflections("torch.geqrf", input)
    if tracked(input):
        vectors, factors = (part._without_derivative([input], "geqrf") for part in (vectors, factors))
    return OldResults["geqrf"](vectors.clone(), factors.clone())


def reflected(vectors, factors, matrix, transpose=False):
    """`reflect` with gradients, one reflection after the other."""
    value, count = reflect(vectors, factors, matrix, transpose), factors.shape[-1]
    if not count or not value.numel():
        return constant(value, vectors, factors)
    if not tracked(vectors, factors, matrix):
        return value
    for place in range(count) if transpose else reversed(range(count)):
        vector = unit_vector(vectors, place)
        factor = factors[..., place, None, None]
        matrix = matrix - (factor.conj() if transpose else factor) * vector @ (adjoint(vector) @ matrix)
    return value._with_gradient_of(matrix)


def unit_vector(vectors, place):
    """The vector of a reflection, whose first numbers are not stored: zeros, and then a 1."""
    start = identity(vectors, place + 1)[..., place:]
    return rt.cat([start, vectors[..., place + 1 :, place : place + 1]], -2)


def householder_product(A, tau, *, name="torch.linalg.householder_product"):
    if A.ndim < 2:
        raise RuntimeError(f"{name}: input must have at least 2 dimensions.")
    m, n = A.shape[-2:]
    if m < n:
        raise RuntimeError(f"{name}: input.shape[-2] must be greater than or equal to input.shape[-1]")
    if n < tau.shape[-1]:
        raise RuntimeError(f"{name}: input.shape[-1] must be greater than or equal to tau.shape[-1]")
    if A.shape[:-2] != tau.shape[:-1]:
        raise RuntimeError(f"{name}: Expected batch dimensions of tau to be equal to input.shape[:-2], but got {list(tau.shape[:-1])}")
    check(name, A, square=False)
    if tau.dtype != A.dtype:
        raise RuntimeError(f"{name}: tau dtype {tau.dtype} does not match input dtype {A.dtype}")
    return reflected(A, tau, identity(A, m, n))


def ormqr(input, tau, other, left=True, transpose=False):
    name = "torch.ormqr"
    for letter, matrix in (("input", input), ("other", other)):
        if matrix.ndim < 2:
            raise RuntimeError(f"{name}: {letter} must have at least 2 dimensions.")
    side, letters = (-2, "[-2]") if left else (-1, "[-1]")
    if other.shape[side] != input.shape[-2]:
        raise RuntimeError(f"{name}: other.shape{letters} must be equal to input.shape[-2]")
    if tau.shape[-1] != min(other.shape[side], input.shape[-1]):
        raise RuntimeError(f"{name}: tau.shape[-1] must be equal to min(other.shape{letters}, input.shape[-1])")
    if not input.shape[:-2] == tau.shape[:-1] == other.shape[:-2]:
        raise RuntimeError(f"{name}: Expected the batch dimensions of input, tau and other to be equal")
    check(name, input, square=False)
    return reflected(input, tau, other, transpose) if left else turned(reflected(input, tau, turned(other), not transpose))


# Eigenvalues and singular values


def unconverged(name, what):
    return lambda batch, code: f"{name}: {batch}The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated {what} (error code: {code})."


def differences(values):
    """`values[j] - values[i]` in the row `i` and the column `j`, and 1 on the diagonal."""
    return values.unsqueeze(-2) - values.unsqueeze(-1) + rt.eye(values.shape[-1], dtype=values.dtype)


class Phase:
    """An error if a loss depends on the phase of complex vectors, which is not defined.

    A gradient of a gradient reaches the vectors in several parts, first those that `backward`
    computed `again`, and only their sum does not depend on the phase.
    """

    def __init__(self, name, what, first=None):
        self.name, self.what, self.first, self.others = name, what, first or self, 0
        self.again = self if first else Phase(name, what, self)

    def check(self, products):
        """`products` has the change of the phase of each vector on its diagonal."""
        if not products.is_complex():
            return
        first, change = self.first, diagonal_of(products).detach().imag
        if self is not first:
            first.others = first.others + change
            return
        others, self.others = self.others, 0
        if not any(rt.allclose(change, rt.zeros_like(change) - rest, 1e-2, 1e-2) for rest in (0, others)):
            raise RuntimeError(f"{self.name}: The {self.what} in the complex case are specified up to multiplication by e^{{i phi}}. The specified loss function depends on this quantity, so it is ill-defined.")


def without_diagonal(matrix):
    return matrix - diag_embed(diagonal_of(matrix))


def eig_backward(phase, known, gradients, A):
    (values, vectors), (for_values, for_vectors) = known, or_zeros(known, gradients)
    turned_vectors = adjoint(vectors)
    inner = diag_embed(for_values)
    if not unused(gradients[1]):
        products = turned_vectors @ for_vectors
        phase.check(products)
        products = products - turned_vectors @ scaled(vectors, diagonal_of(products).real)
        inner = inner + without_diagonal(products / differences(values).conj())
    result = solve(turned_vectors, inner @ turned_vectors)
    return (result if A.is_complex() else result.real,)


def eig(A, *, vectors=True, name="linalg.eig", phase=None):
    """The order of the eigenvalues can differ from PyTorch's, and so can the phase of the vectors."""
    check(name, A)
    if not A.isfinite().all():
        raise RuntimeError(f"torch.{name}: input tensor should not contain infs or NaNs.")
    n, vectors = A.shape[-1], vectors or tracked(A)
    values, *rest, info = cut(native("eig", [A.detach().to(A.dtype.to_complex())], vectors), [(n,), (n, n), ()] if vectors else [(n,), ()])
    fail(real(info), unconverged(name, "eigenvalues"))
    if not vectors:
        return (values,)
    phase = phase or Phase("linalg_eig_backward", "eigenvectors")
    backward = functools.partial(eig_backward, phase)
    return Results["eig"](*with_formula("eig", lambda A: eig(A, phase=phase.again), [values, *rest], [A], backward))


def eigvals(A):
    return eig(A, vectors=False, name="linalg.eigvals")[0]


def eigh_backward(phase, known, gradients, _):
    (values, vectors), (for_values, for_vectors) = known, or_zeros(known, gradients)
    if unused(gradients[1]):  # Then equal eigenvalues are no problem.
        return (scaled(vectors, for_values) @ adjoint(vectors),)
    inner = adjoint(vectors) @ for_vectors
    phase.check(inner)
    inner = without_diagonal((inner - adjoint(inner)) / 2 / differences(values)) + diag_embed(for_values).to(vectors.dtype)
    return (vectors @ inner @ adjoint(vectors),)


def eigh(A, UPLO="L", *, vectors=True, name="linalg.eigh", phase=None):
    check(name, A)
    if str(UPLO).upper() not in ("L", "U"):
        raise RuntimeError(f"Expected UPLO argument to be 'L' or 'U', but got {UPLO}")
    n, vectors = A.shape[-1], vectors or tracked(A)
    source = A.detach() if UPLO in ("L", "l") else adjoint(A.detach())
    values, *rest, info = cut(native("eigh", [source], vectors), [(n,), (n, n), ()] if vectors else [(n,), ()])
    values, info = real(values), real(info)
    fail(info, unconverged(name, "eigenvalues"))
    if not vectors:
        return (values,)
    phase = phase or Phase("linalg_eigh_backward", "eigenvectors")
    backward = functools.partial(eigh_backward, phase)
    return Results["eigh"](*with_formula("eigh", lambda A: eigh(A, UPLO, phase=phase.again), [values, *rest], [A], backward))


def eigvalsh(A, UPLO="L"):
    return eigh(A, UPLO, vectors=False, name="linalg.eigvalsh")[0]


def singular_parts(A, full, vectors=True):
    m, n = A.shape[-2:]
    k = min(m, n)
    shapes = [(k,), (m, m if full else k), (n if full else k, n), ()] if vectors else [(k,), ()]
    parts = cut(native("svd", [A.detach()], vectors, full), shapes)
    parts[0], parts[-1] = real(parts[0]), real(parts[-1])
    return (parts[1], parts[0], *parts[2:]) if vectors else parts


def svd_backward(phase, known, gradients, _):
    (U, S, Vh), (for_u, for_s, for_vh) = known, or_zeros(known, gradients)
    k = S.shape[-1]
    U, Vh, for_u, for_vh = U[..., :k], Vh[..., :k, :], for_u[..., :k], for_vh[..., :k, :]
    inner = diag_embed(for_s).to(U.dtype)
    if unused(gradients[0]) and unused(gradients[2]):  # Then equal singular values are no problem.
        return (U @ inner @ Vh,)
    from_u, from_v = adjoint(U) @ for_u, Vh @ adjoint(for_vh)
    gaps = differences(S * S)
    phase.check(from_u + from_v)
    inner = inner + without_diagonal(scaled((from_u - adjoint(from_u)) / gaps, S) + S.unsqueeze(-1) * ((from_v - adjoint(from_v)) / gaps))
    if U.is_complex():
        inner = inner + diag_embed(rt.complex(rt.zeros_like(S), diagonal_of(from_u).imag / S))
    result = U @ inner
    if U.shape[-2] > k:
        result = result + scaled(for_u - U @ from_u, 1 / S)
    result = result @ Vh
    if Vh.shape[-1] > k:
        result = result + scaled(U, 1 / S) @ (for_vh - adjoint(from_v) @ Vh)
    return (result,)


def svd(A, full_matrices=True, *, driver=None, name="linalg.svd", phase=None):
    check(name, A, square=False)
    if driver is not None:
        raise RuntimeError(f"torch.{name}: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend.")
    *parts, info = singular_parts(A, full_matrices)
    fail(info, unconverged(name, "singular values"))
    phase = phase or Phase("svd_backward", "singular vectors")
    backward = functools.partial(svd_backward, phase)
    return Results["svd"](*with_formula("svd", lambda A: svd(A, full_matrices, phase=phase.again), parts, [A], backward))


def svdvals(A, *, driver=None):
    if tracked(A):
        return svd(A, False, driver=driver).S
    check("linalg.svdvals", A, square=False)
    values, info = singular_parts(A, False, False)
    fail(info, unconverged("linalg.svd", "singular values"))
    return values.clone()


def old_svd(input, some=True, compute_uv=True):
    """`rustorch.svd`"""
    if compute_uv:
        U, S, Vh = svd(input, not some)
        return OldResults["svd"](U, S, turned(Vh))
    m, n = input.shape[-2:]
    return OldResults["svd"](input.new_zeros(*input.shape[:-2], m, m), svdvals(input), input.new_zeros(*input.shape[:-2], n, n))


def limits(name, largest, sizes, atol, rtol):
    """How large a singular value has to be, for each matrix."""
    for word, value in (("atol", atol), ("rtol", rtol)):
        if isinstance(value, Tensor) and value.is_complex():
            raise RuntimeError(f"{name}: {word} tensor of complex type is not supported.")
    if rtol is None:
        given = atol is not None and (bool((atol > 0).all()) if isinstance(atol, Tensor) else atol > 0)
        rtol = 0.0 if given else rt.finfo(largest.dtype).eps * max(sizes)
        if isinstance(atol, Tensor):
            rtol = rt.where(atol > 0, 0.0, rt.finfo(largest.dtype).eps * max(sizes))
    atol = tensor(0.0 if atol is None else atol, dtype=largest.dtype) if not isinstance(atol, Tensor) else atol
    return rt.maximum(atol.to(largest.dtype), rtol * largest)


def matrix_rank(A, tol=None, hermitian=False, *, atol=None, rtol=None):
    name = "torch.linalg.matrix_rank"
    if A.ndim < 2:
        raise RuntimeError(f"{name}: The input tensor input must have at least 2 dimensions.")
    if isinstance(tol, bool):
        tol, hermitian = None, tol
    A = A.detach()
    if not A.numel():
        return rt.zeros(tuple(A.shape[:-2]), dtype="int64")
    values = eigvalsh(A).abs() if hermitian else svdvals(A)
    if tol is not None:
        atol, rtol = tol, 0.0
    return (values > limits(name, values.amax(-1), A.shape[-2:], atol, rtol).unsqueeze(-1)).sum(-1)


def pinv_backward(A, X, gradient):
    turned_x = adjoint(X)
    first = turned_x @ gradient @ turned_x
    flipped = adjoint(gradient)
    second = (flipped @ X) @ turned_x
    third = turned_x @ (X @ flipped)
    return second - A @ (X @ second) + third - (third @ X) @ A - first


def pinv(A, rcond=None, hermitian=False, *, atol=None, rtol=None):
    name = "linalg.pinv"
    if A.ndim < 2 or A.dtype not in SUPPORTED:
        raise RuntimeError(f"{name}({TYPES[A.dtype][:-6]}{{{list(A.shape)}}}): expected a tensor with 2 or more dimensions of float, double, cfloat or cdouble types")
    if isinstance(rcond, bool):
        rcond, hermitian = None, rcond
    rtol = rcond if rcond is not None else rtol
    if not A.numel():
        return constant(A.new_zeros(*A.shape[:-2], A.shape[-1], A.shape[-2]), A)
    if hermitian:
        check(name, A)
        values, U = eigh(A.detach())
        V = U
    else:
        U, values, Vh = svd(A.detach(), False)
        V = adjoint(Vh)
    least = limits(name, values.abs().amax(-1), A.shape[-2:], atol, rtol).unsqueeze(-1)
    large = values.abs() > least
    X = scaled(V, rt.where(large, 1 / values.masked_fill(~large, 1), 0.0)) @ adjoint(U)
    function = lambda A: [pinv(A, None, hermitian, atol=atol, rtol=rtol)]  # noqa: E731
    return with_formula("pinv", function, [X], [A], lambda known, gradients, A: (pinv_backward(A, known[0], gradients[0]),))[0]


def solved_by_qr(name, A, B):
    """The shortest of the best solutions for matrices of full rank, and the `R` of `A` or, if that is wide, of its transpose."""
    m, n = A.shape[-2:]
    vectors, factors = reflections(name, adjoint(A) if m < n else A)
    R = vectors[..., : min(m, n), :]
    if m >= n:
        return triangular(R, reflect(vectors, factors, B, True)[..., :n, :], True), R
    first = triangular(adjoint(R), B, False)
    return reflect(vectors, factors, rt.cat([first, first.new_zeros(*first.shape[:-2], n - m, first.shape[-1])], -2)), R


def lstsq(A, B, rcond=None, *, driver=None):
    name = "torch.linalg.lstsq"
    if A.ndim < 2:
        raise RuntimeError(f"{name}: input must have at least 2 dimensions.")
    if B.ndim < 1:
        raise RuntimeError(f"{name}: other must have at least 1 dimension.")
    if not 0 <= A.ndim - B.ndim <= 1:
        raise RuntimeError(f"{name}: input.dim() must be greater or equal to other.dim() and (input.dim() - other.dim()) <= 1")
    vector = B.ndim == 1 or A.ndim == B.ndim + 1 and A.shape[:-1] == B.shape
    B = B.unsqueeze(-1) if vector else B
    m, n = A.shape[-2:]
    if B.shape[-2] != m:
        raise RuntimeError(f"{name}: input.size(-2) should match other.size(-{1 if vector else 2})")
    if A.dtype != B.dtype:
        raise RuntimeError(f"{name}: Expected input and other to have the same dtype, but got input's dtype {A.dtype} and other's dtype {B.dtype}")
    driver = driver or "gelsy"
    if driver not in ("gels", "gelsy", "gelsd", "gelss"):
        raise RuntimeError(f"{name}: parameter `driver` should be one of (gels, gelsy, gelsd, gelss)")
    check(name, A, square=False)
    A, B = share_batch(A, B)
    matrix, right = A.detach(), B.detach()
    rank, values = rt.zeros(0, dtype="int64"), real(A.new_zeros(0))
    rcond = rt.finfo(A.dtype).eps * max(m, n) if rcond is None else rcond
    sure = driver == "gels"  # This driver is only for matrices of full rank.
    if driver in ("gels", "gelsy"):
        solution, R = solved_by_qr(name, matrix, right)
        if driver == "gelsy":
            # No singular value of `M` is above the root of the norm of `M.T @ M`; for the inverse, this limits the smallest one of `R`.
            most = lambda M: any_norm(adjoint(M) @ M, 2, (-2, -1)).sqrt()  # noqa: E731
            sure = bool((most(R) * most(triangular(R, identity(R, R.shape[-1]), True)) * rcond < 1).all())
            rank = full(tuple(A.shape[:-2]), min(m, n), dtype="int64")
    if not sure:
        # As in PyTorch, `gelsy` returns nan where a matrix has numbers that are not finite.
        broken = ~matrix.isfinite().all(-1).all(-1) if driver == "gelsy" else None
        broken = broken if broken is not None and broken.any() else None
        U, S, Vh = svd(matrix if broken is None else matrix.masked_fill(broken[..., None, None], 0), False)
        large = S > rcond * S[..., :1]
        solution = adjoint(Vh) @ (rt.where(large, 1 / S.masked_fill(~large, 1), 0.0).unsqueeze(-1) * (adjoint(U) @ right))
        solution = solution if broken is None else solution.masked_fill(broken[..., None, None], math.nan)
        rank = large.sum(-1)
        values = S if driver != "gelsy" else values

    def backward(known, gradients, A, B):
        pseudo = pinv(A, rcond if driver != "gels" else None)
        return pinv_backward(A, pseudo, gradients[0] @ adjoint(B)), adjoint(pseudo) @ gradients[0]

    solution = with_formula("lstsq", lambda A, B: lstsq(A, B, rcond, driver=driver)[:1], [solution], [A, B], backward)[0]
    residuals = constant(real(A.new_zeros(0)), A, B)
    if m > n and driver != "gelsy" and (driver == "gels" or bool((rank == n).all())):
        residuals = (A @ solution - B).abs().square().sum(-2)
        residuals = residuals.squeeze(-1) if vector else residuals
    return Results["lstsq"](solution.squeeze(-1) if vector else solution, residuals, rank, values)


# Norms


def matrix_norm(A, ord="fro", dim=(-2, -1), keepdim=False, *, dtype=None, name="linalg.matrix_norm"):
    if A.ndim < 2:
        raise RuntimeError(f"{name}: The input tensor A must have at least 2 dimensions.")
    if len(dim) != 2:
        raise RuntimeError(f"{name}: dim must be a 2-tuple. Got {' '.join(map(str, dim))}")
    if not inexact(A):
        raise RuntimeError(f"{name}: Expected a floating point or complex tensor as input. Got {TYPES[A.dtype][:-6]}")
    A = A if dtype is None else A.to(kind_of_norm(name, A, dtype))
    rows, columns = (position(place, A.ndim) for place in dim)
    if rows == columns:
        raise RuntimeError(f"{name}: dims must be different. Got ({dim[0]}, {dim[1]})")
    if ord == "fro":
        return any_norm(A, 2, (rows, columns), keepdim)
    if ord in ("nuc", 2, -2):
        check(name, A, square=False)
        values = svdvals(movedim(A, (rows, columns), (-2, -1)))
        result = values.sum(-1) if ord == "nuc" else values.amax(-1) if ord == 2 else values.amin(-1)
    elif ord in (1, -1, math.inf, -math.inf):
        added, other = (rows, columns) if abs(ord) == 1 else (columns, rows)
        sums = any_norm(A, 1, added, True)
        result = (sums.amax if ord > 0 else sums.amin)((rows, columns), False)
    else:
        raise RuntimeError(f"{name}: Order {ord} not supported.")
    return result.unsqueeze(min(rows, columns)).unsqueeze(max(rows, columns)) if keepdim else result


def vector_norm(x, ord=2, dim=None, keepdim=False, *, dtype=None):
    if not inexact(x):
        raise RuntimeError(f"linalg.vector_norm: Expected a floating point or complex tensor as input. Got {TYPES[x.dtype][:-6]}")
    return any_norm(x, ord, dim, keepdim, dtype=dtype)


def norm(A, ord=None, dim=None, keepdim=False, *, dtype=None):
    if dim is not None and not isinstance(dim, int) and len(dim) == 1:
        dim = dim[0]
    if dim is not None and not isinstance(dim, int) and len(dim) != 2:
        raise RuntimeError(f"linalg.norm: If dim is specified, it must be of length 1 or 2. Got {list(dim)}")
    if ord is None:
        return vector_norm(A, 2, dim, keepdim, dtype=dtype)
    if dim is None and A.ndim not in (1, 2):
        raise RuntimeError(f"linalg.norm: If dim is not specified but ord is, the input must be 1D or 2D. Got {A.ndim}D.")
    if isinstance(ord, str) or (A.ndim == 2 if dim is None else not isinstance(dim, int)):
        if isinstance(dim, int):
            raise RuntimeError(f"linalg.matrix_norm: dim must be a 2-tuple. Got {dim}")
        return matrix_norm(A, ord, (-2, -1) if dim is None else dim, keepdim, dtype=dtype)
    return vector_norm(A, ord, dim, keepdim, dtype=dtype)


def nuclear_norm(input, dim=None, keepdim=False):
    if isinstance(dim, bool):
        dim, keepdim = None, dim
    return matrix_norm(input, "nuc", (-2, -1) if dim is None else dim, keepdim)


def cond(A, p=None):
    name = "linalg.cond"
    if A.ndim < 2:
        raise RuntimeError(f"{name}: The input tensor must have at least 2 dimensions.")
    if p in (None, 2, -2):
        values = svdvals(A)
        if not values.shape[-1]:
            return rt.zeros(tuple(A.shape[:-2]), dtype=A.dtype.to_real())
        return values[..., 0] / values[..., -1] if p != -2 else values[..., -1] / values[..., 0]
    if p not in ("fro", "nuc", 1, -1, math.inf, -math.inf):
        raise RuntimeError(f"{name} got an invalid norm type: {p}")
    if A.numel() or p in ("fro", "nuc"):
        check(f"{name}(ord={p})", A)
    if not A.numel():
        return rt.zeros(tuple(A.shape[:-2]), dtype=A.dtype.to_real())
    inverse, info = inv_ex(A)
    wrong = info != 0
    if p == "nuc" and wrong.any():  # Its norm needs finite numbers.
        inverse = inverse.masked_fill(wrong[..., None, None], 0)
    return (matrix_norm(A, p) * matrix_norm(inverse, p)).masked_fill(wrong, math.inf)


# Functions of matrices


def matrix_exp(A):
    """The first 18 terms of the series, for `A` divided by a power of 2, and then as many squares."""
    check("linalg.matrix_exp", A)
    n = A.shape[-1]
    if n < 2:
        return A.exp()
    size = A.detach().abs().sum(-2).amax(-1).double().nan_to_num(0.0, 0.0)
    limit = 1 if A.dtype in ("float64", "complex128") else 3  # Up to there, the rest of the series is too small to matter.
    halvings = (size / limit).clamp(min=1).log2().ceil().long()
    A = A * (2.0 ** -halvings.double()).to(A.dtype)[..., None, None]
    one, square = identity(A, n), A @ A
    cube = square @ A
    result = None
    for first in range(18, -1, -3):
        terms = [part / math.factorial(first + place) for place, part in enumerate((one, A, square)) if first + place <= 18]
        part = sum(terms[1:], terms[0])
        result = part if result is None else part + cube @ result
    for done in range(int(halvings.max()) if halvings.numel() else 0):
        again = done < halvings
        result = result @ result if bool(again.all()) else rt.where(again[..., None, None], result @ result, result)
    return result


def multi_dot(tensors):
    tensors = list(tensors)
    if len(tensors) < 2:
        raise RuntimeError(f"multi_dot(): expected at least 2 tensors but got {len(tensors)}")
    for place, word in ((0, "first"), (-1, "last")):
        if tensors[place].ndim not in (1, 2):
            raise RuntimeError(f"multi_dot(): the {word} tensor must be 1D or 2D but got {tensors[place].ndim}D")
    row, column = tensors[0].ndim == 1, tensors[-1].ndim == 1
    if row:
        tensors[0] = tensors[0].unsqueeze(0)
    if column:
        tensors[-1] = tensors[-1].unsqueeze(-1)
    for place, item in enumerate(tensors):
        if item.ndim != 2:
            raise RuntimeError(f"multi_dot(): tensor {place} must be 2D but got {item.ndim}D")
        if item.dtype != tensors[0].dtype:
            raise RuntimeError(f"multi_dot(): all tensors must have be the same dtype but tensor 0 is {tensors[0].dtype} and tensor {place} {item.dtype}")
        if place and tensors[place - 1].shape[1] != item.shape[0]:
            shapes = [list(other.shape) for other in tensors[place - 1 : place + 1]]
            raise RuntimeError(f"multi_dot(): tensors {place - 1} and {place} with shapes {shapes[0]} and {shapes[1]} cannot be multiplied")
    result = chain_matmul(*tensors)
    result = result.squeeze(0) if row else result
    return result.squeeze(-1) if column else result


def tensorinv(A, ind=2):
    if ind <= 0:
        raise RuntimeError(f"Expected a strictly positive integer for 'ind', but got {ind}")
    first, rest = tuple(A.shape[:ind]), tuple(A.shape[ind:])
    if math.prod(first) != math.prod(rest):
        raise RuntimeError(f"Expected self to satisfy the requirement prod(self.shape[ind:]) == prod(self.shape[:ind]), but got {math.prod(rest)} != {math.prod(first)}")
    return inv(A.reshape(math.prod(rest), math.prod(first))).reshape((*rest, *first))


def tensorsolve(A, B, dims=None):
    if dims is not None:
        A = movedim(A, tuple(dims), tuple(range(A.ndim - len(dims), A.ndim)))
    rest = tuple(A.shape[B.ndim :])
    if math.prod(rest) != B.numel() or math.prod(A.shape[: B.ndim]) != B.numel():
        raise RuntimeError(f"Expected self to satisfy the requirement prod(self.shape[other.ndim:]) == prod(self.shape[:other.ndim]), but got {math.prod(rest)} != {math.prod(A.shape[: B.ndim])}")
    return solve(A.reshape(B.numel(), B.numel()), B.reshape(B.numel())).reshape(rest)


def vander(x, N=None):
    if x.dtype == "bool":
        raise RuntimeError("linalg.vander supports floating point, complex, and integer tensors, but got Bool")
    count = x.shape[-1] if N is None and x.ndim else 0 if N is None else N
    if count <= 1:
        raise RuntimeError("N must be greater than 1.")
    x = (x if x.ndim else x.unsqueeze(0)) if inexact(x) else x.reshape(tuple(x.shape) or (1,)).long()
    powers = x.unsqueeze(-1).expand(*x.shape, count - 1)
    return rt.cumprod(rt.cat([rt.ones_like(powers[..., :1]), powers], -1), -1)


def vecdot(x, y, *, dim=-1):
    return (x.conj() * y).sum(dim, dtype=rt.promote_types(x.dtype, y.dtype))


def cross(input, other, *, dim=-1):
    if input.ndim != other.ndim:
        raise RuntimeError("linalg.cross: inputs must have the same number of dimensions.")
    if input.shape[dim] != 3 or other.shape[dim] != 3:
        raise RuntimeError(f"linalg.cross: inputs dimension {dim} must have length 3. Got {input.shape[dim]} and {other.shape[dim]}")
    return any_cross(*rt.broadcast_tensors(input, other), dim)


def diagonal(A, *, offset=0, dim1=-2, dim2=-1):
    return A.diagonal(offset, dim1, dim2)


# Approximations


def basis(A, q, niter, M):
    """Columns that almost span the most important directions of a matrix."""
    multiply = lambda matrix, mean, other: matrix @ other if mean is None else matrix @ other - mean @ other  # noqa: E731
    flipped, flipped_mean = adjoint(A), None if M is None else adjoint(M)
    Q = qr(multiply(A, M, rt.randn(A.shape[-1], q, dtype=A.dtype))).Q
    for _ in range(2 if niter is None else niter):
        Q = qr(multiply(flipped, flipped_mean, Q)).Q
        Q = qr(multiply(A, M, Q)).Q
    return Q


def svd_lowrank(A, q=6, niter=2, M=None):
    M = None if M is None else M.expand(*A.shape)
    wide = A.shape[-2] < A.shape[-1]
    if wide:
        A, M = adjoint(A), None if M is None else adjoint(M)
    Q = basis(A, 6 if q is None else q, niter, M)
    B = adjoint(Q) @ A
    U, S, Vh = svd(B if M is None else B - adjoint(Q) @ M, False)
    U, V = Q @ U, adjoint(Vh)
    return (V, S, U) if wide else (U, S, V)


def pca_lowrank(A, q=None, center=True, niter=2):
    least = min(A.shape[-2:])
    q = min(6, least) if q is None else q
    if not 0 <= q <= least:
        raise ValueError(f"q(={q}) must be non-negative integer and not greater than min(m, n)={least}")
    if niter < 0:
        raise ValueError(f"niter(={niter}) must be non-negative integer")
    return svd_lowrank(A - A.mean(-2, True) if center else A, q, niter)


def lobpcg(A, k=None, B=None, X=None, n=None, iK=None, niter=None, tol=None, largest=None, method=None, tracker=None, **options):
    """The first eigenvalues and vectors. shortcut: finds all of them exactly and ignores the options of the
    approximation, so that it is slower for a few of many; worth a change with sparse matrices."""
    check("lobpcg", A)
    k = (1 if X is None else X.shape[-1]) if k is None else k
    if A.shape[-1] < 3 * k:
        raise ValueError(f"LPBPCG algorithm is not applicable when the number of A rows (={A.shape[-1]}) is smaller than 3 x the number of requested eigenpairs (={k})")
    if B is not None:
        L = cholesky(B)
        A = solve_triangular(L, turned(solve_triangular(L, A, upper=False)), upper=False)
    values, vectors = eigh((A + adjoint(A)) / 2)
    if largest is None or largest:
        values, vectors = values.flip(-1), vectors.flip(-1)
    values, vectors = values[..., :k].contiguous(), vectors[..., :k].contiguous()
    return values, vectors if B is None else solve_triangular(turned(L), vectors, upper=True)


def given(function, names):
    """`function` with PyTorch's names for its arguments: `names` has pairs of these and ours."""

    @functools.wraps(function)
    def call(*args, **options):
        for name, ours in names:
            if name in options:
                options[ours] = options.pop(name)
        return function(*args, **options)

    return call


# How PyTorch names arguments, and how they are called here.
NAMES = {name: [("input", "A")] for name in """cholesky cholesky_ex cond eig eigh eigvals eigvalsh householder_product ldl_factor ldl_factor_ex matrix_exp matrix_norm
matrix_rank norm pinv solve_triangular tensorinv""".split()}
NAMES |= {"lstsq": [("input", "A"), ("b", "B")], "tensorsolve": [("input", "A"), ("other", "B")], "vector_norm": [("input", "x")]}
OLD_NAMES = {name: [("input", "A")] for name in ("det", "inverse", "matrix_exp", "slogdet")}
OLD_NAMES |= {
    "cholesky_inverse": [("input", "L")], "cholesky_solve": [("input", "B"), ("input2", "L")], "lu_solve": [("input", "b")],
    "orgqr": [("input", "A"), ("input2", "tau")], "ormqr": [("input2", "tau"), ("input3", "other")], "triangular_solve": [("input", "b")],
}


def install():
    names = """cholesky cholesky_ex cond cross det diagonal eig eigh eigvals eigvalsh householder_product inv inv_ex ldl_factor ldl_factor_ex ldl_solve lstsq lu
    lu_factor lu_factor_ex lu_solve matrix_exp matrix_norm matrix_power matrix_rank multi_dot norm pinv qr slogdet solve solve_ex solve_triangular svd
    svdvals tensorinv tensorsolve vander vecdot vector_norm"""
    submodule("linalg", LinAlgError=LinAlgError, matmul=rt.matmul, **{name: with_out(given(globals()[name], NAMES[name]) if name in NAMES else globals()[name]) for name in names.split()})
    functions = {
        "cholesky": lambda input, upper=False: cholesky(input, upper=upper), "cholesky_inverse": cholesky_inverse, "cholesky_solve": cholesky_solve,
        "det": det, "geqrf": geqrf, "inverse": inv, "logdet": logdet, "lu": old_lu, "lu_solve": lambda b, LU_data, LU_pivots: lu_solve(LU_data, LU_pivots, b),
        "matrix_exp": matrix_exp, "orgqr": householder_product, "ormqr": ormqr, "pinverse": lambda input, rcond=1e-15: pinv(input, rcond),
        "qr": lambda input, some=True: OldResults["qr"](*qr(input, "reduced" if some else "complete")),
        "slogdet": functools.partial(slogdet, results=OldResults["slogdet"]), "svd": old_svd, "triangular_solve": triangular_solve,
    }
    for name, function in functions.items():
        function = with_out(given(function, OLD_NAMES[name]) if name in OLD_NAMES else function)
        function.__name__ = name
        setattr(rt, name, function)
        setattr(Tensor, name, function)
    for function in (lobpcg, lu_unpack, nuclear_norm, pca_lowrank, svd_lowrank):
        setattr(rt, function.__name__, with_out(function))
