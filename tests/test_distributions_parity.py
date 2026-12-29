"""`rustorch.distributions`, compared with official PyTorch: samples of the same seed, probabilities, gradients, transforms and errors."""

import copy
import math
import pickle
import re
import warnings

import numpy as np
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
# With Intel's MKL, PyTorch has another random generator for these, and for one sample of a `Categorical`.
OTHER_GENERATOR = {"Bernoulli", "Exponential", "Pareto", "Weibull"} if torch.backends.mkl.is_available() else set()
MATRIX, LOWER = [[2.0, 0.5], [0.5, 1.0]], [[1.4, 0.0], [0.35, 0.9]]
SHARES, LOGITS = [[0.1, 0.3, 0.6], [0.5, 0.25, 0.25]], [0.1, 0.3, 0.6]
CASES = [
    ("Bernoulli", {"probs": [0.2, 0.7, 0.5]}), ("Bernoulli", {"logits": [-1.0, 0.3]}), ("Beta", {"concentration1": [0.5, 2.0, 3.0], "concentration0": [1.5, 0.7, 4.0]}),
    ("Binomial", {"total_count": 5, "probs": [0.2, 0.7]}), ("Binomial", {"total_count": [3.0, 40.0], "logits": [-1.0, 0.3]}), ("Categorical", {"probs": SHARES}),
    ("Categorical", {"logits": LOGITS}), ("Cauchy", {"loc": [0.0, 1.0], "scale": [1.0, 2.5]}), ("Chi2", {"df": [1.0, 3.5]}), ("ContinuousBernoulli", {"probs": [0.2, 0.5, 0.4995, 0.9]}),
    ("ContinuousBernoulli", {"logits": [-1.0, 0.0, 2.0]}), ("Dirichlet", {"concentration": [[0.5, 1.5, 2.0], [0.3, 0.2, 0.4]]}), ("Exponential", {"rate": [0.5, 2.0]}),
    ("FisherSnedecor", {"df1": [1.5, 3.0, 8.0], "df2": [2.0, 5.0, 9.0]}), ("Gamma", {"concentration": [0.5, 2.0, 9.0], "rate": [1.5, 0.7, 4.0]}), ("Geometric", {"probs": [0.2, 0.7]}),
    ("Geometric", {"logits": [-1.0, 0.7]}), ("Gumbel", {"loc": [0.0, 1.0], "scale": [1.0, 2.5]}), ("HalfCauchy", {"scale": [1.0, 2.5]}), ("HalfNormal", {"scale": [1.0, 2.5]}),
    ("InverseGamma", {"concentration": [1.5, 2.5, 9.0], "rate": [1.5, 0.7, 4.0]}), ("Kumaraswamy", {"concentration1": [0.5, 2.0], "concentration0": [1.5, 0.7]}),
    ("LKJCholesky", {"dim": 3, "concentration": [0.5, 2.0]}), ("Laplace", {"loc": [0.0, 1.0], "scale": [1.0, 2.5]}), ("LogNormal", {"loc": [0.0, 1.0], "scale": [1.0, 0.5]}),
    ("LogisticNormal", {"loc": [0.0, 1.0], "scale": [1.0, 0.5]}), ("LowRankMultivariateNormal", {"loc": [[0.0, 1.0], [2.0, 3.0]], "cov_factor": [[1.0], [0.5]], "cov_diag": [0.5, 1.0]}),
    ("Multinomial", {"total_count": 5, "probs": SHARES}), ("MultivariateNormal", {"loc": [1.0, 2.0], "covariance_matrix": MATRIX}),
    ("MultivariateNormal", {"loc": [[1.0, 2.0], [0.0, 0.0]], "scale_tril": LOWER}), ("MultivariateNormal", {"loc": [1.0, 2.0], "precision_matrix": MATRIX}),
    ("NegativeBinomial", {"total_count": [3.0, 1.0, 0.5], "probs": [0.2, 0.7, 0.5]}), ("Normal", {"loc": [[0.0, 1.0]], "scale": [[1.0], [2.5]]}), ("Normal", {"loc": 0.0, "scale": 2.0}),
    ("OneHotCategorical", {"probs": SHARES}), ("OneHotCategoricalStraightThrough", {"logits": LOGITS}), ("Pareto", {"scale": [1.0, 2.0], "alpha": [1.5, 3.0]}),
    ("Poisson", {"rate": [0.5, 3.0, 40.0]}), ("RelaxedBernoulli", {"temperature": [0.7], "probs": [0.2, 0.7]}), ("RelaxedOneHotCategorical", {"temperature": [1.5], "logits": LOGITS}),
    ("StudentT", {"df": [1.0, 2.0, 5.0], "loc": [0.0, 1.0, 2.0], "scale": [1.0, 2.0, 0.5]}), ("Uniform", {"low": [0.0, 1.0], "high": [1.0, 3.5]}),
    ("VonMises", {"loc": [0.0, 1.0], "concentration": [1.0, 4.0]}), ("Weibull", {"scale": [1.0, 2.0], "concentration": [1.5, 1.2]}), ("Wishart", {"df": [4.0, 5.5], "covariance_matrix": MATRIX}),
]
NAMES = [f"{name}-{'-'.join(arguments)}" for name, arguments in CASES]


def create(lib, name, arguments, dtype="float64"):
    """The distribution and its parameters, which have gradients."""
    given = {key: value if isinstance(value, int) else lib.tensor(value, dtype=getattr(lib, dtype), requires_grad=True) for key, value in arguments.items()}
    return getattr(lib.distributions, name)(**given), [value for value in given.values() if not isinstance(value, int)]


def numbers(value):
    return value.detach().numpy()


def close(expected, actual, tolerance):
    """Where PyTorch has a number. Its other results are checked without it."""
    assert tuple(expected.shape) == tuple(actual.shape) and str(expected.dtype) == f"torch.{actual.dtype}"
    left, right = numbers(expected), numbers(actual)
    known = np.isfinite(left)
    np.testing.assert_allclose(right[known], left[known], rtol=tolerance, atol=tolerance)


def compare(case, function, tolerance, slope_tolerance=None, dtype="float64"):
    """`function(library, distribution)` has the same result and the same gradients, or is missing in both."""
    results = []
    for lib in LIBRARIES:
        distribution, parameters = create(lib, *case, dtype)
        lib.manual_seed(7)
        try:
            result = function(lib, distribution)
        except NotImplementedError:
            results.append(None)
            continue
        slopes = None
        if result.requires_grad:
            weights = lib.arange(1, result.numel() + 1, dtype=result.dtype).reshape(tuple(result.shape))
            try:
                slopes = lib.autograd.grad((result * weights).sum(), parameters, allow_unused=True)
            except RuntimeError as error:  # A derivative that both do not have
                slopes = str(error).rstrip(".")
        results.append((result, slopes))
    expected, actual = results
    assert (expected is None) == (actual is None)
    if expected is None:
        return
    close(expected[0], actual[0], tolerance)
    if expected[1] is None or isinstance(expected[1], str):
        assert actual[1] == expected[1]
        return
    for left, right in zip(expected[1], actual[1]):
        if left is None or right is None:
            assert all(value is None or not bool((value != 0).any()) for value in (left, right))
        else:
            close(left, right, slope_tolerance or tolerance * 10)


def samples_of(lib, case, shape=(4,), dtype="float64"):
    torch.manual_seed(3)
    return lib.tensor(numbers(create(torch, *case, dtype)[0].sample(shape)))


def in_words(value):
    return re.sub(r"rustorch\.", "torch.", str(value))


def test_all_names_of_pytorch():
    for path in ("", ".constraints", ".transforms", ".utils", ".constraint_registry", ".kl"):
        official, own = eval(f"torch.distributions{path}"), eval(f"rustorch.distributions{path}")
        assert [name for name in getattr(official, "__all__", ()) if not hasattr(own, name)] == []
    from rustorch.distributions.normal import Normal

    assert Normal is rustorch.distributions.Normal


@pytest.mark.parametrize("case", CASES, ids=NAMES)
def test_properties(case):
    tolerance = 1e-6 if case[0] in ("VonMises", "Multinomial") else 1e-10  # PyTorch computes these two with fewer digits.
    for name in ("mean", "mode", "variance", "stddev"):
        compare(case, lambda lib, d: getattr(d, name), tolerance)
        compare(case, lambda lib, d: getattr(d.expand((3, *d.batch_shape)), name), tolerance)
    for name in ("entropy", "enumerate_support"):
        compare(case, lambda lib, d: getattr(d, name)(), tolerance, 1e-6)
    official, own = (create(lib, *case)[0] for lib in LIBRARIES)
    for name in ("batch_shape", "event_shape", "has_rsample", "has_enumerate_support"):
        assert in_words(getattr(own, name)) == in_words(getattr(official, name))
    assert type(own.support).__name__ == type(official.support).__name__
    assert in_words(repr(own)) == repr(official) and in_words(repr(own.expand((3, *own.batch_shape)))) == repr(official.expand((3, *official.batch_shape)))


@pytest.mark.parametrize("case", CASES, ids=NAMES)
def test_probabilities(case):
    tolerance = 1e-6 if case[0] == "VonMises" else 1e-9
    compare(case, lambda lib, d: d.log_prob(samples_of(lib, case)), tolerance, tolerance * 100)
    compare(case, lambda lib, d: d.log_prob(samples_of(lib, case, (2, 1))), tolerance, tolerance * 100)
    compare(case, lambda lib, d: d.cdf(samples_of(lib, case)), tolerance)
    compare(case, lambda lib, d: d.icdf(lib.full((3, *d.batch_shape), 0.3, dtype=lib.float64)), tolerance)
    compare(case, lambda lib, d: d.log_prob(samples_of(lib, case, dtype="float32")), 1e-3, 1e-2, "float32")


# Of `Wishart`, PyTorch draws good samples again and keeps the wrong ones.
SAME_SAMPLES = [(case, name) for case, name in zip(CASES, NAMES) if case[0] not in OTHER_GENERATOR | {"Wishart"}]


@pytest.mark.parametrize("case", [case for case, _ in SAME_SAMPLES], ids=[name for _, name in SAME_SAMPLES])
def test_samples_of_the_same_seed(case):
    for shape in ((4,), (2, 3)):
        compare(case, lambda lib, d: d.sample(shape), 1e-9)
        compare(case, lambda lib, d: d.rsample(shape), 1e-9, 5e-3)  # PyTorch's slopes of gamma samples have few digits.
        compare(case, lambda lib, d: d.expand((3, *d.batch_shape)).sample(shape), 1e-9)
        compare(case, lambda lib, d: d.sample(shape), 1e-3, dtype="float32")


def test_generalized_pareto():
    """PyTorch 2.9.1 only takes float32 here."""
    case = ("GeneralizedPareto", {"loc": [0.0, 1.0, 0.0], "scale": [1.0, 2.0, 1.0], "concentration": [0.3, 0.0, -0.5]})
    for function in (
        lambda lib, d: d.log_prob(samples_of(lib, case, dtype="float32")), lambda lib, d: d.cdf(samples_of(lib, case, dtype="float32")), lambda lib, d: d.sample((4,)), lambda lib, d: d.entropy(),
        lambda lib, d: d.icdf(lib.full((3,), 0.3)), lambda lib, d: d.mean, lambda lib, d: d.variance,
    ):
        compare(case, function, 1e-4, 1e-3, "float32")
    own, _ = create(rustorch, *case)
    value = own.sample((5,))
    np.testing.assert_allclose(own.icdf(own.cdf(value)).detach().numpy(), value.numpy(), rtol=1e-9, atol=1e-9)




@pytest.mark.parametrize("first", [case for case in CASES if case[0] != "Wishart"], ids=[name for name in NAMES if "Wishart" not in name])
def test_divergences(first):
    for second in (case for case in CASES if case[0] != "Wishart"):
        if (first[0], second[0]) == ("Pareto", "Normal") and isinstance(second[1]["loc"], list):
            continue  # With several rows, PyTorch marks the wrong ones as infinite.
        results = []
        for lib in LIBRARIES:
            (p, left), (q, right) = create(lib, *first), create(lib, *second)
            try:
                result = lib.distributions.kl_divergence(p, q)
            except (NotImplementedError, RuntimeError, ValueError) as error:  # No formula, or shapes that do not fit
                results.append(isinstance(error, NotImplementedError))
                continue
            finite = lib.where(lib.isfinite(result), result, lib.zeros_like(result))
            slopes = lib.autograd.grad(finite.sum(), left + right, allow_unused=True) if bool(lib.isfinite(result).all()) and result.requires_grad else ()
            results.append((result, slopes))
        expected, actual = results
        if isinstance(expected, bool):
            assert actual == expected, second[0]
            continue
        np.testing.assert_array_equal(np.isfinite(numbers(expected[0])), np.isfinite(numbers(actual[0])))
        close(expected[0], actual[0], 1e-8)
        assert len(expected[1]) == len(actual[1]), second[0]
        for left, right in zip(expected[1], actual[1]):
            if left is not None:
                np.testing.assert_allclose(np.zeros(1) if right is None else numbers(right), numbers(left), rtol=1e-7, atol=1e-7, err_msg=second[0])


X = [[-1.3, 0.2, 0.7], [0.4, -0.6, 2.1]]
TRANSFORMS = {
    "ExpTransform()": X, "SigmoidTransform()": X, "SoftplusTransform()": X, "TanhTransform()": X, "AbsTransform()": X, "AffineTransform(1., -2.)": X, "CorrCholeskyTransform()": X,
    "SoftmaxTransform()": X, "StickBreakingTransform()": X, "PowerTransform(t([-1., 2., 3.]))": [[1.3, 0.2, 0.7]], "AffineTransform(t([1., 2., 3.]), t([-1., 2., 3.]), event_dim=1)": X,
    "IndependentTransform(D.ExpTransform(), 1)": X, "ComposeTransform([D.AffineTransform(1., 2.), D.SigmoidTransform(), D.StickBreakingTransform()])": X,
    "ComposeTransform([D.StickBreakingTransform(), D.AffineTransform(0., 2.)])": X, "ReshapeTransform((3,), (1, 3))": X, "identity_transform": X,
    "CatTransform([D.ExpTransform(), D.TanhTransform()], dim=1, lengths=[1, 2])": X, "StackTransform([D.ExpTransform(), D.TanhTransform(), D.identity_transform], dim=1)": X,
    "CumulativeDistributionTransform(D.Normal(t(.5), t(2.)))": X, "LowerCholeskyTransform()": [[0.3, 5.0], [0.5, -0.2]], "PositiveDefiniteTransform()": [[0.3, 5.0], [0.5, -0.2]],
}


@pytest.mark.parametrize("code", TRANSFORMS)
def test_transforms(code):
    results = []
    for lib in LIBRARIES:
        def t(value, slope=False):
            return lib.tensor(value, dtype=lib.float64, requires_grad=slope)

        transform = eval("D." + code, {"D": lib.distributions, "t": t})
        x = t(TRANSFORMS[code], True)
        y = transform(x)
        found = [y, transform.inv(y.detach()), lib.autograd.grad((y**2).sum(), x, retain_graph=True)[0]]
        try:
            found.append(transform.log_abs_det_jacobian(x, y))
            found += [transform.inv.log_abs_det_jacobian(y, x), *(lib.autograd.grad(found[-1].sum(), x, retain_graph=True) if found[-1].requires_grad else ())]
        except NotImplementedError:
            found.append(None)
        cached = transform.with_cache(1)
        words = [
            repr(transform), repr(transform.inv), repr(transform.domain), repr(transform.codomain), transform.bijective, transform.domain.event_dim, transform.codomain.event_dim,
            tuple(transform.forward_shape(x.shape)), tuple(transform.inverse_shape(y.shape)), transform.inv.inv is transform, cached.inv(cached(x)) is x, repr(copy.deepcopy(transform)),
            repr(pickle.loads(pickle.dumps(transform))), bool(transform.codomain.check(y).all()),
        ]
        results.append((found, words))
    (expected, words), (actual, own_words) = results
    assert [in_words(word) for word in own_words] == [in_words(word) for word in words]
    assert len(expected) == len(actual)
    for left, right in zip(expected, actual):
        assert left is right is None or close(left, right, 1e-9) is None


CONSTRAINTS = [
    "boolean", "corr_cholesky", "lower_cholesky", "lower_triangular", "nonnegative", "nonnegative_integer", "one_hot", "positive", "positive_definite", "positive_integer", "positive_semidefinite",
    "real", "real_vector", "simplex", "square", "symmetric", "unit_interval", "greater_than(1.)", "greater_than_eq(1.)", "less_than(1.)", "interval(-1., 1.)", "half_open_interval(0., 1.)",
    "integer_interval(0, 2)", "multinomial(3)", "independent(C.positive, 1)", "MixtureSameFamilyConstraint(C.positive)",
]


@pytest.mark.parametrize("code", CONSTRAINTS)
def test_constraints(code):
    results = []
    for lib in LIBRARIES:
        constraint = eval("C." + code, {"C": lib.distributions.constraints})
        found = [repr(constraint), constraint.event_dim, constraint.is_discrete]
        for value in ([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.6, 0.8]], [[2.0, 0.5], [0.5, 1.0]], [[1.0, 2.0], [2.0, 1.0]], [[0.2, 0.8], [-1.0, 3.0]]):
            found.append(constraint.check(lib.tensor(value, dtype=lib.float64)).tolist())
        for registry in (lib.distributions.biject_to, lib.distributions.transform_to):
            try:
                transform = registry(constraint)
                found += [repr(transform), np.round(numbers(transform(lib.tensor([[0.3, -1.2, 0.5], [0.7, 2.0, -0.1], [0.4, 0.1, 0.9]], dtype=lib.float64))), 9).tolist()]
            except NotImplementedError as error:
                found.append(str(error))
        results.append(found)
    assert results[0] == results[1]


COMBINED = {
    "mixture": "D.MixtureSameFamily(D.Categorical(t([.3, .7])), D.Normal(t([-1., 2.]), t([1., .5])))",
    "mixture of vectors": "D.MixtureSameFamily(D.Categorical(t([.3, .7])), D.Independent(D.Normal(t([[0., 1., 2.], [3., 4., 5.]]), 1.), 1))",
    "independent": "D.Independent(D.Normal(t([[0., 1.], [2., 3.]]), 1.), 1)", "turned": "D.TransformedDistribution(D.Normal(t([0., 1.]), 1.), D.AffineTransform(t([0., 1.]), t([1., -2.])))",
    "several": "D.TransformedDistribution(D.Normal(t([0., 1.]), 1.), [D.TanhTransform(), D.AffineTransform(1., 3.)])",
    "wider": "D.TransformedDistribution(D.Normal(t([[0., 1.]]), 1.), D.StickBreakingTransform())",
}


@pytest.mark.parametrize("name", COMBINED)
def test_combined(name):
    results = []
    for lib in LIBRARIES:
        d = eval(COMBINED[name], {"D": lib.distributions, "t": lambda value: lib.tensor(value, dtype=lib.float64)})
        torch.manual_seed(2)
        value = lib.tensor(eval(COMBINED[name], {"D": torch.distributions, "t": lambda value: torch.tensor(value, dtype=torch.float64)}).sample((4,)).numpy())
        lib.manual_seed(5)
        found = [d.sample((4,)), d.log_prob(value), d.expand((3, *d.batch_shape)).log_prob(value[:3].reshape(3, *d.batch_shape, *d.event_shape)), d.expand((3, *d.batch_shape)).sample((2,))]
        for function in (lambda: d.cdf(value), lambda: d.icdf(lib.full(tuple(value.shape), 0.3, dtype=lib.float64)), lambda: d.rsample((2,)), lambda: d.entropy(), lambda: d.mean, lambda: d.variance):
            try:
                found.append(function())
            except NotImplementedError:
                found.append(None)
        results.append((found, [tuple(d.batch_shape), tuple(d.event_shape), repr(d.support), d.has_rsample]))
    assert results[0][1] == results[1][1]
    for left, right in zip(results[0][0], results[1][0]):
        assert left is right is None or close(left, right, 1e-9) is None


ERRORS = [
    "D.Normal(0., -1.)", "D.Normal('a', 1.)", "D.Normal(0., 1.).log_prob(1.)", "D.Normal(t([0., 1.]), 1.).log_prob(t([1., 2., 3.]))", "D.Exponential(1.).log_prob(t(-1.))", "D.Bernoulli()",
    "D.Bernoulli(.5, .5)", "D.Bernoulli(1.5)", "D.Bernoulli(.5).log_prob(t(.3))", "D.Bernoulli(.5).rsample()", "D.Bernoulli(.5).cdf(t(1.))", "D.Binomial(t([2., 3.]), .5).entropy()",
    "D.Binomial(t([2., 3.]), t([.5, .5])).enumerate_support()", "D.Categorical(t(.5))", "D.Categorical(t([.2, .8])).log_prob(t(2))", "D.Dirichlet(t(.5))", "D.Uniform(1., 0.)",
    "D.Uniform(0., 1.).log_prob(t(2.))", "D.Multinomial(t(3.), t([.5, .5]))", "D.MultivariateNormal(t(0.), t([[1.]]))", "D.MultivariateNormal(t([0., 0.]))", "D.MultivariateNormal(t([0., 0.]), t([1., 1.]))",
    "D.LowRankMultivariateNormal(t([0., 0.]), t([[1.]]), t([1.]))", "D.LKJCholesky(1)", "D.Wishart(t(1.), t([[1., 0.], [0., 1.]]))", "D.Independent(D.Normal(0., 1.), 1)",
    "D.MixtureSameFamily(D.Normal(0., 1.), D.Normal(0., 1.))", "D.MixtureSameFamily(D.Categorical(t([.5, .5, .5])), D.Normal(t([0., 1.]), 1.))", "D.TransformedDistribution(D.Normal(0., 1.), 3)",
    "D.TransformedDistribution(D.Normal(0., 1.), D.StickBreakingTransform())", "D.Poisson(1.).entropy()", "D.StudentT(-1.)", "D.kl_divergence(D.Normal(0., 1.), D.Cauchy(0., 1.))",
    "D.kl_divergence(D.Binomial(3, .5), D.Binomial(4, .5))", "D.NegativeBinomial(3., 1.)", "D.Uniform(0., 1.).support.nothing", "D.ExpTransform(cache_size=3)", "D.ReshapeTransform((2,), (3,))",
    "D.AbsTransform().log_abs_det_jacobian(t(1.), t(1.))", "D.CorrCholeskyTransform().forward_shape((2,))", "D.constraints.dependent.check(t(1.))", "D.constraints.dependent.event_dim",
    "D.Distribution.set_default_validate_args(3)", "D.utils.vec_to_tril_matrix(t([1., 2., 3., 4., 5.]))", "D.utils.tril_matrix_to_vec(t([[1., 2.], [3., 4.]]), 5)",
]


@pytest.mark.parametrize("code", ERRORS)
def test_errors(code):
    errors = []
    for lib in LIBRARIES:
        with pytest.raises(Exception) as error:
            eval(code, {"D": lib.distributions, "t": lib.tensor})
        errors.append((type(error.value), in_words(error.value)))
    assert errors[0] == errors[1]


def test_helpers():
    results = []
    for lib in LIBRARIES:
        utils = lib.distributions.utils
        square = lib.arange(9.0).reshape(3, 3)
        results.append([
            *utils.broadcast_all(1.0, lib.tensor([1.0, 2.0])), utils.tril_matrix_to_vec(square), utils.tril_matrix_to_vec(square, -1), utils.vec_to_tril_matrix(lib.arange(6.0)),
            utils.vec_to_tril_matrix(lib.arange(3.0), -1), utils.probs_to_logits(lib.tensor([0.0, 0.5])), utils.logits_to_probs(lib.tensor([0.0, 0.5]), True), utils.clamp_probs(lib.tensor([0.0, 1.0])),
        ])
    for left, right in zip(*results):
        close(left, right, 1e-6)


def test_own_classes():
    for lib in LIBRARIES:
        D = lib.distributions

        class Mine(D.ExponentialFamily):
            arg_constraints = {}
            support = D.constraints.positive
            _mean_carrier_measure = 0

            def __init__(self, rate):
                self.rate = lib.tensor(rate, dtype=lib.float64)
                super().__init__()

            @property
            def _natural_params(self):
                return (-self.rate,)

            def _log_normalizer(self, x):
                return -(-x).log()

        assert Mine(2.0).entropy().item() == pytest.approx(1 - math.log(2))
        assert D.kl_divergence(Mine(2.0), Mine(3.0)).item() == pytest.approx(D.kl_divergence(D.Exponential(2.0), D.Exponential(3.0)).item())

        class Unit(D.Normal):
            def __init__(self, loc):
                super().__init__(loc, 1.0)

        with pytest.raises(NotImplementedError, match="Subclass Unit of Normal that defines a custom __init__ method must also define a custom .expand"):
            Unit(2.0).expand((3,))

        @D.register_kl(Mine, D.Normal)
        def divergence(p, q):
            return "mine"

        assert D.kl_divergence(Mine(2.0), D.Normal(0.0, 1.0)) == "mine"
        assert D.Normal(0.0, -1.0, validate_args=False).scale.item() == -1
        with pytest.warns(FutureWarning):
            assert tuple(D.Normal(0.0, 1.0).sample_n(3).shape) == (3,)


def test_missing_second_gradient_is_an_error():
    """The generic formulas need gradients of gradients for the slope, so `backward` must not leave it out silently."""
    D = rustorch.distributions
    rate = rustorch.tensor(2.0, requires_grad=True)
    entropy = D.ExponentialFamily.entropy(D.Exponential(rate))
    assert entropy.item() == pytest.approx(1 - math.log(2))
    with pytest.raises(NotImplementedError, match="ExponentialFamily.entropy"):
        entropy.backward()


def test_where_pytorch_is_wrong():
    D = rustorch.distributions

    def t(value):
        return rustorch.tensor(value, dtype=rustorch.float64)

    grid = rustorch.linspace(0.0005, 0.9995, 1000, dtype=rustorch.float64)
    peaked = D.Kumaraswamy(t(3.0), t(4.0))
    assert peaked.mode.item() == pytest.approx(grid[peaked.log_prob(grid).argmax()].item(), abs=1e-3)
    assert D.Weibull(t(2.0), t(0.8)).mode.item() == 0
    alpha = t([1.5, 3.0]).requires_grad_()
    result = D.kl_divergence(D.Pareto(t([1.0, 2.0]), alpha), D.Normal(t([[0.0], [1.0]]), t(1.0)))
    assert result.isinf().tolist() == [[True, False], [True, False]]
    result[:, 1].sum().backward()
    assert bool(alpha.grad.isfinite().all())

    p, q = D.Wishart(t(4.0), t(MATRIX)), D.Wishart(t(5.0), scale_tril=t(LOWER))
    rustorch.manual_seed(1)
    x = p.sample((40000,))
    assert D.kl_divergence(p, q).item() == pytest.approx((p.log_prob(x) - q.log_prob(x)).mean().item(), abs=0.02)
    assert D.kl_divergence(p, p).item() == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(x.mean(0).numpy(), p.mean.numpy(), rtol=0.03)
    np.testing.assert_allclose(x.var(0).numpy(), p.variance.numpy(), rtol=0.06)


def test_wishart_samples_have_gradients():
    lower = rustorch.tensor(LOWER, dtype=rustorch.float64, requires_grad=True)
    rustorch.manual_seed(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = rustorch.distributions.Wishart(rustorch.tensor(5.0, dtype=rustorch.float64), scale_tril=lower).rsample((3,))
    x.sum().backward()
    assert bool((lower.grad != 0).any())


@pytest.mark.parametrize("code", [
    "l.poisson(l.full((40,), 3.5))", "l.poisson(l.full((40,), 60.0))", "l.binomial(l.full((40,), 9.0), l.full((40,), 0.3))", "l.binomial(l.full((40,), 200.0), l.full((40,), 0.7))",
    "l.empty(40).geometric_(0.2)", "l.empty(40).log_normal_(0.5, 1.5)", "l.empty(40).cauchy_(1.0, 2.0)",
])
def test_random_functions_of_the_same_seed(code):
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(11)
        results.append((eval(code, {"l": lib}), lib.rand(3)))  # The generator also continues at the same place.
    for left, right in zip(*results):
        close(left, right, 1e-5)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [1e-4, 1e-3, 1e-2])
def test_samples_of_tiny_shapes(shape, dtype):
    """Most gamma samples are too small for a number here, and must not become nan."""
    for name, parameters in (("Dirichlet", lambda a: (a,)), ("Beta", lambda a: (a, a)), ("Gamma", lambda a: (a, 1.0))):
        results = []
        for lib in LIBRARIES:
            lib.manual_seed(3)
            a = lib.full((500, 2), shape, dtype=getattr(lib, dtype), requires_grad=True)
            sample = getattr(lib.distributions, name)(*parameters(a)).rsample()
            sample[:, 0].sum().backward()
            results.append((sample, a.grad))
        close(results[0][0], results[1][0], 1e-6)
        assert bool(results[1][1].isfinite().all())
        if dtype == "float64":  # In float32, PyTorch's slopes of samples next to 1 are only rounding errors.
            np.testing.assert_allclose(numbers(results[1][1]), numbers(results[0][1]), rtol=1e-2, atol=1e-6)


@pytest.mark.parametrize("sample, shape, total, slope", [
    (0.9999, 10.0, 10.001, 0.105155461), (0.99999999, 100.0, 100.000001, 0.010050165), (0.999999999, 1000.0, 1000.000001, 0.0010005), (0.3, 2.0, 5.0, 0.199298451), (0.7, 1.0, 2.0, 0.832241536),
])
def test_slopes_of_beta_samples(sample, shape, total, slope):
    """The first ones have a second shape near 0, which stretches the integral far out."""
    values = [rustorch.tensor([value], dtype=rustorch.float64) for value in (sample, shape, total)]
    assert values[0]._dirichlet_slope(*values[1:]).item() == pytest.approx(slope, rel=1e-6)


def test_dirichlet_with_one_choice():
    for shapes in ([2.0], [1e8, 1e-9]):
        a = rustorch.tensor(shapes, requires_grad=True)
        rustorch.distributions.Dirichlet(a).rsample()[0].backward()
        assert a.grad.abs().max().item() < 1e-20


@pytest.mark.parametrize("count", [1e9, 1e12, 1e15])
def test_binomial_of_large_counts(count):
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(5)
        results.append(lib.binomial(lib.full((500,), count, dtype=lib.float64), lib.full((500,), 0.3, dtype=lib.float64)))
    close(*results, 1e-12)


def test_subclasses_of_transforms_and_distributions():
    for lib in LIBRARIES:
        D = lib.distributions

        class Own(D.TanhTransform):
            pass

        class Unit(D.Gumbel):
            def __init__(self, loc):
                super().__init__(loc, 1.0)

        assert Own() == D.TanhTransform() and D.TanhTransform() == Own() and D.TanhTransform() != D.ExpTransform()
        with pytest.raises(NotImplementedError, match="custom .expand"):
            Unit(0.0).expand((2,))
