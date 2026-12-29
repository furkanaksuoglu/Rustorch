"""Functions with their own gradient, hooks, derivatives of functions and checkpoints, compared with official PyTorch."""

import gc
import re
import warnings
import weakref
from collections import namedtuple

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad
import torch.func
import torch.utils.checkpoint

import rustorch

LIBRARIES = (torch, rustorch)


def plain(value):
    """Tensors as `(numbers, shape, dtype, requires_grad)`, also within tuples, lists and dicts."""
    if isinstance(value, LIBRARIES[0].Tensor) or isinstance(value, LIBRARIES[1].Tensor):
        return {"numbers": value.detach().numpy(), "about": (tuple(value.shape), str(value.dtype).replace("torch.", ""), value.requires_grad)}
    if isinstance(value, (tuple, list)):
        return [plain(part) for part in value]
    return {key: plain(part) for key, part in value.items()} if isinstance(value, dict) else value


def same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, list):
        assert isinstance(right, list) and len(left) == len(right), (left, right)
        for one, other in zip(left, right):
            same(one, other)
    elif isinstance(left, np.ndarray):
        np.testing.assert_allclose(right, left, rtol=1e-5, atol=1e-6)
    else:
        assert left == right


def both(scenario):
    """The same result in both libraries, or an error in both."""
    results = []
    for lib in LIBRARIES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                results.append(plain(scenario(lib)))
            except (RuntimeError, ValueError, TypeError, NotImplementedError, AssertionError) as error:
                results.append(("error", error))
    failed = [isinstance(result, tuple) for result in results]
    assert failed[0] == failed[1], results
    if not failed[0]:
        same(*results)
    return results


def cases(table):
    return pytest.mark.parametrize("scenario", list(table.values()), ids=list(table))


def vector(lib, *values, grad=False):
    return lib.tensor(values, dtype=lib.float64, requires_grad=grad)


# Functions of the user


def custom(lib, backward, forward=lambda ctx, x, k=2: x * k, **more):
    methods = {"forward": staticmethod(forward), "backward": staticmethod(backward), **{name: staticmethod(method) for name, method in more.items()}}
    return type("Own", (lib.autograd.Function,), methods).apply


def run(lib, function, *more):
    x = vector(lib, 0.5, 2.0, grad=True)
    result = function(x, *more)
    first = result[0] if isinstance(result, tuple) else result
    first.sum().backward()
    return result, x.grad


def dirty(ctx, x):
    ctx.mark_dirty(x)
    return x.add_(1)


def powers(ctx, x):
    ctx.save_for_backward(x, x.exp())
    return x**2, x**3


def without_materialized(ctx, x):
    ctx.set_materialize_grads(False)
    return x * 2, x * 3


def constant_part(ctx, x):
    second = x * 3
    ctx.mark_non_differentiable(second)
    return x * 2, second, x > 1


def written(lib):
    x = vector(lib, 1.0, 2.0, grad=True)
    middle = x * 1
    result = custom(lib, lambda ctx, g: g * 5, dirty)(middle)
    result.sum().backward()
    return result is middle, middle, x.grad


def dirty_without_return(ctx, x):
    ctx.mark_dirty(x)
    x.add_(1)
    return x * 1


def separate_context(lib):
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:2], output[0])

    def vjp(ctx, g, h):
        x, y, _ = ctx.saved_tensors
        return g * y + h, g * x + h, None

    function = type("Own", (lib.autograd.Function,), {
        "forward": staticmethod(lambda x, y, k=2: (x * y, x + y)), "setup_context": staticmethod(setup_context), "vjp": staticmethod(vjp),
    })
    x, y = vector(lib, 0.5, 2.0, grad=True), vector(lib, 3.0, 4.0, grad=True)
    p, q = function.apply(x, y)
    (p * q).sum().backward()
    return p, q, p.grad_fn == q.grad_fn, p.output_nr, q.output_nr, p.grad_fn.name(), x.grad, y.grad


def own_second_derivative(lib):
    def forward(ctx, x):
        result = x.exp()
        ctx.save_for_backward(result, x)
        return result

    def backward(ctx, g):
        result, x = ctx.saved_tensors
        return g * result * x

    x = vector(lib, 0.5, 2.0, grad=True)
    (first,) = lib.autograd.grad(custom(lib, backward, forward)(x).sum(), x, create_graph=True)
    (second,) = lib.autograd.grad(first.sum(), x, create_graph=True)
    return first, second, lib.autograd.grad(second.sum(), x)


def shown(lib):
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = k
        return x * k

    y = custom(lib, lambda ctx, g: (g, None), forward)(vector(lib, 1.0, 2.0, grad=True), 3)
    node = y.grad_fn
    return node.name(), type(node).__name__, node.saved_tensors, node.needs_input_grad, node.k, isinstance(node, lib.autograd.graph.Node), len(node.next_functions)


def only_jvp(lib):
    def forward(ctx, x):
        ctx.save_for_forward(x)
        ctx.save_for_backward(x)
        return x**2

    function = type("Own", (lib.autograd.Function,), {"forward": staticmethod(forward), "jvp": staticmethod(lambda ctx, t: 2 * ctx.saved_tensors[0] * t)})
    forward_ad = lib.autograd.forward_ad
    with forward_ad.dual_level():
        return tuple(value.detach() for value in forward_ad.unpack_dual(function.apply(forward_ad.make_dual(vector(lib, 1.0, 2.0), vector(lib, 3.0, 4.0)))))


FUNCTIONS = {
    "simple": lambda lib: run(lib, custom(lib, lambda ctx, g: g * 7)),
    "setting": lambda lib: run(lib, custom(lib, lambda ctx, g, _=None: (g, None)), 3),
    "extra none": lambda lib: run(lib, custom(lib, lambda ctx, g: (g, None, None))),
    "too few": lambda lib: run(lib, custom(lib, lambda ctx, g: ())),
    "too many": lambda lib: run(lib, custom(lib, lambda ctx, g: (g, g))),
    "for a number": lambda lib: run(lib, custom(lib, lambda ctx, g: (g, g)), 3),
    "no tensor": lambda lib: run(lib, custom(lib, lambda ctx, g: 3)),
    "wrong shape": lambda lib: run(lib, custom(lib, lambda ctx, g: lib.ones(3))),
    "larger shape": lambda lib: run(lib, custom(lib, lambda ctx, g: lib.ones(3, 2))),
    "other dtype": lambda lib: run(lib, custom(lib, lambda ctx, g: g.float())),
    "two results": lambda lib: run(lib, custom(lib, lambda ctx, g, h: g * ctx.saved_tensors[1] + h, powers)),
    "missing gradient": lambda lib: run(lib, custom(lib, lambda ctx, g, h: g if h is None else h, without_materialized)),
    "constant result": lambda lib: run(lib, custom(lib, lambda ctx, g, h, i: g, constant_part)),
    "a list": lambda lib: custom(lib, None, lambda ctx, x: [x * 2, 5])(vector(lib, 1.0, grad=True)),
    "a number": lambda lib: run(lib, custom(lib, lambda ctx, g, _: g, lambda ctx, x: (x * 2, 5))),
    "input as result": lambda lib: run(lib, custom(lib, lambda ctx, g: g * 2, lambda ctx, x: x)),
    "dirty": written, "dirty leaf": lambda lib: run(lib, custom(lib, lambda ctx, g: g, dirty)),
    "dirty not returned": lambda lib: custom(lib, None, dirty_without_return)(vector(lib, 1.0, grad=True) * 1),
    "saved number": lambda lib: custom(lib, None, lambda ctx, x: ctx.save_for_backward(3) or x * 2)(vector(lib, 1.0, grad=True)),
    "no forward": lambda lib: lib.autograd.Function.apply(vector(lib, 1.0, grad=True)),
    "no backward": lambda lib: run(lib, type("Own", (lib.autograd.Function,), {"forward": staticmethod(lambda ctx, x: x * 2)}).apply),
    "separate context": separate_context, "second derivative": own_second_derivative, "shown": shown, "only jvp": only_jvp,
}


@cases(FUNCTIONS)
def test_functions_of_the_user(scenario):
    both(scenario)


@pytest.mark.parametrize("lib", LIBRARIES)
def test_messages_of_functions(lib):
    for name, message in {
        "too few": "returned an incorrect number of gradients (expected 1, got 0)", "for a number": "the corresponding forward input was not a Variable",
        "no tensor": "expected Variable or None (got int)", "wrong shape": "returned an invalid gradient at index 0 - got [3] but expected shape compatible with [2]",
        "dirty leaf": "a leaf Variable that requires grad has been used in an in-place operation.", "dirty not returned": "marked as dirty during the forward method were not returned",
        "no backward": "You must implement either the backward or vjp method",
    }.items():
        with pytest.raises((RuntimeError, NotImplementedError), match=re.escape(message)):
            FUNCTIONS[name](lib)


@pytest.mark.parametrize("lib", LIBRARIES)
def test_saved_tensors_are_freed(lib):
    def forward(ctx, x):
        result = x.exp()
        ctx.save_for_backward(result)
        return result

    x = vector(lib, 1.0, 2.0, grad=True)
    y = custom(lib, lambda ctx, g: g * ctx.saved_tensors[0], forward)(x)
    y.sum().backward()
    for again in (lambda: y.sum().backward(), lambda: y.grad_fn.saved_tensors):
        with pytest.raises((RuntimeError, ValueError), match="a second time"):
            again()
    # Without a cycle, the memory is free right away.
    x = vector(lib, 1.0, grad=True)
    found, y = weakref.ref(x), custom(lib, lambda ctx, g: g, forward)(x)
    del x, y
    gc.collect()
    assert found() is None


@pytest.mark.parametrize("lib", LIBRARIES)
def test_once_differentiable(lib):
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x**2

    once = lib.autograd.function.once_differentiable(lambda ctx, g: 2 * g * ctx.saved_tensors[0])
    x = vector(lib, 1.0, 2.0, grad=True)
    function = custom(lib, once, forward)
    assert lib.autograd.grad(function(x).sum(), x)[0].tolist() == [2, 4]
    (first,) = lib.autograd.grad((function(x) * x).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        first.sum().backward()


# Hooks


def hooked(hook, more=lambda y: None):
    def scenario(lib):
        x = vector(lib, 1.0, 2.0, grad=True)
        y = x * 2
        y.register_hook(lambda g: hook(lib, g))
        more(y)
        (y * y).sum().backward()
        return x.grad, y.grad

    return scenario


def order(lib):
    x, log = vector(lib, 1.0, 2.0, grad=True), []
    y = x * x
    handles = [
        y.grad_fn.register_hook(lambda inputs, outputs: log.append(["after", inputs, outputs])), y.grad_fn.register_prehook(lambda outputs: (outputs[0] * 2,)),
        x.register_hook(lambda g: log.append(["x", g])), x.register_post_accumulate_grad_hook(lambda p: log.append(["added", p is x, p.grad.clone()])),
    ]
    y.sum().backward(retain_graph=True)
    for handle in handles:
        handle.remove()
    y.sum().backward()
    return log, x.grad


def for_nodes(lib):
    x = vector(lib, 1.0, 2.0, grad=True)
    y = x * 2
    y.grad_fn.register_hook(lambda inputs, outputs: (inputs[0],) * 3)
    y.sum().backward()


def multi(mode):
    def scenario(lib):
        a, b, c = (vector(lib, 1.0, 2.0, grad=True) for _ in range(3))
        log = []
        handle = lib.autograd.graph.register_multi_grad_hook((a, b, c), log.append, mode=mode)
        (a * 2 + b * 3).sum().backward()
        count = len(log)
        handle.remove()
        (a * c).sum().backward()
        return count, len(log), log if mode == "all" else None

    return scenario


def edges(lib):
    x = vector(lib, 1.0, 2.0, grad=True)
    y = x * 2
    edge = lib.autograd.graph.get_gradient_edge(y)
    total = (y * y).sum()
    return edge.node.name(), edge.output_nr, lib.autograd.grad(total, edge, retain_graph=True), lib.autograd.grad(edge, x, lib.ones(2).double())


def saved_tensors(lib):
    x, y, log = vector(lib, 2.0, 3.0, grad=True), vector(lib, 5.0, 6.0, grad=True), []
    with lib.autograd.graph.saved_tensors_hooks(lambda v: log.append("pack") or v.numpy().copy(), lambda v: log.append("unpack") or lib.from_numpy(v)):
        z = x * y
    z.sum().backward()
    return log, x.grad, y.grad


def disabled(lib):
    with lib.autograd.graph.disable_saved_tensors_hooks("not here"), lib.autograd.graph.saved_tensors_hooks(lambda v: v, lambda v: v):
        pass


def bad_unpack(lib):
    x = vector(lib, 2.0, grad=True)
    with lib.autograd.graph.saved_tensors_hooks(lambda v: v, lambda v: 3):
        z = x * x
    z.sum().backward()


def chosen_inputs(lib):
    x = vector(lib, 1.0, 2.0, grad=True)
    y = x * 2
    (y * y).sum().backward(inputs=[y])
    return x.grad, y.grad


def with_graph(lib):
    x = vector(lib, 1.0, 2.0, grad=True)
    (x**3).sum().backward(create_graph=True)
    return x.grad, lib.autograd.grad(x.grad.sum(), x)


HOOKS = {
    "changed": hooked(lambda lib, g: g * 3), "none": hooked(lambda lib, g: None), "wrong shape": hooked(lambda lib, g: lib.ones(3)), "wrong type": hooked(lambda lib, g: 3),
    "wrong dtype": hooked(lambda lib, g: g.float()), "retained": hooked(lambda lib, g: g * 10, lambda y: y.retain_grad()), "order": order, "node": for_nodes,
    "all": multi("all"), "any": multi("any"), "edges": edges, "saved": saved_tensors, "disabled": disabled, "bad unpack": bad_unpack, "inputs": chosen_inputs, "create_graph": with_graph,
    "no gradient": lambda lib: lib.ones(2).register_hook(print), "not a leaf": lambda lib: (vector(lib, 1.0, grad=True) * 2).register_post_accumulate_grad_hook(print),
    "retain constant": lambda lib: lib.ones(2).retain_grad(), "no inputs": lambda lib: (vector(lib, 1.0, grad=True) * 2).sum().backward(inputs=[]),
    "batched": lambda lib: (lambda x: lib.autograd.grad(x**2, x, lib.eye(2).double(), is_grads_batched=True))(vector(lib, 1.0, 2.0, grad=True)),
    "materialized": lambda lib: lib.autograd.grad((vector(lib, 1.0, grad=True) * 2).sum(), vector(lib, 1.0, grad=True), materialize_grads=True),
    "numbers of gradients": lambda lib: lib.autograd.backward([vector(lib, 1.0, grad=True) * 2] * 2, [lib.ones(1).double()]),
    "metadata": lambda lib: (lambda y: (y.grad_fn.metadata.update(a=3), (y + 1).grad_fn.next_functions[0][0].metadata))(vector(lib, 1.0, grad=True) * 2),
}


@cases(HOOKS)
def test_hooks(scenario):
    both(scenario)


@pytest.mark.parametrize("lib", LIBRARIES)
def test_anomaly_mode(lib):
    x = vector(lib, 0.0, 0.0, grad=True)
    with pytest.warns(UserWarning, match="Error detected in DivBackward0"), lib.autograd.set_detect_anomaly(True):
        assert lib.is_anomaly_enabled()
        with pytest.raises(RuntimeError, match="Function 'DivBackward0' returned nan values in its 0th output"):
            (x / 0 * 0).sum().backward()
    assert not lib.is_anomaly_enabled()


# Derivatives of functions


def cube(x):
    return (x**3).sum()


def mixed(x, y):
    return x * x * y, (y * x).sum()


def product(x, y):
    return (x * x * y * y).sum()


X, Y = (1.0, 2.0), (3.0, 4.0)
OF_FUNCTIONS = {
    "powers": (lambda x: x**3, 1), "sum": (lambda x: x.sum(), 1), "cube": (cube, 1), "mixed": (mixed, 2), "product": (product, 2), "one input": (lambda x, y: x * 2, 2),
    "constant": (lambda x: x.detach() * 2, 1),
}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("name", OF_FUNCTIONS)
def test_autograd_functional(name, create_graph, strict):
    function, count = OF_FUNCTIONS[name]
    options = {"create_graph": create_graph, "strict": strict}

    def each(tool, vector_of):
        def scenario(lib):
            inputs = (vector(lib, *X), vector(lib, *Y))[:count]
            v = vector_of(lib, function, inputs)
            return getattr(lib.autograd.functional, tool)(function, inputs if count > 1 else inputs[0], *v, **options)

        return scenario

    def like_result(lib, function, inputs):
        result = function(*inputs)
        found = tuple(lib.ones_like(part) * 2 for part in result) if isinstance(result, tuple) else lib.ones_like(result) * 2
        return (found,)

    def like_inputs(lib, function, inputs):
        found = tuple(value.flip(0) for value in inputs)
        return (found if count > 1 else found[0],)

    both(each("vjp", like_result))
    both(each("jvp", like_inputs))
    both(each("jacobian", lambda *_: ()))
    if name in ("sum", "cube", "product"):
        both(each("hessian", lambda *_: ()))
        both(each("hvp", like_inputs))
        both(each("vhp", like_inputs))


def closed_over(lib):
    x, w = vector(lib, *X, grad=True), vector(lib, *Y, grad=True)
    gradient = lib.func.grad(lambda x: (x**3 * w).sum())(x)
    return gradient, lib.autograd.grad(gradient.sum(), (x, w))


def functional_graph(lib):
    x, w = vector(lib, *X, grad=True), vector(lib, *Y, grad=True)
    value, product = lib.autograd.functional.hvp(lambda x: (x**3 * w).sum(), x, vector(lib, 1.0, 1.0), create_graph=True)
    return value, product, lib.autograd.grad(product.sum(), (x, w))


def pulled(function, *cotangent, **options):
    def scenario(lib):
        value, pull, *aux = lib.func.vjp(function, vector(lib, *X), **options)
        given = tuple(vector(lib, *part) for part in cotangent)
        return value, pull(given if len(given) > 1 else given[0]), aux

    return scenario


def applied(name, *arguments, count=1, **options):
    """`func.<name>(function, ...)(x, y)`."""
    return lambda lib: getattr(lib.func, name)(*arguments, **options)(*(vector(lib, *X), vector(lib, *Y))[:count])


def without_recording(lib):
    x = vector(lib, *X, grad=True)
    with lib.no_grad():
        return lib.func.grad(cube)(x)


def ensemble(lib):
    models = [lib.nn.Linear(2, 1).double() for _ in range(3)]
    for number, model in enumerate(models):
        with lib.no_grad():
            model.weight.fill_(number)
            model.bias.fill_(1)
    parameters, buffers = lib.func.stack_module_state(models)
    call = lambda p, b, x: lib.func.functional_call(models[0], (p, b), (x,))  # noqa: E731
    return parameters, buffers, lib.func.vmap(call, in_dims=(0, 0, None))(parameters, buffers, vector(lib, *X))


FUNC = {
    "grad": applied("grad", cube), "both": applied("grad", product, (0, 1), count=2), "last": applied("grad", product, -1, count=2), "too far": applied("grad", product, 5, count=2),
    "twice the same": applied("grad", product, (0, 0), count=2), "value": applied("grad_and_value", lambda x: (cube(x), {"a": x * 2}), has_aux=True), "no aux": applied("grad", cube, has_aux=True),
    "not one number": applied("grad", lambda x: x * 2), "nested": lambda lib: lib.func.grad(lambda x: lib.func.grad(cube)(x).sum())(vector(lib, *X)), "closed over": closed_over,
    "no_grad": without_recording, "constant": applied("grad", lambda x: x.detach().sum()), "keyword": lambda lib: lib.func.grad(lambda x, *, k: (x * k).sum())(vector(lib, *X), k=vector(lib, *Y)),
    "dict": lambda lib: lib.func.grad(lambda p: (p["a"] * p["b"][0]).sum())({"a": vector(lib, *X), "b": [vector(lib, *Y)]}),
    "vjp": pulled(lambda x: x**3, Y), "vjp two": pulled(lambda x: (x**2, x**3), Y, X), "vjp aux": pulled(lambda x: (x**3, x * 5), Y, has_aux=True), "vjp structure": pulled(lambda x: (x, x), Y),
    "jvp": lambda lib: lib.func.jvp(mixed, (vector(lib, *X), vector(lib, *Y)), (vector(lib, *Y), vector(lib, *X))),
    "jvp nested": lambda lib: lib.func.jvp(lib.func.grad(cube), (vector(lib, *X),), (vector(lib, *Y),)), "jvp no tuple": lambda lib: lib.func.jvp(cube, vector(lib, *X), vector(lib, *Y)),
    "jvp aux": lambda lib: lib.func.jvp(lambda x: (x**3, x * 5), (vector(lib, *X),), (vector(lib, *Y),), has_aux=True),
    "jvp constant": lambda lib: lib.func.jvp(lambda x: x.detach() * 2, (vector(lib, *X),), (vector(lib, *Y),)),
    "grad of jvp": lambda lib: lib.func.grad(lambda x: lib.func.jvp(cube, (x,), (vector(lib, *Y),))[1])(vector(lib, *X)),
    "jacrev": applied("jacrev", mixed, (0, 1), count=2), "jacfwd": applied("jacfwd", mixed, count=2), "jacrev aux": applied("jacrev", lambda x: (x**2, x * 5), has_aux=True),
    "hessian": applied("hessian", product, (0, 1), count=2), "jacrev matrix": applied("jacrev", lambda x: x.reshape(2, 1) * x),
    "linearize": lambda lib: (lambda value, change: (value, change(vector(lib, *Y))))(*lib.func.linearize(lambda x: x**3, vector(lib, *X))), "graph": functional_graph, "ensemble": ensemble,
}


@cases(FUNC)
def test_func(scenario):
    both(scenario)


def mapped(function, *more, **options):
    def scenario(lib):
        x = lib.arange(6.0, dtype=lib.float64).reshape(2, 3)
        return lib.func.vmap(lambda *values: function(lib, *values), **options)(x, *(value(lib) for value in more))

    return scenario


VMAP = {
    "sum": mapped(lambda lib, a: a.sum()), "dims": mapped(lambda lib, a, b: a.dot(b), lambda lib: vector(lib, *X), in_dims=(1, None)), "result": mapped(lambda lib, a: a * 2, out_dims=1),
    "two results": mapped(lambda lib, a: (a, a.sum()), out_dims=(1, 0)), "last": mapped(lambda lib, a: a * 2, in_dims=-1, out_dims=-1), "nested": mapped(lambda lib, a: lib.func.vmap(lambda b: b * b)(a)),
    "dict": lambda lib: lib.func.vmap(lambda p: p["a"] * 2, in_dims=({"a": 1},))({"a": lib.ones(2, 3)}), "gradients": mapped(lambda lib, a: lib.func.grad(cube)(a)),
    "sizes": mapped(lambda lib, a, b: a, lambda lib: lib.ones(3)), "nothing": mapped(lambda lib, a: a, in_dims=(None,)), "too far": mapped(lambda lib, a: a, in_dims=9),
    "no tensor": mapped(lambda lib, a: 3), "random": mapped(lambda lib, a: a + lib.rand(())), "mode": mapped(lambda lib, a: a, randomness="x"), "chunks": mapped(lambda lib, a: a * 2, chunk_size=1),
    "bad chunks": mapped(lambda lib, a: a * 2, chunk_size=0), "constant": mapped(lambda lib, a: lib.ones(2), out_dims=None),
}


@cases(VMAP)
def test_vmap(scenario):
    both(scenario)


@pytest.mark.parametrize("lib", LIBRARIES)
def test_random_numbers_in_vmap(lib):
    for mode, equal in (("same", True), ("different", False)):
        rows = lib.func.vmap(lambda a: lib.rand(3), randomness=mode)(lib.ones(2, 3)).tolist()
        assert (rows[0] == rows[1]) == equal


def dual(function):
    def scenario(lib):
        forward_ad = lib.autograd.forward_ad
        with forward_ad.dual_level():
            x = forward_ad.make_dual(vector(lib, *X), vector(lib, *Y))
            found = forward_ad.unpack_dual(function(lib, x))
            return found.primal.detach(), None if found.tangent is None else found.tangent.detach()

    return scenario


FORWARD = {
    "powers": dual(lambda lib, x: x**3 * x), "itself": dual(lambda lib, x: x), "constant": dual(lambda lib, x: lib.ones(2)), "outside": lambda lib: lib.autograd.forward_ad.make_dual(lib.ones(1), lib.ones(1)),
    "shapes": dual(lambda lib, x: lib.autograd.forward_ad.make_dual(lib.ones(2), lib.ones(3))), "integers": dual(lambda lib, x: lib.autograd.forward_ad.make_dual(lib.tensor([1]), lib.tensor([1]))),
    "nested": dual(lambda lib, x: lib.autograd.forward_ad.dual_level().__enter__()), "exit": lambda lib: lib.autograd.forward_ad.exit_dual_level(),
}


@cases(FORWARD)
def test_forward_mode(scenario):
    both(scenario)


@pytest.mark.parametrize("lib", LIBRARIES)
def test_gradcheck(lib):
    check, twice = lib.autograd.gradcheck, lib.autograd.gradgradcheck
    x, y = vector(lib, 0.3, 0.7, grad=True), vector(lib, 1.3, 0.2, grad=True)
    before = x.tolist()
    assert check(lambda a, b: (a * b).sin(), (x, y), check_forward_ad=True) and check(lambda a: (a * 2, a.sum()), x) and check(lib.nn.Linear(2, 2).double(), (x,))
    assert twice(lambda a, b: (a * b).sin(), (x, y), check_fwd_over_rev=True) and twice(lambda a: a * 2, (x,))
    assert x.tolist() == before and x.grad is None
    wrong = custom(lib, lambda ctx, g: g * 3)
    assert not check(wrong, (x,), raise_exception=False)
    with pytest.raises(lib.autograd.gradcheck.__globals__["GradcheckError"], match="Jacobian mismatch for output 0 with respect to input 0"):
        check(wrong, (x,))
    with pytest.raises(ValueError, match="at least one input tensor to require gradient"):
        check(lib.exp, (lib.ones(2),))
    calls = []
    changing = custom(lib, lambda ctx, g: calls.append(0) or g * (2 + len(calls) * 1e-7))
    assert check(changing, (x,), nondet_tol=1e-3)
    with pytest.raises(RuntimeError, match="not reentrant"):
        check(changing, (x,))


# Checkpoints


def network(lib):
    model = lib.nn.Sequential(lib.nn.Linear(2, 3), lib.nn.Tanh(), lib.nn.Linear(3, 2), lib.nn.Sigmoid()).double()
    with lib.no_grad():
        for number, parameter in enumerate(model.parameters()):
            parameter.copy_(lib.arange(parameter.numel(), dtype=lib.float64).reshape(parameter.shape) * 0.1 - 0.2 * number)
    return model


def trained(call, **options):
    def scenario(lib):
        model, x = network(lib), vector(lib, *X, grad=True)
        result = call(lib.utils.checkpoint, model, x)
        (result * result).sum().backward(**options)
        return result, x.grad, [parameter.grad for parameter in model.parameters()]

    return scenario


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoints(reentrant):
    options = {"use_reentrant": reentrant}
    results = [both(trained(call, **more))[1] for call, more in (
        (lambda tools, model, x: model(x), {}), (lambda tools, model, x: tools.checkpoint(model, x, **options), {}), (lambda tools, model, x: tools.checkpoint(model, x, **options), {"retain_graph": True}),
        (lambda tools, model, x: tools.checkpoint_sequential(model, 2, x, **options), {}),
        (lambda tools, model, x: tools.checkpoint(lambda x: tools.checkpoint(model, x, **options), x, **options), {}),
    )]
    for result in results[1:]:
        same(results[0], result)
    both(lambda lib: lib.utils.checkpoint.checkpoint(lambda x, n: (x * n, x.exp()), vector(lib, *X, grad=True), 3, **options))
    both(lambda lib: (lambda x: lib.autograd.grad(lib.utils.checkpoint.checkpoint(cube, x, **options), x))(vector(lib, *X, grad=True)))


@pytest.mark.parametrize("lib", LIBRARIES)
@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoints_repeat_random_numbers(lib, reentrant):
    x = lib.ones(100, requires_grad=True)
    result = lib.utils.checkpoint.checkpoint(lambda x: lib.nn.functional.dropout(x.exp(), 0.5), x, use_reentrant=reentrant)
    state = lib.get_rng_state()
    result.sum().backward()
    assert ((x.grad != 0) == (result != 0)).all() and lib.equal(state, lib.get_rng_state())


def repeated(first, then, **options):
    def scenario(lib):
        calls = []

        def function(x):
            calls.append(0)
            return (first if len(calls) == 1 else then)(x)

        x = vector(lib, *X, grad=True)
        lib.utils.checkpoint.checkpoint(function, x, use_reentrant=False, **options).sum().backward()
        return len(calls), x.grad

    return scenario


CHECKPOINTS = {
    "same": repeated(lambda x: x.exp().sin(), lambda x: x.exp().sin()), "fewer": repeated(lambda x: x.exp().sin(), lambda x: x.exp()), "early stop": repeated(lambda x: x.exp(), lambda x: x.exp().sin()),
    "more": repeated(lambda x: x.exp(), lambda x: x.exp().sin(), early_stop=False), "other shape": repeated(lambda x: x.exp(), lambda x: x.repeat(2).exp()),
    "second": lambda lib: (lambda x: lib.autograd.grad(lib.autograd.grad(lib.utils.checkpoint.checkpoint(cube, x, use_reentrant=False), x, create_graph=True)[0].sum(), x))(vector(lib, *X, grad=True)),
    "keyword": lambda lib: lib.utils.checkpoint.checkpoint(lambda x, *, k: x * k, vector(lib, *X, grad=True), use_reentrant=False, k=3),
    "unknown keyword": lambda lib: lib.utils.checkpoint.checkpoint(cube, vector(lib, *X, grad=True), use_reentrant=True, k=3),
    "check": lambda lib: lib.utils.checkpoint.checkpoint(cube, vector(lib, *X, grad=True), use_reentrant=False, determinism_check="x"),
    "detach": lambda lib: lib.utils.checkpoint.detach_variable((vector(lib, *X, grad=True), 3)),
}


@cases(CHECKPOINTS)
def test_checkpoints_that_change(scenario):
    both(scenario)


# Hooks of modules


def of_module(setup, build=lambda lib: lib.nn.Linear(2, 2).double(), call=lambda lib, model, x: model(x), grad=True):
    def scenario(lib):
        model, log = build(lib), []
        with lib.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.5)
        setup(model, log)
        x = vector(lib, *X, grad=grad)
        result = call(lib, model, x)
        result = result[0] if isinstance(result, tuple) else result
        (result * result).sum().backward()
        return log, x.grad, [parameter.grad for parameter in model.parameters()]

    return scenario


def two(lib):
    class Two(lib.nn.Module):
        def forward(self, a, b=None, c=3):
            return a * 2, (a if b is None else b) * 3, "text"

    return Two()


def full(model, log, name="full", **options):
    return model.register_full_backward_hook(lambda module, inputs, outputs: log.append([name, inputs, outputs]), **options)


def before(model, log):
    return model.register_full_backward_pre_hook(lambda module, outputs: log.append(["before", outputs]))


OF_MODULES = {
    "full": of_module(full), "before": of_module(before), "order": of_module(lambda m, log: (full(m, log), before(m, log), full(m, log, "first", prepend=True))),
    "changed": of_module(lambda m, log: m.register_full_backward_hook(lambda module, inputs, outputs: (inputs[0] * 10,))),
    "changed before": of_module(lambda m, log: m.register_full_backward_pre_hook(lambda module, outputs: (outputs[0] * 10,))),
    "too many": of_module(lambda m, log: m.register_full_backward_hook(lambda module, inputs, outputs: inputs * 2)), "removed": of_module(lambda m, log: full(m, log).remove()),
    "constant input": of_module(full, grad=False), "changed constant": of_module(lambda m, log: m.register_full_backward_hook(lambda module, inputs, outputs: outputs), grad=False),
    "two": of_module(lambda m, log: (full(m, log), before(m, log)), two), "two inputs": of_module(full, two, lambda lib, m, x: m(x, x * 3, 4)),
    "one constant": of_module(full, two, lambda lib, m, x: m(x, vector(lib, 1.0, 1.0), 4)),
    "old": of_module(lambda m, log: m.register_backward_hook(lambda module, inputs, outputs: log.append(outputs))), "old and new": of_module(lambda m, log: (m.register_backward_hook(print), full(m, log))),
}


@cases(OF_MODULES)
def test_hooks_of_modules(scenario):
    both(scenario)


@pytest.mark.parametrize("lib", LIBRARIES)
def test_hooks_of_modules_keep_nothing(lib):
    model = lib.nn.Linear(2, 2)
    model.register_full_backward_hook(lambda module, inputs, outputs: None)
    x = lib.ones(2, requires_grad=True)
    found = weakref.ref(x)
    result = model(x)
    node = weakref.ref(result)
    result.sum().backward()
    del x, result
    gc.collect()
    assert found() is None and node() is None


# Found in reviews


def tangent(function, *values, move=(1.0, 1.0)):
    """`func.jvp` of `function(lib, x)`."""
    return lambda lib: lib.func.jvp(lambda x: function(lib, x), (vector(lib, *values or X),), (vector(lib, *move),))[1]


def own_square(lib, **more):
    return custom(lib, lambda ctx, g: 2 * ctx.saved_tensors[0] * g, lambda ctx, x: ctx.save_for_backward(x) or ctx.save_for_forward(x * 5) or x * x, **more)


def with_hook(lib, x):
    y = x * 2
    if y.requires_grad:
        y.register_hook(lambda g: g * 100)
    return y * y


def with_module_hook(lib, x):
    model = lib.nn.Tanh()
    model.register_full_backward_hook(lambda module, inputs, outputs: (inputs[0] * 100,))
    return model(x)


def on_view(change):
    """An operation in place on a view, or on a tensor with one."""

    def scenario(lib):
        a = vector(lib, *X, grad=True)
        b = a * 3
        change(lib, b, custom(lib, lambda ctx, g: g * 2, lambda ctx, x: ctx.mark_dirty(x.mul_(2)) or x))
        b.sum().backward()
        return a.grad

    return scenario


def retained(change, clear=lambda y: None):
    def scenario(lib):
        a = vector(lib, *X, grad=True)
        b = a * 3
        b.retain_grad()
        change(b)
        (b * b).sum().backward(retain_graph=True)
        first = b.grad.clone()
        clear(b)
        (b * 5).sum().backward()
        return first, b.grad, b.retains_grad, a.grad

    return scenario


def set_grad(y):
    y.grad = y.detach() * 0 + 7


def forget_grad(y):
    y.grad = None


def on_leaf_node(lib):
    log, a = [], vector(lib, *X, grad=True)
    y = a * 2
    node = y.grad_fn.next_functions[0][0]
    node.register_prehook(lambda gradients: (gradients[0] * 10,))
    node.register_hook(lambda inputs, outputs: log.append((inputs, outputs[0].clone(), a.grad.clone())))
    a.register_post_accumulate_grad_hook(lambda leaf: log.append("collected"))
    y.sum().backward(retain_graph=True)
    return a.grad, log, lib.autograd.grad(y.sum(), a)


def only_first_result(lib):
    log, x = [], vector(lib, *X, grad=True)
    first, _ = custom(lib, lambda ctx, g, h: g + h, lambda ctx, x: (x * 1, x * 1))(x)
    first.grad_fn.register_prehook(lambda gradients: log.append(gradients))
    first.sum().backward()
    return log, x.grad


def unused_number(use):
    def scenario(lib):
        x = vector(lib, *X, grad=True)
        found = use(lib, lambda x: (x * x, x.sum(), x.argmax()), x)
        found[0].sum().backward()
        return found, x.grad

    return scenario


def twice(lib):
    x = vector(lib, *X, grad=True)
    y = custom(lib, lambda ctx, g: g * 2)(x)
    y.sum().backward()
    y.sum().backward()
    return x.grad


def module_with(forward, take):
    def scenario(lib):
        log = []
        model = type("Own", (lib.nn.Module,), {"forward": lambda self, x: forward(x)})()
        model.register_full_backward_hook(lambda module, inputs, outputs: log.append((inputs, outputs)) or (inputs[0] * 3,))
        x = vector(lib, *X, grad=True)
        first = lib.autograd.grad(take(model(x)).sum(), x, create_graph=True)[0]
        return log, first, lib.autograd.grad(first.sum(), x, allow_unused=True) if first.requires_grad else None

    return scenario


Pair = namedtuple("Pair", ("first", "second"))


def second_at(function, *values):
    def scenario(lib):
        x = vector(lib, *values, grad=True)
        first = lib.autograd.grad(function(lib, x).sum(), x, create_graph=True)[0]
        return first, lib.autograd.grad(first.sum(), x)[0].clone() + 0

    return scenario


def old_gradient(lib):
    a = vector(lib, *X, grad=True)
    (a**3).sum().backward(create_graph=True)
    gradient = a.grad
    gradient.sum().backward()
    return gradient.detach(), a.grad.detach()


def new_data(lib):
    a, log = vector(lib, *X, grad=True), []
    a.register_hook(lambda g: log.append(g.clone()))
    y = a * 2
    a.data = vector(lib, 5.0, 6.0)
    y.sum().backward()
    (a * a).sum().backward()
    return log, a.grad, y.grad_fn.next_functions[0][0].variable is not None


def pack_with_operations(lib):
    x = vector(lib, *X, grad=True)
    with lib.autograd.graph.saved_tensors_hooks(lambda value: (value * vector(lib, *X, grad=True)).detach(), lambda value: value / vector(lib, *X)):
        y = (x * x).sum()
    y.backward()
    return x.grad


SCALAR = 2.0
FOUND = {
    "tangent of a function without jvp": dual(lambda lib, x: own_square(lib)(x)), "tangent of the user": dual(lambda lib, x: own_square(lib, jvp=lambda ctx, t: ctx.saved_tensors[0] * t)(x)),
    "tangent and hook": tangent(with_hook),
    "jacobian and hook": lambda lib: lib.func.jacfwd(lambda x: with_hook(lib, x))(vector(lib, *X)),
    "wrong jvp": lambda lib: lib.autograd.gradcheck(own_square(lib, jvp=lambda ctx, t: ctx.saved_tensors[0] * t), vector(lib, *X, grad=True), check_forward_ad=True, raise_exception=False),
    "dirty": on_view(lambda lib, b, f: f(b)), "retained": retained(lambda b: b.mul_(2)), "retained part": retained(lambda b: b.__setitem__(0, 1.0)), "retained relu": retained(lambda b: b.relu_()),
    "retained square": retained(lambda b: b.square_()), "forgotten": retained(lambda b: None, forget_grad), "other gradient": retained(lambda b: None, set_grad),
    "vmap without dim": lambda lib: lib.func.vmap(lambda x: (x, x * 2), out_dims=(0, None))(lib.arange(3.0)), "vmap constant": lambda lib: lib.func.vmap(lambda x: (x * 2, x.shape, None), out_dims=(0, None, None))(lib.ones(3, 2)),
    "vmap number": lambda lib: lib.func.vmap(lambda x: 3)(lib.ones(3)), "leaf node": on_leaf_node, "first result": only_first_result, "twice": twice,
    "unused number": unused_number(lambda lib, function, x: custom(lib, lambda ctx, g, h, _: g * 2 + h, lambda ctx, x: function(x))(x)),
    "unused checkpoint": unused_number(lambda lib, function, x: lib.utils.checkpoint.checkpoint(function, x, use_reentrant=False)),
    "unused reentrant": unused_number(lambda lib, function, x: lib.utils.checkpoint.checkpoint(function, x, use_reentrant=True)),
    "hooks of a list": module_with(lambda x: [x * x], lambda y: y[0]), "hooks of a dict": module_with(lambda x: {"a": x * x}, lambda y: y["a"]),
    "hooks of a named tuple": module_with(lambda x: Pair(x * x, x * 3), lambda y: y.first), "hooks twice": module_with(lambda x: x**3, lambda y: y), "old gradient": old_gradient, "new data": new_data,
    "pack": pack_with_operations, "number jacrev": lambda lib: lib.func.jacrev(lambda x: x * x)(lib.tensor(SCALAR)), "number jacfwd": lambda lib: lib.func.jacfwd(lambda x: x * x)(lib.tensor(SCALAR)),
    "number hessian": lambda lib: lib.func.hessian(lambda x: x**3)(lib.tensor(SCALAR)), "number jacobian": lambda lib: lib.autograd.functional.jacobian(lambda x: x * x, lib.tensor(SCALAR)),
    "number functional hessian": lambda lib: lib.autograd.functional.hessian(lambda x: x**3, lib.tensor(SCALAR)), "number jvp": lambda lib: lib.func.jvp(lambda x: x**3, (lib.tensor(SCALAR),), (lib.tensor(1.0),)),
    "number gradcheck": lambda lib: lib.autograd.gradcheck(lambda x: x**3, lib.tensor(SCALAR, dtype=lib.float64, requires_grad=True), check_forward_ad=True),
    "number gradgradcheck": lambda lib: lib.autograd.gradgradcheck(lambda x: x**3, lib.tensor(SCALAR, dtype=lib.float64, requires_grad=True)),
    "i1 at 0": second_at(lambda lib, x: lib.special.i1(x), 0.0, 1.0), "i1e at 0": second_at(lambda lib, x: lib.special.i1e(x), 0.0, 1.0), "norm at 0": second_at(lambda lib, x: x.norm(3), 0.0, 0.0),
    "no positions": second_at(lambda lib, x: x.scatter_reduce(0, lib.zeros(0, dtype=lib.int64), lib.zeros(0, dtype=lib.float64), "prod") ** 2, 0.0, 2.0),
    **{name: second_at(function, -4.0, -0.5, 0.2, 0.7, 7.0) for name, function in {
        "hardtanh": lambda lib, x: lib.nn.functional.hardtanh(x), "relu6": lambda lib, x: lib.nn.functional.relu6(x), "softshrink": lambda lib, x: lib.nn.functional.softshrink(x),
        "hardshrink": lambda lib, x: lib.nn.functional.hardshrink(x), "threshold": lambda lib, x: lib.nn.functional.threshold(x, 0.1, 3.0), "prelu": lambda lib, x: lib.nn.functional.prelu(x, vector(lib, 0.3)),
    }.items()},
}


@cases(FOUND)
def test_findings(scenario):
    both(scenario)


@pytest.mark.parametrize("change", [lambda lib, b, f: f(b[:1]), lambda lib, b, f: [b[1:], f(b)][0], lambda lib, b, f: [b.view(2), f(b)][0]])
def test_dirty_views_are_an_error(change):
    """PyTorch changes the graph of the other tensors, which would give a wrong gradient here."""

    def keep(lib, b, f):
        view = change(lib, b, f)
        return view

    with pytest.raises((ValueError, RuntimeError), match="memory|view"):
        on_view(keep)(rustorch)


@pytest.mark.parametrize("off", [lambda: rustorch.no_grad(), lambda: rustorch.set_grad_enabled(False), lambda: rustorch.inference_mode()])
def test_tangents_without_gradients_are_an_error(off):
    """PyTorch still computes tangents there. They need the graph here, so this must not give zeros."""

    def function(x):
        with off():
            return x * x

    x, one, func, forward_ad = rustorch.tensor([3.0]), rustorch.ones(1), rustorch.func, rustorch.autograd.forward_ad
    for call in (lambda: func.jvp(function, (x,), (one,)), lambda: func.jacfwd(function)(x), lambda: func.hessian(lambda x: function(x).sum())(x), lambda: func.linearize(function, x)):
        with pytest.raises(NotImplementedError, match="gradients cannot be turned off"):
            call()
    with forward_ad.dual_level(), pytest.raises(NotImplementedError, match="gradients cannot be turned off"):
        function(forward_ad.make_dual(x, one))
    with off():
        assert func.jvp(lambda x: x * x, (x,), (one,))[1].tolist() == [6.0]
    # The setting has not changed, and gradients can be turned off again.
    assert rustorch.is_grad_enabled() and not function(rustorch.ones(1, requires_grad=True)).requires_grad


def test_jacfwd_uses_the_jvp_of_the_user():
    x = vector(rustorch, *X)
    assert rustorch.equal(rustorch.func.jacfwd(own_square(rustorch, jvp=lambda ctx, t: ctx.saved_tensors[0] * t))(x), (5 * x).diag())
    with pytest.raises(NotImplementedError, match="jvp"):
        rustorch.func.jacfwd(own_square(rustorch))(x)


def test_tangents_ignore_hooks_of_modules():
    x, one = vector(rustorch, *X), vector(rustorch, 1.0, 1.0)
    moved = rustorch.func.jvp(lambda x: with_module_hook(rustorch, x), (x,), (one,))[1]
    assert rustorch.allclose(moved, 1 - x.tanh() ** 2)


# Where PyTorch has no answer


def test_functions_with_only_jvp_have_gradients():
    square = type("Square", (rustorch.autograd.Function,), {
        "forward": staticmethod(lambda ctx, x, y: ctx.save_for_forward(x, y) or x * x * y), "jvp": staticmethod(lambda ctx, a, b: 2 * ctx.saved_tensors[0] * ctx.saved_tensors[1] * a + ctx.saved_tensors[0] ** 2 * b),
    })
    assert rustorch.autograd.gradcheck(square.apply, (vector(rustorch, *X, grad=True), vector(rustorch, *Y, grad=True)))


def test_second_tangent_is_an_error():
    forward_ad = rustorch.autograd.forward_ad
    with forward_ad.dual_level():
        x = forward_ad.make_dual(rustorch.ones(2), rustorch.ones(2))
        with pytest.raises(NotImplementedError, match="already has a tangent"):
            forward_ad.make_dual(x * 2, rustorch.ones(2))
    with pytest.raises(NotImplementedError, match="0 parts"):
        rustorch.func.vmap(lambda a: a)(rustorch.zeros(0, 2))


def test_tangents_without_a_second_derivative():
    """`ctc_loss` has only a first derivative, so the tangent comes from the whole jacobian."""
    x, tangent = rustorch.rand(4, 1, 3, dtype=rustorch.float64), rustorch.rand(4, 1, 3, dtype=rustorch.float64)

    def function(x):
        return rustorch.nn.functional.ctc_loss(x.log_softmax(2), rustorch.tensor([[1, 2]]), (4,), (2,))

    step = 1e-6
    expected = (function(x + step * tangent) - function(x - step * tangent)) / (2 * step)
    assert rustorch.allclose(rustorch.func.jvp(function, (x,), (tangent,))[1], expected, atol=1e-6)
