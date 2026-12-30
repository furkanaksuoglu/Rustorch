"""Derivatives of functions: `rustorch.func`, `rustorch.autograd.functional`, `rustorch.autograd.forward_ad` and `gradcheck`."""

import contextlib
import functools
import itertools
import threading
import types
import warnings
from collections import namedtuple

import rustorch._native as rt
from rustorch._helpers import functional_call
from rustorch._tensors import Tensor, enable_grad, forward, inexact, is_grad_enabled, no_grad, submodule

# Tuples, lists and dicts of tensors


def flat(tree):
    """The values in a tree, and a function that puts others in their places."""
    if isinstance(tree, dict):
        children, build = list(tree.values()), lambda values: type(tree)(zip(tree, values)) if type(tree).__init__ is dict.__init__ else dict(zip(tree, values))
    elif isinstance(tree, tuple) and hasattr(tree, "_fields"):
        children, build = tree, lambda values: type(tree)(*values)
    elif type(tree) in (tuple, list):
        children, build = tree, type(tree)
    else:
        return [tree], lambda values: values[0]
    parts = [flat(child) for child in children]

    def rebuild(values):
        values = iter(values)
        return build([again(list(itertools.islice(values, len(leaves)))) for leaves, again in parts])

    return [leaf for leaves, _ in parts for leaf in leaves], rebuild


def shape_of_tree(tree):
    leaves, rebuild = flat(tree)
    return rebuild([None] * len(leaves))


def each(function, tree):
    leaves, rebuild = flat(tree)
    return rebuild([function(leaf) for leaf in leaves])


# The steps of all derivatives


def begin(value, outside):
    """A tensor where a derivative begins. If there is a graph `outside`, gradients still go through to it."""
    return value.view_as(value) if outside and value.requires_grad else value.detach().requires_grad_()


def elsewhere(values, starts):
    """Whether something other than `starts` can ask for the gradient of `values`."""
    return rt._leads_elsewhere([value for value in values if value is not None], [start for start in starts if start.is_leaf])


def finished(value, starts, outside):
    """A result without the graph that only served this derivative."""
    if not isinstance(value, Tensor) or not value.requires_grad:
        return value
    return value if outside and elsewhere([value], starts) else value.detach()


def pull(outputs, starts, gradients, create, unused=True):
    """The gradient for each of `starts`, zeros if nothing depends on it, or None without `unused`."""
    pairs = [(output, gradient) for output, gradient in zip(outputs, gradients) if output.requires_grad]
    found = rt._run_backward([output for output, _ in pairs], [gradient for _, gradient in pairs], starts, True, create, False) if pairs else [None] * len(starts)
    return [rt.zeros_like(start) if gradient is None and unused else gradient for start, gradient in zip(starts, found)]


def rows(output, starts, create, unused=True):
    """The derivative of each number in `output` for each of `starts`, None for one without influence if `unused` is False."""
    # shortcut: one run for each number. Runs with larger tensors would be faster for large results.
    runs = []
    for place in range(output.numel()):
        unit = rt.zeros(output.numel(), dtype=output.dtype)
        unit[place] = 1
        runs.append(pull([output], starts, [unit.reshape(output.shape)], create, unused))
    if not runs:
        return [rt.zeros((*output.shape, *start.shape), dtype=start.dtype) for start in starts]
    return [None if parts[0] is None else rt.stack(parts).reshape((*output.shape, *start.shape)) for parts, start in zip(zip(*runs), starts)]


@contextlib.contextmanager
def tangents_only():
    """`backward` here only serves to compute tangents: without hooks, and with the `jvp` of each function of the user."""
    before = rt._set_forward(True)
    try:
        yield
    finally:
        rt._set_forward(before)


def in_forward_mode(func):
    """`func`, in which gradients cannot be turned off, because the tangents need the graph."""

    @named(func)
    def wrapper(*args, **kwargs):
        forward.depth += 1
        try:
            return func(*args, **kwargs)
        finally:
            forward.depth -= 1

    return wrapper


@tangents_only()
def push(outputs, starts, tangents, create):
    """How much `outputs` change if `starts` change by `tangents`, None if they do not depend on them.

    A gradient is linear in the gradient `u` of the result, so its own derivative for `u` is this product."""
    places = [place for place, output in enumerate(outputs) if isinstance(output, Tensor) and output.requires_grad]
    found = [None] * len(outputs)
    if not places:
        return found
    chosen = [outputs[place] for place in places]
    units = [rt.zeros_like(output).requires_grad_() for output in chosen]
    pulled = rt._run_backward(chosen, units, starts, True, True, False)
    pairs = [(gradient, tangent) for gradient, tangent in zip(pulled, tangents) if gradient is not None and gradient.requires_grad]
    if not pairs:
        return found
    try:
        moved = rt._run_backward([gradient for gradient, _ in pairs], [tangent for _, tangent in pairs], units, True, create, False)
    except NotImplementedError:
        # An operation without a second derivative: go through all numbers of the result.
        moved = []
        for output in chosen:
            parts = [(row * tangent).sum(tuple(range(output.ndim, row.ndim))) if tangent.ndim else row * tangent for row, tangent in zip(rows(output, starts, create), tangents)]
            moved.append(sum(parts[1:], parts[0]))
    for place, value in zip(places, moved):
        found[place] = value
    return found


# rustorch.func


def differentiable(leaves, name):
    for leaf in leaves:
        if not isinstance(leaf, Tensor):
            raise RuntimeError(f"{name}: Expected only tensors to differentiate, got unsupported type {type(leaf).__name__}")
    return leaves


def with_aux(result, name):
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError(f"{name}: output of function f should be a tuple: (output, aux) if has_aux is True")
    return result


def run(func, primals, has_aux, name, kwargs=None):
    """Calls `func` with new starts in the place of all tensors in `primals`."""
    outside = is_grad_enabled()
    leaves, rebuild = flat(primals)
    with enable_grad():
        starts = [begin(leaf, outside) for leaf in differentiable(leaves, name)]
        result = func(*rebuild(starts), **kwargs or {})
    result, aux = with_aux(result, name) if has_aux else (result, None)
    outputs, again = flat(result)
    for output in outputs:
        if not isinstance(output, Tensor):
            raise RuntimeError(f"{name}: Expected f to return only tensors, got unsupported type {type(output).__name__}")
    return types.SimpleNamespace(
        starts=starts, inputs=rebuild, outputs=outputs, result=again, outside=outside, aux=each(lambda value: finished(value, starts, outside), aux),
        value=again([finished(output, starts, outside) for output in outputs]),
    )


def vjp(func, *primals, has_aux=False):
    """`func(*primals)`, and a function that gives the gradients of the primals for the gradient of the result."""
    if not primals:
        raise RuntimeError("vjp(f, *primals): needs at least one primal")
    call = run(func, primals, has_aux, "vjp(f, *primals)")

    def pullback(cotangents, retain_graph=True, create_graph=None):
        gradients, _ = flat(cotangents)
        if shape_of_tree(cotangents) != shape_of_tree(call.value):
            raise RuntimeError("Expected the cotangents to have the same structure as the result of the function")
        for output, gradient in zip(call.outputs, differentiable(gradients, "vjp_fn")):
            if output.shape != gradient.shape:
                raise RuntimeError(f"Mismatch in shape: a cotangent has shape {gradient.shape}, but the result has shape {output.shape}")
        create = (is_grad_enabled() if create_graph is None else create_graph) and elsewhere([*call.outputs, *gradients], call.starts)
        return call.inputs(pull(call.outputs, call.starts, gradients, create))

    return (call.value, pullback, call.aux) if has_aux else (call.value, pullback)


def chosen_arguments(func, argnums, args):
    """A function of only the arguments that `argnums` names, and these arguments."""
    numbers = argnums if isinstance(argnums, tuple) else (argnums,)
    if not numbers or not all(isinstance(number, int) for number in numbers):
        raise RuntimeError(f"argnums must be an int or a tuple of ints that is not empty, but got {argnums}")
    if any(not -len(args) <= number < len(args) for number in numbers):
        raise RuntimeError(f"Got argnum={argnums}, but only {len(args)} positional inputs")
    numbers = [number % len(args) for number in numbers]
    if len(set(numbers)) != len(numbers):
        raise RuntimeError(f"argnums elements must be unique, got {argnums}")

    def reduced(*values, **kwargs):
        full = list(args)
        for number, value in zip(numbers, values):
            full[number] = value
        return func(*full, **kwargs)

    return functools.wraps(func)(reduced) if hasattr(func, "__name__") else reduced, tuple(args[number] for number in numbers)


def grad_and_value(func, argnums=0, has_aux=False):
    """Like `grad`, but the function gives `(gradient, value)`, or `(gradient, (value, aux))`."""

    @named(func)
    def wrapper(*args, **kwargs):
        part, primals = chosen_arguments(func, argnums, args)
        call = run(part, primals, has_aux, "grad_and_value(f)(*args)", kwargs)
        if not isinstance(call.value, Tensor):
            raise RuntimeError(f"Expected f(*args) to return a single tensor, got {type(call.value).__name__}")
        if call.value.ndim:
            raise RuntimeError(f"Expected f(*args) to return a scalar tensor, got tensor with {call.value.ndim} dims. Maybe you wanted to use the vjp or jacrev APIs instead?")
        create = call.outside and elsewhere(call.outputs, call.starts)
        found = call.inputs(pull(call.outputs, call.starts, [None], create))
        return found if isinstance(argnums, tuple) else found[0], (call.value, call.aux) if has_aux else call.value

    return wrapper


def named(func):
    return functools.wraps(func) if hasattr(func, "__name__") else lambda wrapper: wrapper


def grad(func, argnums=0, has_aux=False):
    """A function that gives the gradient of `func`, whose result is one number, for the arguments `argnums`."""
    both = grad_and_value(func, argnums, has_aux)

    @named(func)
    def wrapper(*args, **kwargs):
        gradient, value = both(*args, **kwargs)
        return (gradient, value[1]) if has_aux else gradient

    return wrapper


def jacrev(func, argnums=0, *, has_aux=False, chunk_size=None, _preallocate_and_copy=False):
    """A function that gives the derivative of each number of the result for each number of the arguments `argnums`."""
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("jacrev: `chunk_size` should be greater than 0.")
    return all_slopes(func, argnums, has_aux, contextlib.nullcontext)


def all_slopes(func, argnums, has_aux, mode):
    @named(func)
    def wrapper(*args, **kwargs):
        part, primals = chosen_arguments(func, argnums, args)
        call = run(part, primals, has_aux, "jacrev(f)(*args)", kwargs)
        create = call.outside and elsewhere(call.outputs, call.starts)
        with mode():
            found = [call.inputs(rows(output, call.starts, create)) for output in call.outputs]
        found = call.result([value if isinstance(argnums, tuple) else value[0] for value in found])
        return (found, call.aux) if has_aux else found

    return wrapper


def jacfwd(func, argnums=0, has_aux=False, *, randomness="error"):
    """The same as `jacrev`."""
    # shortcut: the numbers are the same, but one run for each number of the arguments is faster if the result is larger.
    return all_slopes(in_forward_mode(func), argnums, has_aux, tangents_only)


def hessian(func, argnums=0):
    """A function that gives the second derivatives of `func`."""
    return jacfwd(jacrev(func, argnums), argnums)


def as_tangents(primals, tangents, name):
    leaves, changes = flat(primals)[0], flat(tangents)[0]
    if shape_of_tree(primals) != shape_of_tree(tangents):
        raise RuntimeError(f"{name}: Expected primals and tangents to have the same python structure.")
    for leaf, change in zip(differentiable(leaves, name), differentiable(changes, name)):
        if leaf.shape != change.shape:
            raise RuntimeError(f"{name}: a tangent has shape {change.shape}, but its primal has shape {leaf.shape}")
    return changes


def pushed(call, tangents, strict=False):
    create = is_grad_enabled() and elsewhere([*call.outputs, *tangents], call.starts)
    found = push(call.outputs, call.starts, tangents, create)
    if strict and any(value is None for value in found):
        raise RuntimeError("jvp(f, primals, tangents, strict=True): The output of f is independent of the inputs. This is not allowed with strict=True.")
    return call.result([rt.zeros_like(output) if value is None else value for output, value in zip(call.outputs, found)])


def jvp(func, primals, tangents, *, strict=False, has_aux=False):
    """`func(*primals)`, and how much it changes if the primals change by `tangents`."""
    name = "jvp(f, primals, tangents)"
    if not isinstance(primals, tuple) or not primals:
        raise RuntimeError(f"{name}: Expected primals to be a tuple that is not empty. E.g. it should be valid to call f(*primals).")
    changes = as_tangents(primals, tangents, name)
    call = run(in_forward_mode(func), primals, has_aux, name)
    moved = pushed(call, changes, strict)
    return (call.value, moved, call.aux) if has_aux else (call.value, moved)


def linearize(func, *primals):
    """`func(*primals)`, and a function that gives its change for changes of the primals."""
    call = run(in_forward_mode(func), primals, False, "linearize(f, *primals)")
    return call.value, lambda *tangents: pushed(call, as_tangents(primals, tangents, "jvp_fn"))


def functionalize(func, *, remove="mutations"):
    """`func` itself: nothing here needs a function without changes in place."""
    if remove not in ("mutations", "mutations_and_views"):
        raise RuntimeError("functionalize(f, remove='mutations'): Valid options for `remove` are ('mutations', 'mutations_and_views')")
    return func


def spread(dims, tree, name):
    """The dimension for each value in `tree`, where one int or None counts for a whole branch."""
    if dims is None or isinstance(dims, int):
        return [dims] * len(flat(tree)[0])
    if isinstance(tree, dict) and isinstance(dims, dict) and tree.keys() == dims.keys():
        return [dim for key in tree for dim in spread(dims[key], tree[key], name)]
    if isinstance(tree, (tuple, list)) and isinstance(dims, (tuple, list)) and len(tree) == len(dims):
        return [dim for part, branch in zip(dims, tree) for dim in spread(part, branch, name)]
    raise ValueError(f"vmap: {name} is not compatible with the structure of the values: {dims}")


def vmap(func, in_dims=0, out_dims=0, randomness="error", *, chunk_size=None):
    """A function that calls `func` for each part of the arguments along `in_dims`, and stacks the results along `out_dims`."""
    # shortcut: a loop, so it is not faster than one, and a change in place of an argument stays in the part. Rules for whole
    # batches in each operation would be needed for more speed.
    if randomness not in ("error", "different", "same"):
        raise RuntimeError(f"Only allowed values for randomness are 'error', 'different', or 'same'. Got {randomness}")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError(f"vmap: chunk_size should be None or greater than 0. (got {chunk_size})")

    @named(func)
    def wrapper(*args, **kwargs):
        leaves, rebuild = flat(args)
        if not isinstance(in_dims, (int, tuple)):
            raise ValueError(f"vmap(func, in_dims={in_dims}, ...)(<inputs>): expected `in_dims` to be int or a tuple, got: {type(in_dims)}.")
        if not leaves:
            raise ValueError("vmap(func)(<inputs>): got no inputs. Maybe you forgot to add inputs, or you are trying to vmap over a function with no inputs.")
        dims = spread(in_dims, args, "in_dims")
        named_ones, rebuild_named = flat(kwargs)
        dims += [None] * len(named_ones)
        parts, sizes = [], set()
        for leaf, dim in zip([*leaves, *named_ones], dims):
            if dim is None:
                parts.append(None)
                continue
            if not isinstance(leaf, Tensor):
                raise ValueError(f"vmap: Got in_dim={dim} for an input but the input is of type {type(leaf)}. Use None as the respective in_dim.")
            if not -leaf.ndim <= dim < leaf.ndim:
                raise ValueError(f"vmap: Got in_dim={dim} for some input, but that input is a Tensor of dimensionality {leaf.ndim}")
            parts.append(leaf.unbind(dim))
            sizes.add(leaf.shape[dim])
        if not sizes:
            raise ValueError("vmap: at least one input must have an in_dim that is not None")
        if len(sizes) > 1:
            raise ValueError(f"vmap: Expected all tensors to have the same size in the mapped dimension, got sizes {sorted(sizes)} for the mapped dimension")
        (count,) = sizes
        if not count:
            raise NotImplementedError("vmap over 0 parts: Rustorch calls the function for each part, so it cannot know the shape of the result")
        state, results = rt.get_rng_state(), []
        for place in range(count):
            values = [leaf if part is None else part[place] for leaf, part in zip([*leaves, *named_ones], parts)]
            if randomness == "same":
                rt.set_rng_state(state)
            results.append(flat(func(*rebuild(values[: len(leaves)]), **rebuild_named(values[len(leaves) :]))))
            if randomness == "error" and not rt.equal(state, rt.get_rng_state()):
                raise RuntimeError(
                    "vmap: called random operation while in randomness error mode. Please either use the 'same' or 'different' randomness flags on vmap "
                    "or perform the randomness operation out of vmap"
                )
        again = results[0][1]
        places = spread(out_dims, again([None] * len(results[0][0])), "out_dims")
        return again([joined(values, dim) for dim, *values in zip(places, *(values for values, _ in results))])

    return wrapper


def joined(values, dim):
    """One result of all parts in `vmap`, which without `dim` has to be the same for each of them."""
    first = values[0]
    if dim is not None:
        if not isinstance(first, Tensor):
            raise ValueError(f"vmap: the function must only return Tensors, got type {type(first)}. For others, `out_dims` has to be None.")
        return rt.stack(values, dim)
    if not all(value is first or (rt.equal(value, first) if isinstance(value, Tensor) else value == first) for value in values):
        raise ValueError("vmap: a result that is different for each part needs a dimension in `out_dims`, but it is None")
    return first


def stack_module_state(models):
    """The parameters and the buffers of equal modules, stacked for `vmap`."""
    models = list(models)
    if not models:
        raise RuntimeError("stack_module_state: Expected at least one model, got 0.")
    if len({model.training for model in models}) > 1:
        raise RuntimeError("stack_module_state: Expected all models to have the same training/eval mode.")
    if len({type(model) for model in models}) > 1:
        raise RuntimeError("stack_module_state: Expected all models to be of the same class.")

    def stacked(name):
        found = [dict(getattr(model, name)()) for model in models]
        with no_grad():
            return {key: rt.stack([values[key] for values in found]).requires_grad_(value.requires_grad) for key, value in found[0].items()}

    return stacked("named_parameters"), stacked("named_buffers")


def replace_all_batch_norm_modules_(root):
    """Batch normalization in `root` always uses its batch from now on, and does not change buffers."""
    for module in root.modules():
        if isinstance(module, rt.nn.modules.batchnorm._BatchNorm):
            module.running_mean = module.running_var = module.num_batches_tracked = None
            module.track_running_stats = False
    return root


def debug_unwrap(tensor, *, recurse=True):
    return tensor


# rustorch.autograd.functional


def as_tuple(values, what, name):
    """`(whether it was a tuple, a tuple)`."""
    several = isinstance(values, tuple)
    values = values if several else (values,)
    for place, value in enumerate(values):
        if not isinstance(value, Tensor):
            where = f"the value at index {place}" if several else f"the given {what}"
            raise TypeError(f"The {what} given to {name} must be either a Tensor or a tuple of Tensors but {where} has type {type(value)}.")
    return several, values


def unpacked(several, values):
    return tuple(values) if several else values[0]


class Call:
    """One call of a function for `rustorch.autograd.functional`."""

    def __init__(self, func, inputs, name, create, strict):
        self.name, self.create, self.strict = name, create, strict
        self.single, inputs = as_tuple(inputs, "inputs", name)
        self.starts = [value.view_as(value) if create and value.requires_grad else value.detach().requires_grad_() for value in inputs]
        result = func(*self.starts)
        self.several, self.outputs = as_tuple(result, "outputs of the user-provided function", name)
        if strict:
            for place, output in enumerate(self.outputs):
                if not output.requires_grad:
                    raise RuntimeError(
                        f"Output {place} of the user-provided function does not require gradients. The outputs must be computed in a differentiable manner "
                        "from the input when running in strict mode."
                    )

    def one_number(self):
        if self.several:
            raise RuntimeError(f"The function given to {self.name} should return a single Tensor")
        if self.outputs[0].numel() != 1:
            raise RuntimeError(f"The Tensor returned by the function given to {self.name} should contain a single element")

    def vector(self, v, wanted, message):
        """`v` as a tuple that fits to `wanted`."""
        if v is None:
            if len(wanted) != 1 or wanted[0].numel() != 1:
                raise RuntimeError(message)
            return (rt.ones_like(wanted[0]).detach(),)
        _, v = as_tuple(v, "v", self.name)
        v = tuple(value.view_as(value) if self.create and value.requires_grad else value.detach() for value in v)
        if len(v) != len(wanted):
            raise RuntimeError("The given v should contain a single Tensor." if len(wanted) == 1 else f"v is a tuple of invalid length: should be {len(wanted)} but got {len(v)}.")
        for place, (value, other) in enumerate(zip(v, wanted)):
            if value.shape != other.shape:
                raise RuntimeError(f"{f'Entry {place} in ' if len(v) > 1 else ''}v has invalid size: should be {rt_size(other)} but got {rt_size(value)}.")
        return v

    def vector_for_inputs(self, v):
        return self.vector(v, self.starts, "The vector v can only be None if the input to the user-provided function is a single Tensor with a single element.")

    def filled(self, found, message, others=None):
        """Zeros in the place of None, or the error of the strict mode."""
        result = []
        for place, (value, start) in enumerate(zip(found, others or self.starts)):
            if self.strict and value is None:
                raise RuntimeError(message.format(place))
            if self.strict and self.create and not value.requires_grad:
                raise RuntimeError(f"The jacobian of the user-provided function is independent of input {place}. This is not allowed in strict mode when create_graph=True.")
            value = rt.zeros_like(start) if value is None else value
            result.append(value if self.create else value.detach())
        return result

    def done(self):
        return unpacked(self.several, [output if self.create else output.detach() for output in self.outputs])


UNUSED = "The output of the user-provided function is independent of input {}. This is not allowed in strict mode."
CONSTANT = (
    "While computing the hessian, found that the jacobian of the user-provided function with respect to input {} is independent of the input. This is not "
    "allowed in strict mode. You should ensure that your function is twice differentiable and that the jacobian depends on the inputs (this would be violated "
    "by a linear function for example)."
)


def rt_size(tensor):
    return f"rustorch.Size({list(tensor.shape)})"


def functional_vjp(func, inputs, v=None, create_graph=False, strict=False):
    """`func(*inputs)`, and the gradients of the inputs if `v` is the gradient of the result."""
    with enable_grad():
        call = Call(func, inputs, "vjp", create_graph, strict)
        v = call.vector(v, call.outputs, "The vector v can only be None if the user-provided function returns a single Tensor with a single element.")
        found = call.filled(pull(call.outputs, call.starts, v, create_graph, False), UNUSED)
    return call.done(), unpacked(call.single, found)


def functional_jvp(func, inputs, v=None, create_graph=False, strict=False):
    """`func(*inputs)`, and how much it changes if the inputs change by `v`."""
    with enable_grad():
        call = Call(func, inputs, "jvp", create_graph, strict)
        v = call.vector_for_inputs(v)
        if strict:
            for place, value in enumerate(pull(call.outputs, call.starts, [rt.zeros_like(output) for output in call.outputs], False, False)):
                if value is None:
                    raise RuntimeError(UNUSED.format(place))
        found = call.filled(push(call.outputs, call.starts, v, create_graph), UNUSED, call.outputs)
    return call.done(), unpacked(call.several, found)


def jacobian(func, inputs, create_graph=False, strict=False, vectorize=False, strategy="reverse-mode"):
    """The derivative of each number of the result for each number of the inputs."""
    if strategy not in ("forward-mode", "reverse-mode"):
        raise AssertionError('Expected strategy to be either "forward-mode" or "reverse-mode".')
    if strategy == "forward-mode":
        if create_graph:
            raise NotImplementedError('jacobian: `create_graph=True` and `strategy="forward-mode"` are not supported together.')
        if strict:
            raise RuntimeError('jacobian: `strict=True` and `strategy="forward-mode"` are not supported together.')
        if not vectorize:
            raise NotImplementedError('jacobian: `strategy="forward-mode"` is only implemented for `vectorize=True`.')
    if strict and vectorize:
        raise RuntimeError("jacobian: `strict=True` and `vectorize=True` are not supported together.")
    with enable_grad():
        call = Call(func, inputs, "jacobian", create_graph, strict)
        found = []
        for number, output in enumerate(call.outputs):
            parts = rows(output, call.starts, create_graph, False)
            like = [rt.zeros((*output.shape, *start.shape), dtype=start.dtype) for start in call.starts]
            message = f"Output {number} of the user-provided function is independent of input {{}}. This is not allowed in strict mode."
            found.append(unpacked(call.single, call.filled(parts, message, like)))
    return unpacked(call.several, found)


def second(func, inputs, name, create, strict):
    """A call of `func`, and its gradients with their graph."""
    call = Call(func, inputs, name, create, strict)
    call.one_number()
    # The graph of the gradients is always needed, but only `create` lets it go further than the inputs.
    found = pull(call.outputs, call.starts, [None], True, False)
    if strict:
        for place, value in enumerate(found):
            if value is None:
                raise RuntimeError(UNUSED.format(place))
            if not value.requires_grad:
                raise RuntimeError(CONSTANT.format(place))
    return call, [rt.zeros_like(start) if value is None else value for value, start in zip(found, call.starts)]


def functional_hessian(func, inputs, create_graph=False, strict=False, vectorize=False, outer_jacobian_strategy="reverse-mode"):
    """The second derivatives of a function whose result is one number."""
    if outer_jacobian_strategy not in ("forward-mode", "reverse-mode"):
        raise AssertionError('Expected strategy to be either "forward-mode" or "reverse-mode".')
    if outer_jacobian_strategy == "forward-mode" and not vectorize:
        raise NotImplementedError('hessian: `outer_jacobian_strategy="forward-mode"` is only implemented for `vectorize=True`.')
    with enable_grad():
        call, slopes = second(func, inputs, "hessian", create_graph, strict)
        found = []
        for slope in slopes:
            like = [rt.zeros((*slope.shape, *start.shape), dtype=start.dtype) for start in call.starts]
            found.append(unpacked(call.single, call.filled(rows(slope, call.starts, create_graph, False), CONSTANT, like)))
    return unpacked(call.single, found)


def vhp(func, inputs, v=None, create_graph=False, strict=False):
    """`func(*inputs)`, and `v` times its second derivatives."""
    with enable_grad():
        call, slopes = second(func, inputs, "vhp", create_graph, strict)
        v = call.vector_for_inputs(v)
        found = call.filled(pull(slopes, call.starts, v, create_graph, False), CONSTANT)
    return call.done(), unpacked(call.single, found)


def hvp(func, inputs, v=None, create_graph=False, strict=False):
    """`func(*inputs)`, and its second derivatives times `v`."""
    with enable_grad():
        call, slopes = second(func, inputs, "hvp", create_graph, strict)
        v = call.vector_for_inputs(v)
        found = call.filled(push(slopes, call.starts, v, create_graph), CONSTANT)
    return call.done(), unpacked(call.single, found)


# rustorch.autograd.forward_ad


class Levels(threading.local):
    """The tensors that `make_dual` made since `enter_dual_level`, with their tangents."""

    duals = mode = None


levels = Levels()
UnpackedDualTensor = namedtuple("UnpackedDualTensor", ("primal", "tangent"))


def enter_dual_level():
    if levels.duals is not None:
        raise RuntimeError("Nested forward mode AD is not supported at the moment")
    # Tangents need the graph, also in a program that turned gradients off before.
    levels.duals, levels.mode = [], enable_grad()
    levels.mode.__enter__()
    forward.depth += 1
    return 0


def exit_dual_level(*, level=None):
    if levels.duals is None or level not in (None, 0):
        raise RuntimeError("Trying to exit a forward AD level that was not the last one that was created. This is not supported.")
    levels.duals = None
    forward.depth -= 1
    levels.mode.__exit__(None, None, None)


@contextlib.contextmanager
def dual_level():
    """Where `make_dual` works. The tangents come from the graph, so dual tensors require gradients here."""
    level = enter_dual_level()
    try:
        yield level
    finally:
        exit_dual_level(level=level)


def make_dual(tensor, tangent, *, level=None):
    """`tensor`, but its results know how much they change if it changes by `tangent`."""
    if levels.duals is None:
        raise RuntimeError("Trying to create a dual Tensor for forward AD but no level exists, make sure to enter_dual_level() first.")
    for name, value in (("primal", tensor), ("tangent", tangent)):
        if not inexact(value):
            raise ValueError(f"Expected {name} to be floating point or complex, but got: {value.dtype}")
    if tensor.shape != tangent.shape:
        raise RuntimeError(
            "Trying to set a forward gradient that has a different size than that of the original Tensor, this is not supported. Tensor is of size "
            f"{list(tensor.shape)} while the given forward gradient is of size {list(tangent.shape)}."
        )
    if unpack_dual(tensor).tangent is not None:
        raise NotImplementedError("make_dual of a tensor that already has a tangent")
    with enable_grad():
        dual = begin(tensor, True)
    levels.duals.append((dual, tangent))
    return dual


def unpack_dual(tensor, *, level=None):
    """`(primal, tangent)`, where the tangent is None for a tensor that no dual tensor has changed."""
    if not levels.duals or not tensor.requires_grad:
        return UnpackedDualTensor(tensor, None)
    starts = [dual for dual, _ in levels.duals]
    tangents = [tangent for _, tangent in levels.duals]
    (found,) = push([tensor], starts, tangents, elsewhere([tensor, *tangents], starts))
    return UnpackedDualTensor(tensor if found is None else finished(tensor, starts, True), found)


# gradcheck


class GradcheckError(RuntimeError):
    """The gradient of a function is not the one that small changes of its inputs show."""


def numerical_columns(func, inputs, wanted, eps):
    """The derivative of each output for each wanted input, from small changes of the inputs themselves."""

    def outputs():
        with no_grad():
            return [value.detach().clone() for value in tensors_of(func(*inputs))]

    found = []
    for input in wanted:
        values = input.detach().clone().reshape(-1)
        columns = []
        try:
            for place in range(values.numel()):
                sides = []
                for step in (eps, -eps):
                    changed = values.clone()
                    changed[place] += step
                    input.data.copy_(changed.reshape(input.shape))
                    sides.append(outputs())
                columns.append([(up - down) / (2 * eps) for up, down in zip(*sides)])
        finally:
            input.data.copy_(values.reshape(input.shape))
        found.append([rt.stack(column, -1).reshape((*column[0].shape, *input.shape)) for column in zip(*columns)])
    return found


def tensors_of(result):
    return [value for value in flat(result)[0] if isinstance(value, Tensor) and inexact(value)]


def in_parts(func, inputs):
    """The same function from the real and imaginary parts of the inputs to those of the results, which has usual derivatives."""
    values, rebuild = flat(inputs)
    split = [isinstance(value, Tensor) and value.is_complex() and value.requires_grad for value in values]

    def on_parts(*parts):
        with enable_grad():  # Also under `no_grad`, the function sees which inputs require gradients.
            parts = [part.view_as_complex() if joined else part for part, joined in zip(flat(parts)[0], split)]
        return [value.view_as_real() if value.is_complex() else value for value in tensors_of(func(*rebuild(parts)))]

    return on_parts, rebuild([value.detach().view_as_real().requires_grad_() if joined else value for value, joined in zip(values, split)])


def gradcheck(
    func, inputs, *, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True, nondet_tol=0.0, check_undefined_grad=True, check_grad_dtypes=False,
    check_batched_grad=False, check_batched_forward_grad=False, check_forward_ad=False, check_backward_ad=True, fast_mode=False, masked=None,
):
    """Compares the gradients of `func` with small changes of those `inputs` that require gradients.

    `fast_mode` also checks everything, and gradients of a batch are the same runs here."""
    if not check_forward_ad and not check_backward_ad:
        raise AssertionError("Expected at least one of check_forward_ad or check_backward_ad to be True")
    if check_batched_grad and not check_backward_ad:
        raise AssertionError("Setting check_batched_grad=True requires check_backward_ad to be True")
    if check_batched_forward_grad and not check_forward_ad:
        raise AssertionError("Setting check_batched_forward_grad=True requires check_forward_ad to be True")
    try:
        compare_gradients(func, inputs, eps, atol, rtol, nondet_tol, check_forward_ad, check_backward_ad)
    except GradcheckError:
        if raise_exception:
            raise
        return False
    return True


def compare_gradients(func, inputs, eps, atol, rtol, nondet_tol, forward, reverse):
    inputs = tuple(inputs) if isinstance(inputs, (tuple, list)) else (inputs,)
    wanted = [value for value in flat(inputs)[0] if isinstance(value, Tensor) and value.requires_grad]
    if not wanted:
        raise ValueError("gradcheck expects at least one input tensor to require gradient, but none of the them have requires_grad=True.")
    for place, value in enumerate(wanted):
        if value.dtype not in (rt.float64, rt.complex128):
            warnings.warn(f"Input #{place} requires gradient and is not a double precision floating point. This check will likely fail if all the inputs are not of double precision.", stacklevel=4)
    func, inputs = in_parts(func, inputs)
    wanted = [value for value in flat(inputs)[0] if isinstance(value, Tensor) and value.requires_grad]
    outputs = tensors_of(func(*inputs))
    numbers = numerical_columns(func, inputs, wanted, eps)

    def compare(found, kind, output):
        for place, value in enumerate(found):
            if numbers[place] and not rt.allclose(value.to(rt.float64), numbers[place][output].to(rt.float64), rtol, atol):
                raise GradcheckError(
                    f"{kind} mismatch for output {output} with respect to input {place},\nnumerical:{numbers[place][output]}\nanalytical:{value}\n"
                )

    for place, output in enumerate(outputs):
        if reverse:
            found, again = (rows(output, wanted, False) for _ in range(2))
            compare(found, "Jacobian", place)
            if any(value.numel() and (value - other).abs().max().item() > nondet_tol for value, other in zip(found, again)):
                raise GradcheckError(
                    "Backward is not reentrant, i.e., running backward with same input and grad_output multiple times gives different values, although "
                    f"analytical gradient matches numerical gradient. The tolerance for nondeterminism was {nondet_tol}."
                )
        if forward:
            found = []
            for number, input in enumerate(wanted):
                columns = []
                for part in range(input.numel()):
                    unit = rt.zeros(input.numel(), dtype=input.dtype)
                    unit[part] = 1
                    (moved,) = push([output], [input], [unit.reshape(input.shape)], False)
                    columns.append(rt.zeros_like(output) if moved is None else moved)
                found.append(rt.stack(columns, -1).reshape((*output.shape, *input.shape)) if columns else rt.zeros((*output.shape, *input.shape), dtype=input.dtype))
            compare(found, "Jacobian computed with forward mode", place)


def gradgradcheck(
    func, inputs, grad_outputs=None, *, eps=1e-6, atol=1e-5, rtol=1e-3, gen_non_contig_grad_outputs=False, raise_exception=True, nondet_tol=0.0,
    check_undefined_grad=True, check_grad_dtypes=False, check_batched_grad=False, check_fwd_over_rev=False, check_rev_over_rev=True, fast_mode=False, masked=False,
):
    """`gradcheck` for the gradients of `func`, for random gradients of its result or `grad_outputs`."""
    if not check_fwd_over_rev and not check_rev_over_rev:
        raise AssertionError("Expected at least one of check_fwd_over_rev or check_rev_over_rev to be True")
    inputs = tuple(inputs) if isinstance(inputs, (tuple, list)) else (inputs,)

    def tracked(*values):
        return [value for value in tensors_of(func(*values)) if value.requires_grad]

    if grad_outputs is None:
        grad_outputs = tuple(rt.randn_like(value).requires_grad_() for value in tracked(*inputs))
    else:
        grad_outputs = tuple(grad_outputs) if isinstance(grad_outputs, (tuple, list)) else (grad_outputs,)

    def gradients(*values):
        values, given = values[: len(inputs)], values[len(inputs) :]
        with enable_grad():
            wanted = [value for value in flat(values)[0] if isinstance(value, Tensor) and value.requires_grad]
            return tuple(value for value in pull(tracked(*values), wanted, given, True, False) if value is not None)

    return gradcheck(
        gradients, (*inputs, *grad_outputs), eps=eps, atol=atol, rtol=rtol, raise_exception=raise_exception, nondet_tol=nondet_tol,
        check_forward_ad=check_fwd_over_rev, check_backward_ad=check_rev_over_rev,
    )


def install():
    for path, functions in {
        "autograd.functional": {"vjp": functional_vjp, "jvp": functional_jvp, "jacobian": jacobian, "hessian": functional_hessian, "hvp": hvp, "vhp": vhp},
        "autograd.forward_ad": (UnpackedDualTensor, enter_dual_level, exit_dual_level, make_dual, unpack_dual, dual_level),
        "autograd.gradcheck": (gradcheck, gradgradcheck, GradcheckError),
        "func": (
            grad, grad_and_value, vjp, jvp, jacrev, jacfwd, hessian, vmap, linearize, functionalize, stack_module_state, replace_all_batch_norm_modules_,
            debug_unwrap, functional_call,
        ),
    }.items():
        submodule(path, **functions if isinstance(functions, dict) else {function.__name__: function for function in functions})
    # Like in PyTorch, the function has the name of its module.
    rt.autograd.gradcheck, rt.autograd.gradgradcheck, rt.vmap = gradcheck, gradgradcheck, vmap
