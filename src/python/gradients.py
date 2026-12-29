"""`rustorch.autograd`: `backward`, `grad`, functions that run during `backward`, and functions with a gradient of the user."""

import abc
import contextlib
import functools
import inspect
import itertools
import threading
import warnings
import weakref
from collections import namedtuple

import rustorch._native as rt
from rustorch._tensors import Tensor, enable_grad, inference_mode, is_grad_enabled, no_grad, set_grad_enabled, strict_no_grad, submodule

# backward and grad


class GradientEdge(namedtuple("GradientEdge", ("node", "output_nr", "ownership_token"), defaults=(None,))):
    """Where the gradient of a tensor arrives, without the memory of the tensor. `ownership_token` keeps the graph."""


def get_gradient_edge(tensor):
    if not tensor.requires_grad:
        raise RuntimeError("It is not possible to get the gradient edge for a Tensor that does not require gradients")
    return GradientEdge(*rt._node(tensor, True), rt._edge(tensor))


def as_tensors(values):
    """A sequence of tensors, where an edge is a tensor without numbers."""
    values = (values,) if isinstance(values, (Tensor, GradientEdge)) else tuple(values)
    found = []
    for value in values:
        if isinstance(value, GradientEdge):
            if value.ownership_token is None:
                raise NotImplementedError("a GradientEdge has to come from get_gradient_edge(tensor)")
            value = value.ownership_token
        found.append(value)
    return found


def as_gradients(outputs, gradients, batched=False):
    gradients = [gradients] * (len(outputs) if gradients is None else 1) if gradients is None or isinstance(gradients, Tensor) else list(gradients)
    if len(gradients) != len(outputs):
        raise RuntimeError(f"got {len(outputs)} tensors and {len(gradients)} gradients")
    for place, (output, gradient) in enumerate(zip(outputs, gradients)):
        if gradient is not None and not isinstance(gradient, Tensor):
            raise TypeError(f"gradients can be either Tensors or None, but got {type(gradient).__name__}")
        if batched and gradient is not None and gradient.shape[1:] != output.shape:
            raise RuntimeError(
                "If `is_grads_batched=True`, we interpret the first dimension of each grad_output as the batch dimension. The sizes of the remaining "
                "dimensions are expected to match the shape of corresponding output, but a mismatch was detected: "
                f"grad_output[{place}] has a shape of {gradient.shape[1:]} and output[{place}] has a shape of {output.shape}."
            )
    return gradients


def backward(tensors, grad_tensors=None, retain_graph=None, create_graph=False, grad_variables=None, inputs=None):
    """Adds the gradients of the sum of `tensors` to the leaves that they were computed from, or only to `inputs`."""
    if grad_variables is not None:
        warnings.warn("`grad_variables` is deprecated. Use `grad_tensors` instead.", FutureWarning, stacklevel=2)
        if grad_tensors is not None:
            raise RuntimeError("`grad_tensors` and `grad_variables` (deprecated) arguments both passed to `backward()`. Please only use `grad_tensors`.")
        grad_tensors = grad_variables
    if inputs is not None:
        inputs = as_tensors(inputs)
        if not inputs:
            raise RuntimeError("`inputs` argument to `backward()` cannot be empty.")
        for input in inputs:
            input.retain_grad()
    if create_graph:
        warnings.warn(
            "backward() with create_graph=True makes each leaf and its gradient keep each other in memory. Use autograd.grad for this, or set the "
            "`grad` of the leaves to None afterwards.", stacklevel=2,
        )
    tensors = as_tensors(tensors)
    gradients = as_gradients(tensors, grad_tensors)
    rt._run_backward(tensors, gradients, inputs, create_graph if retain_graph is None else bool(retain_graph), bool(create_graph), True)


def tensor_backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
    """Adds the gradients of this tensor to the leaves that it was computed from."""
    if inputs is None and not create_graph and gradient is None:
        # The usual case, without the work for the others.
        rt._run_backward([self], [None], None, bool(retain_graph), False, True)
    else:
        backward(self, gradient, retain_graph, create_graph, inputs=inputs)


def grad(
    outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, only_inputs=True, allow_unused=None, is_grads_batched=False,
    materialize_grads=False,
):
    """The gradients of the sum of `outputs` for each of the `inputs`. The leaves do not change."""
    if materialize_grads and allow_unused is False:
        raise ValueError("Expected allow_unused to be True or not passed when materialize_grads=True, but got: allow_unused=False.")
    if not only_inputs:
        warnings.warn("only_inputs argument is deprecated and is ignored now (defaults to True).", FutureWarning, stacklevel=2)
    allow_unused = materialize_grads if allow_unused is None else allow_unused
    retain_graph = create_graph if retain_graph is None else bool(retain_graph)
    outputs, wanted = as_tensors(outputs), as_tensors(inputs)
    if not all(input.requires_grad for input in wanted):
        raise RuntimeError("One of the differentiated Tensors does not require grad")
    gradients = as_gradients(outputs, grad_outputs, is_grads_batched)
    if is_grads_batched:
        found = batch_of_gradients(outputs, wanted, gradients, retain_graph, create_graph)
    else:
        found = rt._run_backward(outputs, gradients, wanted, retain_graph, bool(create_graph), False)
    if not allow_unused and any(gradient is None for gradient in found):
        raise RuntimeError(
            "One of the differentiated Tensors appears to not have been used in the graph. Set allow_unused=True if this is the desired behavior."
        )
    if materialize_grads:
        found = [rt.zeros_like(input, requires_grad=True) if gradient is None else gradient for input, gradient in zip(wanted, found)]
    return tuple(found)


def batch_of_gradients(outputs, inputs, gradients, retain_graph, create_graph):
    # shortcut: one run for each part, instead of one run with larger tensors. Change this if large jacobians are too slow.
    count = next((len(gradient) for gradient in gradients if gradient is not None), 1)
    runs = []
    for place in range(count):
        parts = [None if gradient is None else gradient[place] for gradient in gradients]
        runs.append(rt._run_backward(outputs, parts, inputs, retain_graph or place + 1 < count, bool(create_graph), False))
    return [None if parts[0] is None else rt.stack(parts) for parts in zip(*runs)]


def variable(data, requires_grad=False, volatile=False):
    return data.requires_grad_() if requires_grad else data


# Nodes


class Node(abc.ABC):
    """An operation in the graph, as `grad_fn` gives it."""


Node.register(rt.Node)


class RemovableHandle:
    """`remove()` takes the function away again."""

    numbers = itertools.count()

    def __init__(self, hooks_dict, *, extra_dict=None):
        self.id, self.hooks, self.extra = next(RemovableHandle.numbers), hooks_dict, extra_dict

    def remove(self):
        for hooks in (self.hooks, *(self.extra if isinstance(self.extra, (list, tuple)) else [self.extra])):
            if hooks is not None:
                hooks.pop(self.id, None)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.remove()


class NodeHandle(RemovableHandle):
    def __init__(self, node, moment, function):
        super().__init__(None)
        # Weak, so that a handle does not keep the graph.
        self.node, self.number = node._weak(), node._add(moment, function)

    def remove(self):
        node = self.node()
        if node is not None:
            node._remove(self.number)


class Handles(RemovableHandle):
    def __init__(self, handles):
        super().__init__(None)
        self.handles = tuple(handles)

    def remove(self):
        for handle in self.handles:
            handle.remove()


def name_of(hook):
    return getattr(hook, "__name__", type(hook).__name__)


def checked(hook, gradients, changed):
    """What a function returned in the place of `gradients`, as a tuple."""
    if changed is None:
        return None
    if not isinstance(changed, tuple):
        changed = (changed,)
    if len(changed) != len(gradients):
        raise RuntimeError(f"hook '{name_of(hook)}' has returned an incorrect number of values (got {len(changed)}, but expected {len(gradients)})")
    for before, after in zip(gradients, changed):
        if after is None:
            continue
        if not isinstance(after, Tensor):
            raise TypeError(f"expected Variable, but hook returned '{type(after).__name__}'")
        if before is None:
            continue
        if before.dtype != after.dtype:
            raise RuntimeError(f"hook '{name_of(hook)}' has changed the type of value (was {before.type()} got {after.type()})")
        if before.shape != after.shape:
            raise RuntimeError(f"hook '{name_of(hook)}' has changed the size of value")
    return changed


def node_register_hook(self, fn):
    """`fn(grad_inputs, grad_outputs)` runs after this node and can return other `grad_inputs`."""
    return NodeHandle(self, "after", lambda inputs, outputs: checked(fn, inputs, fn(inputs, outputs)))


def node_register_prehook(self, fn):
    """`fn(grad_outputs)` runs before this node and can return other ones."""
    return NodeHandle(self, "before", lambda outputs, _: checked(fn, outputs, fn(outputs)))


def register_hook(self, hook):
    """`hook(grad)` runs when the gradient of this tensor is known, and can return another one.

    A hook that uses this tensor itself keeps it in memory until `remove()`: Python cannot see that they only hold each other."""
    if not self.requires_grad:
        raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")

    def run(gradients, _):
        changed = hook(gradients[0])
        return None if changed is None else checked(hook, gradients, (changed,))

    return NodeHandle(rt._node(self, False)[0], "tensor", run)


def register_post_accumulate_grad_hook(self, hook):
    """`hook(tensor)` runs after `backward` has added to the `grad` of this leaf."""
    if not self.requires_grad:
        raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
    if not self.is_leaf:
        raise RuntimeError("post accumulate grad hooks cannot be registered on non-leaf tensors")
    # The function belongs to the tensor, so it must not keep it alive.
    find = weakref.ref(self)

    def run(*_):
        found = find()
        if found is not None:
            hook(found)

    return NodeHandle(rt._node(self, False)[0], "collected", run)


def retain_grad(self):
    """Also keeps the gradient of a result as `grad`, which a leaf always does."""
    if not self.requires_grad:
        raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
    if not self.is_leaf:
        rt._node(self, False)[0]._retain()


def retains_grad(self):
    return self.requires_grad and not self.is_leaf and rt._node(self, False)[0]._retains()


def grad_fn(self):
    """The operation that computed this tensor, None for a leaf."""
    return None if self.is_leaf or not self.requires_grad else rt._node(self, True)[0]


def output_nr(self):
    return rt._node(self, True)[1] if self.requires_grad else 0


def register_multi_grad_hook(tensors, fn, *, mode="all"):
    """`fn` gets the gradients of all `tensors` once they are known, or the first one of them with "any"."""
    if mode not in ("all", "any"):
        raise ValueError(f"Expects mode to be one of ('all', 'any') but got {mode}")
    tensors, lock = tuple(tensors), threading.Lock()
    if mode == "any":
        last = []

        def first(gradient):
            number, _ = rt._running()
            with lock:
                known = number in last
                last[:] = [*last[-99:], number]
            if not known:
                fn(gradient)

        return Handles(tensor.register_hook(first) for tensor in tensors if tensor.requires_grad)
    for tensor in tensors:
        if not tensor.requires_grad:
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
    # Weak, because a node keeps its functions.
    nodes, runs = [rt._node(tensor, False)[0]._weak() for tensor in tensors], {}

    def collect(place, gradient):
        number, _ = rt._running()
        with lock:
            if number not in runs:
                found = [node() for node in nodes]
                runs[number] = [sum(rt._will_run([node for node in found if node is not None])), [None] * len(nodes)]
            run = runs[number]
            run[0], run[1][place] = run[0] - 1, gradient
            done = not run[0]
            if done:
                del runs[number]
        if done:
            fn(run[1])

    return Handles(tensor.register_hook(functools.partial(collect, place)) for place, tensor in enumerate(tensors))


def passed_on(tensors, change, name):
    """The same tensors, where `change(gradients)` can return other gradients. Tangents stay as they are."""
    return rt._join_results(tensors, tensors, lambda gradients, retain: gradients if rt._set_forward(None) else change(gradients), name, None)[0]


class BackwardHook:
    """Runs the functions of `register_full_backward_hook` and `register_full_backward_pre_hook` for one call of a module."""

    def __init__(self, module, user_hooks, user_pre_hooks):
        self.module, self.hooks, self.before = module, list(user_hooks), list(user_pre_hooks)
        self.gradients, self.count, self.has_inputs = None, 0, False

    def through(self, values, change, zeros):
        """`values`, whose gradients go through `change`, and whether one of them has a gradient. `zeros` stand for missing ones."""
        single, kind = not isinstance(values, tuple), type(values)
        values = (values,) if single else values
        places = [place for place, value in enumerate(values) if isinstance(value, Tensor) and value.requires_grad]
        if not places or not is_grad_enabled():
            return (values[0] if single else values), False

        # Without the values themselves, which would keep the graph and so each other.
        shapes = [isinstance(value, Tensor) and (value.shape, value.dtype) for value in values]

        def run(gradients):
            known = dict(zip(places, gradients))
            full = [known.get(place) for place in range(len(shapes))]
            if zeros:
                full = [rt.zeros(shape[0], dtype=shape[1]) if gradient is None and shape else gradient for gradient, shape in zip(full, shapes)]
            full = change(tuple(full))
            return tuple(full[place] for place in places)

        changed = dict(zip(places, passed_on([values[place] for place in places], run, "BackwardHookFunctionBackward")))
        values = tuple(changed.get(place, value) for place, value in enumerate(values))
        return (values[0] if single else kind(*values) if hasattr(kind, "_fields") else values), True

    def changed_by(self, hooks, gradients, name, *more):
        for hook in hooks:
            result = hook(self.module, gradients, *more)
            if result is None:
                continue
            result = result if isinstance(result, tuple) else (result,)
            if len(result) != len(gradients):
                raise RuntimeError(f"{name}, got {len(result)}, but expected {len(gradients)}")
            gradients = result
        return gradients

    def setup_input_hook(self, args):
        def finish(gradients):
            if self.gradients is None:
                # The gradient did not come through the output, as in a gradient of a gradient.
                return gradients
            known, self.gradients = self.gradients, None
            return self.changed_by(self.hooks, gradients, "Backward hook returned an invalid number of grad_input", known)

        self.count = len(args)
        args, self.has_inputs = self.through(args, finish, True)
        return args

    def setup_output_hook(self, args):
        def begin(gradients):
            gradients = self.changed_by(self.before, gradients, "Backward pre hook returned an invalid number of grad_output")
            self.gradients = gradients
            if not self.has_inputs:
                if self.hooks:
                    warnings.warn("Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.", stacklevel=2)
                for hook in self.hooks:
                    result = hook(self.module, (None,) * self.count, gradients)
                    if result is not None and not (isinstance(result, tuple) and all(value is None for value in result)):
                        raise RuntimeError("Backward hook for Modules where no input requires gradient should always return None or None for all gradients.")
                self.gradients = None
            return gradients

        if not isinstance(args, (Tensor, tuple)):
            warnings.warn(f"For backward hooks to be called, module output should be a Tensor or a tuple of Tensors but received {type(args)}", stacklevel=2)
        return self.through(args, begin, False)[0]


def warn_if_has_hooks(tensor):
    if getattr(tensor, "_backward_hooks", None):
        for hook in tensor._backward_hooks.values():
            if not hasattr(hook, "__torch_unserializable__"):
                warnings.warn(f"backward hook {hook!r} on tensor will not be serialized.", stacklevel=2)


# What the graph keeps


class Packing(threading.local):
    def __init__(self):
        self.pairs, self.refused = [], None


packing = Packing()


def use_last_pair():
    """Tells Rust what to do with the tensors that it saves from now on."""
    if not packing.pairs or packing.pairs[-1] is None:
        rt._set_pack(None)
        return
    pack, unpack = packing.pairs[-1]

    def convert(tensor):
        with no_grad():
            packed = pack(tensor)

        def again():
            value = unpack(packed)
            if not isinstance(value, Tensor):
                raise TypeError("Output of saved tensor unpack_hook expected to be a Tensor but got result of type " + type(value).__name__)
            return value

        return again

    rt._set_pack(convert)


class saved_tensors_hooks:
    """`pack_hook` gets each tensor that an operation saves for `backward`, and `unpack_hook` turns its result into the tensor again."""

    def __init__(self, pack_hook, unpack_hook):
        self.pack_hook, self.unpack_hook = pack_hook, unpack_hook

    def __enter__(self):
        if packing.refused is not None:
            raise RuntimeError(packing.refused)
        packing.pairs.append((self.pack_hook, self.unpack_hook))
        use_last_pair()

    def __exit__(self, *error):
        packing.pairs.pop()
        use_last_pair()


class save_on_cpu(saved_tensors_hooks):
    """Nothing to move, because all tensors are on the CPU."""

    def __init__(self, pin_memory=False, device_type="cuda"):
        super().__init__(lambda tensor: tensor, lambda tensor: tensor)


@contextlib.contextmanager
def disable_saved_tensors_hooks(error_message):
    if packing.pairs:
        raise RuntimeError("Hooks are already enabled: " + error_message)
    before, packing.refused = packing.refused, error_message
    try:
        yield
    finally:
        packing.refused = before


@contextlib.contextmanager
def allow_mutation_on_saved_tensors():
    """Always allowed here: a saved tensor keeps its values when the original one changes."""
    yield None


def increment_version(tensor):
    """Nothing to do: saved tensors do not depend on versions."""


# Functions of the user


class FunctionCtx:
    """What `forward` keeps for `backward`."""

    materialize_grads, to_save, dirty_tensors, non_differentiable, saved_for_forward = True, (), (), (), ()

    def save_for_backward(self, *tensors):
        self.to_save = tensors

    def save_for_forward(self, *tensors):
        for tensor in tensors:
            if tensor is not None and not isinstance(tensor, Tensor):
                raise AssertionError("save_for_forward expects all arguments to be tensors; you should save non-tensors as attributes on ctx.")
        self.saved_for_forward = tensors

    def mark_dirty(self, *args):
        self.dirty_tensors = args

    def mark_shared_storage(self, *pairs):
        warnings.warn("`mark_shared_storage` is deprecated. Tensors with shared storages are automatically tracked.", FutureWarning, stacklevel=2)

    def mark_non_differentiable(self, *args):
        self.non_differentiable = args

    def set_materialize_grads(self, value):
        self.materialize_grads = value


def by_node(name):
    """What the node of a function knows."""

    def ask(self, *args):
        node = self._node()
        if node is None:
            raise RuntimeError("the graph of this function does not exist any more")
        value = getattr(node, name)
        return value(*args) if callable(value) else value

    return ask


FREED = """Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward."""


class BackwardCFunction(FunctionCtx):
    """The `ctx` of one call, and its `grad_fn`. Both share their attributes, but only `grad_fn` keeps the graph alive."""

    __slots__ = ("_node",)

    def __init__(self):
        self._node, self._kept, self._kept_forward = lambda: None, (), None

    @property
    def saved_tensors(self):
        if self._kept is None:
            raise RuntimeError(FREED)
        return tuple(None if kept is None else kept() for kept in self._kept)

    saved_variables = saved_tensors
    next_functions = property(by_node("next_functions"))
    metadata = property(by_node("metadata"))
    name = lambda self: type(self).__name__  # noqa: E731
    register_hook, register_prehook, _sequence_nr = by_node("register_hook"), by_node("register_prehook"), by_node("_sequence_nr")
    _add, _remove = by_node("_add"), by_node("_remove")

    def maybe_clear_saved_tensors(self):
        self._kept = None

    def __eq__(self, other):
        return isinstance(other, BackwardCFunction) and self.__dict__ is other.__dict__

    def __hash__(self):
        return id(self.__dict__)

    def __repr__(self):
        return f"<rustorch.autograd.function.{type(self).__name__} object at {hex(id(self.__dict__))}>"

    def shown(self, node):
        """This object for `grad_fn`."""
        result = object.__new__(type(self))
        result.__dict__, result._node = self.__dict__, lambda: node
        return result

    def apply(self, *gradients):
        function = self._forward_cls
        if function.backward is not Function.backward and function.vjp is not Function.vjp:
            raise RuntimeError("Implementing both 'backward' and 'vjp' for a custom Function is not allowed. You should only implement one of them.")
        without_jvp = function.jvp is Function.jvp
        if rt._set_forward(None) and without_jvp:
            raise NotImplementedError("You must implement the jvp function for custom autograd.Function to use it with forward mode AD.")
        if rt._set_forward(None) or function.backward is Function.backward and function.vjp is Function.vjp and not without_jvp:
            return self.turned(gradients)
        return (function.vjp if function.vjp is not Function.vjp else function.backward)(self, *gradients)

    def turned(self, gradients):
        """The gradients from `jvp`, which is linear in the tangents."""
        again, kept = is_grad_enabled(), self._kept
        if self._kept_forward is not None:
            self._kept = self._kept_forward
        try:
            with enable_grad():
                tangents = [None if kind is None else rt.zeros(kind[0], dtype=kind[1], requires_grad=True) for kind in self._inputs]
                changes = self.apply_jvp(*tangents)
        finally:
            self._kept = kept
        changes = changes if isinstance(changes, tuple) else (changes,)
        pairs = [(change, gradient) for change, gradient in zip(changes, gradients) if change is not None and change.requires_grad]
        wanted = [tangent for tangent in tangents if tangent is not None]
        found = iter(rt._run_backward(*zip(*pairs), wanted, True, again, False) if pairs else [None] * len(wanted))
        return tuple(None if tangent is None else next(found) for tangent in tangents)

    def apply_jvp(self, *tangents):
        return self._forward_cls.jvp(self, *tangents)


Node.register(BackwardCFunction)


def run_function(ctx, inputs, results, gradients, retain):
    """The gradients of all `inputs`, where None stands for one without a gradient. `results` has the shape and dtype of each result."""
    if ctx.materialize_grads:
        gradients = [
            rt.zeros(result[0], dtype=result[1]) if gradient is None and result is not None else gradient for gradient, result in zip(gradients, results)
        ]
    name, found = type(ctx).__name__, ctx.apply(*gradients)
    if not retain and ctx._kept:
        ctx._kept = ctx._kept_forward = None
    found = found if isinstance(found, tuple) else (found,)
    if len(found) > len(inputs) and all(value is None for value in found[len(inputs) :]):
        found = found[: len(inputs)]
    if len(found) != len(inputs):
        raise RuntimeError(f"function {name} returned an incorrect number of gradients (expected {len(inputs)}, got {len(found)})")
    for place, (value, shape) in enumerate(zip(found, inputs)):
        if value is None:
            continue
        if not isinstance(value, Tensor):
            raise RuntimeError(f"expected Variable or None (got {type(value).__name__})")
        if shape is None:
            raise RuntimeError(
                f"function {name} returned a gradient different than None at position {place + 1}, but the corresponding forward input was not a Variable"
            )
        if value.shape != shape and not fits(value.shape, shape):
            raise RuntimeError(f"Function {name} returned an invalid gradient at index {place} - got {list(value.shape)} but expected shape compatible with {list(shape)}")
    return [value for value, shape in zip(found, inputs) if shape is not None]


def fits(shape, smaller):
    """Whether `smaller` can be repeated to `shape`."""
    return len(shape) >= len(smaller) and all(b in (1, a) for a, b in zip(reversed(shape), reversed(smaller)))


class FunctionMeta(type):
    """Gives each function a class for its `ctx`."""

    def __init__(cls, name, bases, attributes):
        cls._backward_cls = type(f"{name}Backward", (BackwardCFunction,), {"_forward_cls": cls, "__slots__": (), "__module__": "rustorch.autograd.function"})
        super().__init__(name, bases, attributes)


class Function(metaclass=FunctionMeta):
    """An operation whose `forward` and `backward` a program defines. `apply` calls it."""

    generate_vmap_rule = False

    def __init__(self, *args, **kwargs):
        warnings.warn(
            f"{type(self)} should not be instantiated. Methods on autograd functions are all static, so you should invoke them on the class itself.",
            DeprecationWarning, stacklevel=2,
        )

    def __call__(self, *args, **kwargs):
        raise RuntimeError("Legacy autograd function with non-static forward method is deprecated. Please use new-style autograd function with static forward method.")

    @staticmethod
    def forward(*args, **kwargs):
        raise NotImplementedError("You must implement the forward function for custom autograd.Function.")

    @staticmethod
    def setup_context(ctx, inputs, output):
        raise NotImplementedError("setup_context is not implemented.")

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise NotImplementedError("You must implement either the backward or vjp method for your custom autograd.Function to use it with backward mode AD.")

    vjp = backward

    @staticmethod
    def jvp(ctx, *grad_inputs):
        raise NotImplementedError("You must implement the jvp function for custom autograd.Function to use it with forward mode AD.")

    @staticmethod
    def vmap(info, in_dims, *args):
        raise NotImplementedError("To use autograd.Function with vmap, you must either override the vmap staticmethod or set generate_vmap_rule=True.")

    @classmethod
    def apply(cls, *args, **kwargs):
        separate = cls.setup_context is not Function.setup_context
        if separate:
            bound = inspect.signature(cls.forward).bind(*args, **kwargs)
            bound.apply_defaults()
            args, kwargs = bound.args, {}
        if kwargs:
            raise TypeError("apply() takes no keyword arguments")
        ctx = cls._backward_cls()
        ctx.needs_input_grad = tuple(isinstance(value, Tensor) and value.requires_grad for value in args)
        records = is_grad_enabled() and any(ctx.needs_input_grad)
        with no_grad():
            result = cls.forward(*args) if separate else cls.forward(ctx, *args)
            if separate:
                cls.setup_context(ctx, args, result)
        single = not isinstance(result, tuple)
        outputs = (result,) if single else result
        outputs = finish(ctx, args, outputs, records)
        return outputs[0] if single else outputs


def finish(ctx, args, outputs, records):
    """The results of a function with their graph, if it `records` one."""
    dirty, constant = {id(value) for value in ctx.dirty_tensors}, {id(value) for value in ctx.non_differentiable}
    if dirty - {id(value) for value in outputs}:
        raise RuntimeError(
            "Some elements marked as dirty during the forward method were not returned as output. The inputs that are modified inplace must all be outputs of the Function."
        )
    given = {id(value) for value in args if isinstance(value, Tensor)}
    if not records:
        # Another tensor, because the result is not the input.
        return tuple(value.detach() if isinstance(value, Tensor) and id(value) in given and id(value) not in dirty else value for value in outputs)
    for value in ctx.dirty_tensors:
        if value.is_leaf and value.requires_grad:
            raise RuntimeError("a leaf Variable that requires grad has been used in an in-place operation.")
        # Views would not see the function in their graph.
        value._check_alone()
    for place, value in enumerate(ctx.to_save):
        if value is not None and not isinstance(value, Tensor):
            raise TypeError(f"save_for_backward can only save variables, but argument {place} is of type {type(value).__name__}")
    joined = {place: value for place, value in enumerate(outputs) if isinstance(value, Tensor) and value.is_floating_point() and id(value) not in constant}
    saved, for_forward = ctx.to_save or ctx.saved_for_forward, ctx.saved_for_forward if ctx.to_save else ()
    ctx.to_save = ctx.saved_for_forward = ()
    ctx._inputs = [(value.shape, value.dtype) if isinstance(value, Tensor) and value.is_floating_point() else None for value in args]
    inputs = [value for value in args if isinstance(value, Tensor)]
    shapes = [value.shape if isinstance(value, Tensor) else None for value in args]
    results = [(value.shape, value.dtype) if isinstance(value, Tensor) else None for value in outputs]

    def backward(gradients, retain):
        by_place = dict(zip(joined, gradients))
        return run_function(ctx, shapes, results, [by_place.get(place) for place in range(len(outputs))], retain)

    tensors, node = rt._join_results(list(joined.values()), inputs, backward, type(ctx).__name__, ctx.shown)
    ctx._node = node._weak()
    linked = dict(zip(joined, tensors))
    # The graph of a saved result begins at this function, which must not keep itself alive.
    own = {id(outputs[place]): rt._keep_result(tensor) for place, tensor in linked.items() if id(outputs[place]) not in given}

    def keep(values):
        return tuple(None if value is None else own[id(value)] if id(value) in own else rt._keep(value) for value in values)

    ctx._kept, ctx._kept_forward = keep(saved), keep(for_forward) or None
    final = []
    for place, value in enumerate(outputs):
        if place in linked and id(value) in dirty:
            value._replace(linked[place], False)
        elif place in linked:
            value = linked[place]
        elif isinstance(value, Tensor) and id(value) not in dirty:
            value = value.detach()
        final.append(value)
    return tuple(final)


def once_differentiable(fn):
    """A `backward` whose result has no gradient itself: asking for it is an error."""

    @functools.wraps(fn)
    def call(ctx, *args):
        with no_grad():
            found = fn(ctx, *args)
        tracked = next((value for value in args if isinstance(value, Tensor) and value.requires_grad), None)
        if tracked is None or not is_grad_enabled():
            return found

        def fail(gradients, retain):
            raise RuntimeError("trying to differentiate twice a function that was marked with @once_differentiable")

        parts = found if isinstance(found, tuple) else (found,)
        kept = [value for value in parts if value is not None]
        kept = iter(rt._join_results(kept, [tracked], fail, "DelayedError", None)[0])
        parts = tuple(None if value is None else next(kept) for value in parts)
        return parts if isinstance(found, tuple) else parts[0]

    return call


class InplaceFunction(Function):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace


# Modes


class Anomaly:
    """Says where an operation was called if its gradient fails or has nan."""

    def __init__(self, mode=True, check_nan=True):
        self.before = rt._set_anomaly(bool(mode), bool(check_nan))

    def __enter__(self):
        pass

    def __exit__(self, *error):
        rt._set_anomaly(*self.before)


class set_detect_anomaly(Anomaly):
    def __init__(self, mode, check_nan=True):
        super().__init__(mode, check_nan)


class detect_anomaly(Anomaly):
    def __init__(self, check_nan=True):
        warnings.warn("Anomaly Detection has been enabled. This mode will increase the runtime and should only be enabled for debugging.", stacklevel=2)
        self.check_nan = check_nan

    def __enter__(self):
        super().__init__(True, self.check_nan)


def anomaly_mode():
    before = rt._set_anomaly(False, True)
    rt._set_anomaly(*before)
    return before


class set_multithreading_enabled:
    """Accepted, but `backward` uses threads only within an operation."""

    def __init__(self, mode):
        pass

    def __enter__(self):
        pass

    def __exit__(self, *error):
        pass


def install():
    rt.Node.register_hook, rt.Node.register_prehook = node_register_hook, node_register_prehook
    methods = {
        "register_hook": register_hook, "register_post_accumulate_grad_hook": register_post_accumulate_grad_hook, "retain_grad": retain_grad,
        "retains_grad": property(retains_grad), "grad_fn": property(grad_fn), "output_nr": property(output_nr),
        "backward": tensor_backward,
    }
    for name, method in methods.items():
        setattr(Tensor, name, method)
    modes = {"no_grad": strict_no_grad, "enable_grad": enable_grad, "set_grad_enabled": set_grad_enabled, "inference_mode": inference_mode, "set_multithreading_enabled": set_multithreading_enabled}
    submodule("autograd", backward=backward, grad=grad, Function=Function, variable=variable, Variable=variable, detect_anomaly=detect_anomaly, set_detect_anomaly=set_detect_anomaly, **modes)
    rt.autograd.is_multithreading_enabled, rt.autograd.is_view_replay_enabled = lambda: False, lambda: False
    submodule("autograd.grad_mode", **modes)
    submodule("autograd.anomaly_mode", detect_anomaly=detect_anomaly, set_detect_anomaly=set_detect_anomaly)
    submodule("autograd.variable", Variable=variable)
    names = {
        "Function": Function, "FunctionCtx": FunctionCtx, "FunctionMeta": FunctionMeta, "BackwardCFunction": BackwardCFunction, "InplaceFunction": InplaceFunction,
        "once_differentiable": once_differentiable,
    }
    submodule("autograd.function", **names)
    names = (
        GradientEdge, Node, allow_mutation_on_saved_tensors, disable_saved_tensors_hooks, get_gradient_edge, increment_version, register_multi_grad_hook, save_on_cpu,
        saved_tensors_hooks,
    )
    submodule("autograd.graph", **{item.__name__: item for item in names})
    rt.is_anomaly_enabled, rt.is_anomaly_check_nan_enabled = lambda: anomaly_mode()[0], lambda: anomaly_mode()[1]
    rt.set_anomaly_enabled = lambda mode, check_nan=True: rt._set_anomaly(bool(mode), bool(check_nan)) and None
