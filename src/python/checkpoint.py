"""`rustorch.utils.checkpoint`: computes a part of a model again in `backward`, instead of keeping its tensors."""

import contextlib
import warnings
import weakref

import rustorch._native as rt
from rustorch._dispatch import autocast, autocast_settings
from rustorch._gradients import BackwardHook, Function, RemovableHandle, backward, saved_tensors_hooks, warn_if_has_hooks
from rustorch._tensors import Tensor, enable_grad, no_grad, submodule


class CheckpointError(RuntimeError):
    """The second run of a function did not do the same as the first one."""


class Enough(BaseException):
    """Ends the second run, because all tensors that `backward` needs are there."""


early_stop_for_all = None


@contextlib.contextmanager
def set_checkpoint_early_stop(enable):
    """Whether a second run ends as soon as it has all tensors, for all checkpoints in this block."""
    global early_stop_for_all
    before, early_stop_for_all = early_stop_for_all, enable
    try:
        yield
    finally:
        early_stop_for_all = before


@contextlib.contextmanager
def set_checkpoint_debug_enabled(enabled):
    """Accepted, but errors have no list of operations."""
    yield


def noop_context_fn():
    return contextlib.nullcontext(), contextlib.nullcontext()


@contextlib.contextmanager
def random_state(state):
    """Random numbers begin at `state` in this block, and afterwards go on as if it had not run."""
    if state is None:
        yield
        return
    before = rt.get_rng_state()
    rt.set_rng_state(state)
    try:
        yield
    finally:
        rt.set_rng_state(before)


class Place:
    """Stands for a tensor that is not kept."""

    __slots__ = ("kind", "__weakref__")

    def __init__(self, tensor):
        self.kind = kind_of(tensor)


def kind_of(tensor):
    return {"shape": tensor.shape, "dtype": tensor.dtype, "device": tensor.device}


class Frame:
    """The tensors that one call of a function saved."""

    def __init__(self, again, early_stop, check):
        self.again, self.early_stop, self.check = again, early_stop, check
        self.places, self.number, self.values = [], None, weakref.WeakKeyDictionary()

    def pack(self, tensor):
        place = Place(tensor)
        # Weak, so that a value goes away together with the part of the graph that needs it.
        self.places.append(weakref.ref(place))
        return place

    def unpack(self, place):
        number = rt._running()
        if number is None or number[0] != self.number or place not in self.values:
            self.number, self.values = number and number[0], weakref.WeakKeyDictionary()
            self.compute()
        return self.values[place]

    def compute(self):
        count, different = 0, []

        def pack(tensor):
            nonlocal count
            count += 1
            if count > len(self.places):
                raise CheckpointError("checkpoint: trying to save more tensors during recomputation than during the original forward pass.")
            place = self.places[count - 1]()
            if place is not None:
                if self.check and place.kind != kind_of(tensor):
                    different.append(f"tensor at position {count - 1}:\nsaved metadata: {place.kind}\nrecomputed metadata: {kind_of(tensor)}\n")
                self.values[place] = tensor.detach()
            if self.early_stop and count == len(self.places):
                raise Enough
            return tensor

        with contextlib.suppress(Enough), saved_tensors_hooks(pack, lambda tensor: tensor):
            self.again()
        if count != len(self.places):
            raise CheckpointError(
                "checkpoint: A different number of tensors was saved during the original forward and recomputation.\n"
                f"Number of tensors saved during forward: {len(self.places)}\nNumber of tensors saved during recomputation: {count}."
            )
        if different:
            raise CheckpointError(
                "checkpoint: Recomputed values for the following tensors have different metadata than during the forward pass.\n" + "".join(different)
            )


def without_reentry(function, args, kwargs, contexts, check, early_stop, preserve):
    first, second = contexts()
    state, settings = rt.get_rng_state() if preserve else None, autocast_settings()
    # In another checkpoint, these are tensors that the outer one computes again.
    keep = lambda value: (rt._keep(value), value.requires_grad) if isinstance(value, Tensor) else (lambda: value, None)  # noqa: E731
    kept, named = [keep(value) for value in args], {name: keep(value) for name, value in kwargs.items()}

    def value_of(value, requires_grad):
        return value() if requires_grad is None else value().detach().requires_grad_(requires_grad)

    def again():
        with enable_grad(), random_state(state), autocast(**settings), second:
            function(*(value_of(*value) for value in kept), **{name: value_of(*value) for name, value in named.items()})

    frame = Frame(again, early_stop if early_stop_for_all is None else early_stop_for_all, check)
    with saved_tensors_hooks(frame.pack, frame.unpack), first:
        return function(*args, **kwargs)


def check_backward_validity(inputs):
    if not any(isinstance(value, Tensor) and value.requires_grad for value in inputs):
        warnings.warn("None of the inputs have requires_grad=True. Gradients will be None", stacklevel=2)


def detach_variable(inputs):
    if not isinstance(inputs, tuple):
        raise RuntimeError("Only tuple of tensors is supported. Got Unsupported input type: ", type(inputs).__name__)
    return tuple(value.detach().requires_grad_(value.requires_grad) if isinstance(value, Tensor) else value for value in inputs)


class CheckpointFunction(Function):
    """A checkpoint that calls `backward` within `backward`."""

    @staticmethod
    def forward(ctx, run_function, preserve_rng_state, *args):
        check_backward_validity(args)
        ctx.run_function, ctx.state = run_function, rt.get_rng_state() if preserve_rng_state else None
        ctx.settings = autocast_settings()
        ctx.others = [None if isinstance(value, Tensor) else value for value in args]
        ctx.save_for_backward(*(value if isinstance(value, Tensor) else None for value in args))
        with no_grad():
            return run_function(*args)

    @staticmethod
    def backward(ctx, *gradients):
        if not rt._running()[1]:
            raise RuntimeError(
                "When use_reentrant=True, rustorch.utils.checkpoint is incompatible with .grad() or passing an `inputs` parameter to .backward(). To resolve this "
                "error, you can either set use_reentrant=False, or call .backward() without passing the `inputs` argument."
            )
        inputs = detach_variable(tuple(other if value is None else value for value, other in zip(ctx.saved_tensors, ctx.others)))
        with random_state(ctx.state), enable_grad(), autocast(**ctx.settings):
            outputs = ctx.run_function(*inputs)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        pairs = [(output, gradient) for output, gradient in zip(outputs, gradients) if isinstance(output, Tensor) and output.requires_grad]
        if not pairs:
            raise RuntimeError("none of output has requires_grad=True, this checkpoint() is not necessary")
        backward(*zip(*pairs))
        return (None, None, *(value.grad if isinstance(value, Tensor) else None for value in inputs))


def checkpoint(
    function, *args, use_reentrant=None, context_fn=noop_context_fn, determinism_check="default", debug=False, early_stop=True, preserve_rng_state=True, **kwargs,
):
    """`function(*args, **kwargs)`, but `backward` calls it again, so that its tensors need no memory until then."""
    if use_reentrant is None:
        warnings.warn("checkpoint: the use_reentrant parameter should be passed explicitly. use_reentrant=False is recommended, the default is True.", stacklevel=2)
        use_reentrant = True
    if use_reentrant:
        if kwargs:
            raise ValueError("Unexpected keyword arguments: " + ",".join(kwargs))
        if context_fn is not noop_context_fn or debug:
            raise ValueError("Passing `context_fn` or `debug` is only supported when use_reentrant=False.")
        return CheckpointFunction.apply(function, preserve_rng_state, *args)
    if determinism_check not in ("default", "none"):
        raise ValueError(f"determinism_check should be one of ['default', 'none'], but got {determinism_check}")
    return without_reentry(function, args, kwargs, context_fn, determinism_check == "default", early_stop, preserve_rng_state)


def checkpoint_sequential(functions, segments, input, use_reentrant=None, *, preserve_rng_state=True, **kwargs):
    """Calls `functions` one after another, in `segments` parts with a checkpoint for all but the last one."""
    if use_reentrant is None:
        warnings.warn("checkpoint_sequential: the use_reentrant parameter should be passed explicitly. use_reentrant=False is recommended, the default is True.", stacklevel=2)
        use_reentrant = True
    if kwargs:
        raise ValueError("Unexpected keyword arguments: " + ",".join(kwargs))
    functions = list(functions.children()) if isinstance(functions, rt.nn.Sequential) else list(functions)
    size = len(functions) // segments

    def part(chosen):
        def call(value):
            for function in chosen:
                value = function(value)
            return value

        return call

    end = size * (segments - 1)
    for start in range(0, end, size):
        input = checkpoint(part(functions[start : start + size]), input, use_reentrant=use_reentrant, preserve_rng_state=preserve_rng_state)
    return part(functions[end:])(input)


# rustorch.utils.hooks


def unserializable_hook(f):
    """Marks a hook that `rustorch.save` should warn about."""
    f.__torch_unserializable__ = True
    return f


def install():
    names = (
        checkpoint, checkpoint_sequential, CheckpointError, CheckpointFunction, check_backward_validity, detach_variable, noop_context_fn,
        set_checkpoint_early_stop, set_checkpoint_debug_enabled,
    )
    submodule("utils.checkpoint", **{item.__name__: item for item in names})
    submodule(
        "utils.hooks", RemovableHandle=RemovableHandle, unserializable_hook=unserializable_hook, warn_if_has_hooks=warn_if_has_hooks, BackwardHook=BackwardHook,
    )
