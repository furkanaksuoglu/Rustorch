"""Recurrent layers and attention, with the parameters and results of PyTorch."""

import copy
import math
from collections import namedtuple

import rustorch._native as rt
from rustorch._layers import Linear, Module, on_cpu
from rustorch._tensors import Tensor, full, submodule

nn = rt.nn
F = nn.functional


class PackedSequence(namedtuple("PackedSequence", ("data", "batch_sizes", "sorted_indices", "unsorted_indices"), defaults=(None, None, None))):
    """Sequences of different lengths without gaps: first all first steps, then all second ones, and so on. `batch_sizes`
    says how many sequences are long enough for each step."""

    __slots__ = ()

    def __new__(cls, data, batch_sizes=None, sorted_indices=None, unsorted_indices=None):
        if batch_sizes is None:  # A pair of the data and the sizes.
            data, batch_sizes = data
        if unsorted_indices is None:
            unsorted_indices = invert_permutation(sorted_indices)
        return super().__new__(cls, data, batch_sizes, sorted_indices, unsorted_indices)

    def to(self, *args, **options):
        data = self.data.to(*args, **options)
        return self if data is self.data else type(self)(data, *self[1:])

    def cpu(self):
        return self

    def pin_memory(self):
        return self

    is_cuda = False

    def is_pinned(self):
        return False


for name in ("double", "float", "long"):
    setattr(PackedSequence, name, lambda self, name=name: self.to(getattr(self.data, name)().dtype))


def invert_permutation(permutation):
    return None if permutation is None else rt.zeros_like(permutation).scatter_(0, permutation, rt.arange(permutation.numel()))


def pack_padded_sequence(input, lengths, batch_first=False, enforce_sorted=True):
    """The steps of all sequences without the padding after their ends."""
    lengths = lengths.long() if isinstance(lengths, Tensor) else rt.tensor(list(lengths), dtype="int64")
    order = None
    if not enforce_sorted:
        lengths, order = lengths.sort(descending=True)
        input = input.index_select(0 if batch_first else 1, order)
    input = input.transpose(0, 1) if batch_first else input
    sizes = lengths.tolist()
    if len(sizes) != input.shape[1]:
        raise RuntimeError(f"Expected `len(lengths)` to be equal to batch_size, but got {len(sizes)} (batch_size={input.shape[1]})")
    if not sizes or min(sizes) <= 0:
        raise RuntimeError("Length of all samples has to be greater than 0, but found an element in 'lengths' that is <= 0")
    if sizes != sorted(sizes, reverse=True):
        raise RuntimeError("`lengths` array must be sorted in decreasing order when `enforce_sorted` is True. You can pass `enforce_sorted=False` ...")
    if sizes[0] > input.shape[0]:
        raise RuntimeError(f"Expected sequences of at most {input.shape[0]} steps, but got a length of {sizes[0]}")
    inside = rt.arange(sizes[0]).unsqueeze(1) < lengths
    data = input[: sizes[0]].flatten(0, 1)[inside.reshape(-1).nonzero().squeeze(1)]
    return PackedSequence(data, inside.long().sum(1), order)


def pad_packed_sequence(sequence, batch_first=False, padding_value=0.0, total_length=None):
    """The opposite of `pack_padded_sequence`, and the lengths."""
    data, sizes = sequence.data, sequence.batch_sizes
    steps, count = sizes.numel(), int(sizes[0])
    if total_length is not None and total_length < steps:
        raise ValueError(f"Expected total_length to be at least the length of the longest sequence in input, but got total_length={total_length} and max sequence length being {steps}")
    inside = rt.arange(count) < sizes.unsqueeze(1)
    places, length = inside.reshape(-1).nonzero().squeeze(1), steps if total_length is None else total_length
    result = full((length * count, *data.shape[1:]), padding_value, dtype=data.dtype).index_copy(0, places, data)
    result, lengths = result.reshape(length, count, *data.shape[1:]), inside.long().sum(0)
    if sequence.unsorted_indices is not None:
        result, lengths = result.index_select(1, sequence.unsorted_indices), lengths[sequence.unsorted_indices]
    return result.transpose(0, 1) if batch_first else result, lengths


def pad_sequence(sequences, batch_first=False, padding_value=0.0, padding_side="right"):
    """Sequences of different lengths as one tensor."""
    if padding_side not in ("left", "right"):
        raise ValueError(f"padding_side should be 'left' or 'right', but got {padding_side!r}")
    sequences = list(sequences.unbind(0) if isinstance(sequences, Tensor) else sequences)
    if not sequences:
        raise RuntimeError("received an empty list of sequences")
    longest, rest, padded = max(part.shape[0] for part in sequences), sequences[0].shape[1:], []
    for part in sequences:
        gap = full((longest - part.shape[0], *rest), padding_value, dtype=part.dtype)
        padded.append(rt.cat([gap, part] if padding_side == "left" else [part, gap]))
    return rt.stack(padded, 0 if batch_first else 1)


def unpad_sequence(padded_sequences, lengths, batch_first=False):
    rows = padded_sequences if batch_first else padded_sequences.transpose(0, 1)
    return [row[:length] for row, length in zip(rows.unbind(0), lengths.tolist())]


def pack_sequence(sequences, enforce_sorted=True):
    return pack_padded_sequence(pad_sequence(sequences), [part.shape[0] for part in sequences], enforce_sorted=enforce_sorted)


def unpack_sequence(packed_sequences):
    return unpad_sequence(*pad_packed_sequence(packed_sequences, batch_first=True), batch_first=True)


# What one step does: `linear` gives the part of the last output.


def simple_cell(nonlinearity):
    return lambda input, linear, hidden: (getattr(input + linear(hidden), nonlinearity)(),)


def lstm_cell(input, linear, hidden, memory):
    keep_new, keep_old, new, show = (input + linear(hidden)).chunk(4, -1)
    memory = keep_old.sigmoid() * memory + keep_new.sigmoid() * new.tanh()
    return show.sigmoid() * memory.tanh(), memory


def gru_cell(input, linear, hidden):
    old = linear(hidden)
    result = rt._gru_step(input, old, hidden)
    if result is not None:
        return (result,)
    reset, update, new = input.chunk(3, -1)
    old_reset, old_update, old_new = old.chunk(3, -1)
    update = (update + old_update).sigmoid()
    new = (new + (reset + old_reset).sigmoid() * old_new).tanh()
    return (new - update * (new - hidden),)


def one_direction(cell, input, sizes, state, weights, reverse):
    """All steps of one direction. `sizes` says how many sequences each step has, or is None if they are equally long."""
    of_input, of_hidden, input_bias, hidden_bias, projection = weights
    # One product for all steps is faster than one for each.
    steps = F.linear(input, of_input, input_bias)
    steps = steps.unbind(0) if sizes is None else steps.split(sizes)
    outputs = []
    for step in steps[::-1] if reverse else steps:
        count = step.shape[0]
        whole = count == state[0].shape[0]
        now = cell(step, lambda hidden: F.linear(hidden, of_hidden, hidden_bias), *(state if whole else [part[:count] for part in state]))
        if projection is not None:
            now = (F.linear(now[0], projection), *now[1:])
        outputs.append(now[0])
        state = now if whole else [rt.cat([new, old[count:]]) for new, old in zip(now, state)]
    outputs = outputs[::-1] if reverse else outputs
    return rt.stack(outputs) if sizes is None else rt.cat(outputs), state


def recurrent(cell, input, sizes, states, weights, layers, directions, dropout, training):
    """All layers and directions. `weights` has one list for each of them."""
    finals = []
    for index in range(layers):
        outputs = []
        for direction in range(directions):
            place = index * directions + direction
            output, final = one_direction(cell, input, sizes, [state[place] for state in states], weights[place], direction == 1)
            outputs.append(output)
            finals.append(final)
        input = rt.cat(outputs, -1) if directions > 1 else outputs[0]
        if dropout and index + 1 < layers:
            input = F.dropout(input, dropout, training)
    return input, [rt.stack(parts) for parts in zip(*finals)]


# How many parts the weights have, how many tensors are remembered, and the function for one step.
MODES = {"LSTM": (4, 2, lstm_cell), "GRU": (3, 1, gru_cell), "RNN_TANH": (1, 1, simple_cell("tanh")), "RNN_RELU": (1, 1, simple_cell("relu"))}


class RNNBase(Module):
    """Runs over a sequence step by step. `gates` is how many parts the weights have, `states` how many tensors it remembers."""

    def __init__(
        self, mode, input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, proj_size=0,
        device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        if not 0 <= dropout <= 1:
            raise ValueError("dropout should be a number in range [0, 1] representing the probability of an element being zeroed")
        if hidden_size <= 0 or num_layers <= 0:
            raise ValueError(f"hidden_size and num_layers must be greater than zero, got {hidden_size} and {num_layers}")
        if mode not in MODES:
            raise ValueError("Unrecognized RNN mode: " + mode)
        self.mode, (self.gates, self.states, _) = mode, MODES[mode]
        if proj_size and mode != "LSTM":
            raise ValueError("proj_size argument is only supported for LSTM, not RNN or GRU")
        if not 0 <= proj_size < hidden_size:
            raise ValueError("proj_size should be a positive integer or zero to disable projections, and smaller than hidden_size")
        self.input_size, self.hidden_size, self.num_layers, self.bias = input_size, hidden_size, num_layers, bias
        self.batch_first, self.dropout, self.bidirectional, self.proj_size = batch_first, dropout, bidirectional, proj_size
        shown = proj_size or hidden_size
        for index in range(num_layers):
            for ending in self.directions():
                inputs = input_size if index == 0 else shown * len(self.directions())
                rows = self.gates * hidden_size
                sizes = {"weight_ih": (rows, inputs), "weight_hh": (rows, shown)}
                sizes.update({"bias_ih": (rows,), "bias_hh": (rows,)} if bias else {})
                sizes.update({"weight_hr": (proj_size, hidden_size)} if proj_size else {})
                for name, size in sizes.items():
                    setattr(self, f"{name}_l{index}{ending}", nn.Parameter(rt.zeros(size, dtype=dtype or rt.get_default_dtype())))
        self.reset_parameters()

    def directions(self):
        return ("", "_reverse") if self.bidirectional else ("",)

    @property
    def all_weights(self):
        names = ["weight_ih", "weight_hh"] + ["bias_ih", "bias_hh"] * bool(self.bias) + ["weight_hr"] * bool(self.proj_size)
        return [[getattr(self, f"{name}_l{index}{ending}") for name in names] for index in range(self.num_layers) for ending in self.directions()]

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.hidden_size) if self.hidden_size else 0
        for parameter in self.parameters():
            parameter.data.uniform_(-bound, bound)

    def cell(self):
        return MODES[self.mode][2]

    def flatten_parameters(self):
        """Only for the memory of GPUs."""

    def forward(self, input, hx=None):
        packed, sizes, single = isinstance(input, PackedSequence), None, False
        if packed:
            input, sizes, order, back = input
            batch, sizes = int(sizes[0]), sizes.tolist()
        if input.ndim not in ((2,) if packed else (2, 3)) or input.shape[-1] != self.input_size:
            raise RuntimeError(f"input must be 2-D or 3-D with input.size(-1) equal to input_size {self.input_size}, got {list(input.shape)}")
        if not packed:
            single = input.ndim == 2
            input = input.unsqueeze(1) if single else input.transpose(0, 1) if self.batch_first else input
            batch, order = input.shape[1], None
            if not input.shape[0]:
                raise RuntimeError("Expected sequence length to be larger than 0 in RNN")
        count = self.num_layers * len(self.directions())
        states = [hx] if isinstance(hx, Tensor) else [] if hx is None else list(hx)
        states = [state.unsqueeze(1) for state in states] if single else states
        wanted = [(count, batch, size) for size in (self.proj_size or self.hidden_size, self.hidden_size)[: self.states]]
        for state, shape in zip(states, wanted):
            if tuple(state.shape) != shape:
                raise RuntimeError(f"Expected hidden size {shape}, got {list(state.shape)}")
        if order is not None:
            states = [state.index_select(1, order) for state in states]
        states = states or [rt.zeros(shape, dtype=input.dtype) for shape in wanted]
        weights = [listed_weights(part, self.bias, self.proj_size) for part in self.all_weights]
        input, finals = recurrent(
            self.cell(), input, sizes, states, weights, self.num_layers, len(self.directions()), self.dropout, self.training
        )
        if packed:
            input = PackedSequence(input, rt.tensor(sizes), order, back)
            finals = finals if order is None else [final.index_select(1, back) for final in finals]
        elif single:
            input, finals = input.squeeze(1), [final.squeeze(1) for final in finals]
        elif self.batch_first:
            input = input.transpose(0, 1)
        return input, tuple(finals) if self.states > 1 else finals[0]

    def extra_repr(self):
        text = f"{self.input_size}, {self.hidden_size}"
        usual = (("proj_size", 0), ("num_layers", 1), ("bias", True), ("batch_first", False), ("dropout", 0), ("bidirectional", False))
        for name, value in usual:
            if getattr(self, name) != value:
                text += f", {name}={getattr(self, name)}"
        return text


def listed_weights(part, bias, projected):
    """The weights for the input and the last output, their biases or None, and the projection or None."""
    part = list(part)
    projection = part.pop() if projected else None
    return [*part, *([] if bias else [None, None]), projection]


class RNN(RNNBase):
    def __init__(self, input_size, hidden_size, num_layers=1, nonlinearity="tanh", *args, **options):
        if nonlinearity not in ("tanh", "relu"):
            raise ValueError(f"Unknown nonlinearity '{nonlinearity}'. Select from 'tanh' or 'relu'.")
        super().__init__(f"RNN_{nonlinearity.upper()}", input_size, hidden_size, num_layers, *args, **options)
        self.nonlinearity = nonlinearity


class LSTM(RNNBase):
    def __init__(self, *args, **options):
        super().__init__("LSTM", *args, **options)


class GRU(RNNBase):
    def __init__(self, *args, **options):
        super().__init__("GRU", *args, **options)


class RNNCellBase(Module):
    """One step of a recurrent layer."""

    gates, states = 1, 1

    def __init__(self, input_size, hidden_size, bias=True, num_chunks=None, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        self.input_size, self.hidden_size, self.bias = input_size, hidden_size, bias
        rows = (num_chunks or self.gates) * hidden_size
        for name, size in (("weight_ih", (rows, input_size)), ("weight_hh", (rows, hidden_size)), ("bias_ih", (rows,)), ("bias_hh", (rows,))):
            kept = bias or name.startswith("weight")
            self.register_parameter(name, nn.Parameter(rt.zeros(size, dtype=dtype or rt.get_default_dtype())) if kept else None)
        self.reset_parameters()

    reset_parameters = RNNBase.reset_parameters

    def forward(self, input, hx=None):
        if input.ndim not in (1, 2):
            raise ValueError(f"{type(self).__name__}: Expected input to be 1D or 2D, got {input.ndim}D instead")
        if input.shape[-1] != self.input_size:
            raise RuntimeError(f"input has inconsistent input_size: got {input.shape[-1]} expected {self.input_size}")
        shape = (*input.shape[:-1], self.hidden_size)
        states = [hx] if isinstance(hx, Tensor) else [rt.zeros(shape, dtype=input.dtype)] * self.states if hx is None else list(hx)
        for index, state in enumerate(states):
            if state.ndim not in (1, 2):
                raise ValueError(f"Expected {'hidden' if self.states == 1 else f'hx[{index}]'} to be 1D or 2D, got {state.ndim}D instead")
        if any(tuple(state.shape) != shape for state in states):
            raise RuntimeError(f"Expected hidden size {shape}, got {[list(state.shape) for state in states]}")
        result = single_step(self.cell(), input, states, self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh)
        return result if self.states > 1 else result[0]

    def extra_repr(self):
        text = f"{self.input_size}, {self.hidden_size}" + ("" if self.bias else ", bias=False")
        nonlinearity = getattr(self, "nonlinearity", "tanh")
        return text if nonlinearity == "tanh" else f"{text}, nonlinearity={nonlinearity}"


def single_step(cell, input, states, w_ih, w_hh, b_ih=None, b_hh=None):
    return cell(F.linear(input, w_ih, b_ih), lambda hidden: F.linear(hidden, w_hh, b_hh), *states)


class RNNCell(RNNCellBase):
    def __init__(self, input_size, hidden_size, bias=True, nonlinearity="tanh", device=None, dtype=None):
        super().__init__(input_size, hidden_size, bias, device=device, dtype=dtype)
        self.nonlinearity = nonlinearity

    def cell(self):
        if self.nonlinearity not in ("tanh", "relu"):
            raise RuntimeError(f"Unknown nonlinearity: {self.nonlinearity}")
        return simple_cell(self.nonlinearity)


class LSTMCell(RNNCellBase):
    gates, states = 4, 2

    def cell(self):
        return lstm_cell

    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype=None):
        super().__init__(input_size, hidden_size, bias, device=device, dtype=dtype)


class GRUCell(RNNCellBase):
    gates = 3

    def cell(self):
        return gru_cell

    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype=None):
        super().__init__(input_size, hidden_size, bias, device=device, dtype=dtype)


def step_function(cell, pair=False):
    """Such as `rustorch.gru_cell`."""

    def step(input, hx, w_ih, w_hh, b_ih=None, b_hh=None):
        result = single_step(cell, input, hx if pair else [hx], w_ih, w_hh, b_ih, b_hh)
        return result if pair else result[0]

    return step


def layer_function(cell, pair=False):
    """Such as `rustorch.lstm`, for whole sequences or packed ones, where the second argument is `batch_sizes`."""

    def run(input, second, *args):
        packed = isinstance(args[0], (Tensor, tuple, list)) and not isinstance(args[1], bool)
        if packed:
            hx, params, has_biases, num_layers, dropout, train, bidirectional = args
            sizes, batch_first = second.tolist(), False
        else:
            hx, sizes = second, None
            params, has_biases, num_layers, dropout, train, bidirectional, batch_first = args
        directions, params = 2 if bidirectional else 1, list(params)
        each = len(params) // (num_layers * directions)
        projected = each == (5 if has_biases else 3)
        weights = [listed_weights(params[start : start + each], has_biases, projected) for start in range(0, len(params), each)]
        input = input.transpose(0, 1) if batch_first else input
        output, finals = recurrent(cell, input, sizes, list(hx) if pair else [hx], weights, num_layers, directions, dropout, train)
        return (output.transpose(0, 1) if batch_first else output, *finals)

    return run


# Attention


def as_added(mask, dtype):
    """A mask as numbers to add to the scores. True means left out."""
    if mask is None or mask.dtype != "bool":
        return mask
    return rt.zeros(tuple(mask.shape), dtype=dtype).masked_fill(mask, -math.inf)


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if enable_gqa and query.shape[-3] != key.shape[-3]:
        # Several heads of the query share one of the others.
        key, value = (part.repeat_interleave(query.shape[-3] // part.shape[-3], -3) for part in (key, value))
    parts = (query, key, value)
    batch = query.shape[:-2]
    # The Rust function shares whole matrices between the threads, so it is slower for a few large ones.
    if (
        attn_mask is None and not dropout_p and query.ndim > 2 and math.prod(batch) >= 4 and query.is_floating_point()
        and all(part.numel() and part.dtype == query.dtype and part.shape[:-2] == batch for part in parts)
        and query.shape[-1] == key.shape[-1] and key.shape[-2] == value.shape[-2]
    ):
        return rt._attention(*parts, bool(is_causal), scale)
    if is_causal:
        if attn_mask is not None:
            raise RuntimeError("_scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True")
        attn_mask = rt.ones(query.shape[-2], key.shape[-2], dtype="bool").tril()
    scores = query @ key.transpose(-2, -1) * (1 / math.sqrt(query.shape[-1]) if scale is None else scale)
    if attn_mask is not None:
        # Here, True means that the position takes part.
        scores = scores.masked_fill(attn_mask.logical_not(), -math.inf) if attn_mask.dtype == "bool" else scores + attn_mask
    weights = scores.softmax(-1)
    return (F.dropout(weights, dropout_p) if dropout_p else weights) @ value


def with_place(mask, sizes=1):
    """The mask for added keys, which are never left out."""
    return None if mask is None else F.pad(mask, (0, sizes))


def multi_head_attention_forward(
    query, key, value, embed_dim_to_check, num_heads, in_proj_weight, in_proj_bias, bias_k, bias_v, add_zero_attn, dropout_p, out_proj_weight,
    out_proj_bias, training=True, key_padding_mask=None, need_weights=True, attn_mask=None, use_separate_proj_weight=False, q_proj_weight=None,
    k_proj_weight=None, v_proj_weight=None, static_k=None, static_v=None, average_attn_weights=True, is_causal=False,
):
    """`MultiheadAttention` with all weights as arguments. The first dimension is the sequence, the second the batch."""
    if is_causal and attn_mask is None:
        raise RuntimeError("Need attn_mask if specifying the is_causal hint.")
    if query.ndim not in (2, 3) or not query.ndim == key.ndim == value.ndim:
        raise AssertionError(f"query, key and value must all be 2-D or all 3-D, got {query.ndim}-D, {key.ndim}-D and {value.ndim}-D")
    single = query.ndim == 2
    if single:
        query, key, value = (part.unsqueeze(1) for part in (query, key, value))
        key_padding_mask = None if key_padding_mask is None else key_padding_mask.unsqueeze(0)
    query, key, value = (part.transpose(0, 1) for part in (query, key, value))
    batch, length, size = query.shape
    places, width = key.shape[1], size // num_heads
    if size != embed_dim_to_check or width * num_heads != size:
        raise AssertionError(f"was expecting embedding dimension of {embed_dim_to_check}, divisible by {num_heads}, but got {size}")
    if key.shape[0] != batch or key.shape[:2] != value.shape[:2]:
        raise RuntimeError(f"the batches or lengths of query, key and value do not fit: {batch}, {list(key.shape[:2])}, {list(value.shape[:2])}")
    if key_padding_mask is not None and tuple(key_padding_mask.shape) != (batch, places):
        raise AssertionError(f"expecting key_padding_mask shape of {(batch, places)}, but got {list(key_padding_mask.shape)}")
    shapes = (length, places), (batch * num_heads, length, places)
    if attn_mask is not None and tuple(attn_mask.shape) not in shapes:
        raise RuntimeError(f"The shape of attn_mask is {list(attn_mask.shape)}, but should be {shapes[0]} or {shapes[1]}.")
    weights = (q_proj_weight, k_proj_weight, v_proj_weight) if use_separate_proj_weight else in_proj_weight.chunk(3)
    biases = (None,) * 3 if in_proj_bias is None else in_proj_bias.chunk(3)
    query, key, value = (F.linear(part, weight, bias) for part, weight, bias in zip((query, key, value), weights, biases))
    mask, padding = as_added(attn_mask, query.dtype), as_added(key_padding_mask, query.dtype)
    if bias_k is not None:
        key, value = (rt.cat([part, extra.expand(batch, 1, size)], 1) for part, extra in ((key, bias_k), (value, bias_v)))
        mask, padding = with_place(mask), with_place(padding)
    query, key, value = (part.reshape(batch, -1, num_heads, width).transpose(1, 2) for part in (query, key, value))
    if static_k is not None:
        key = static_k.reshape(batch, num_heads, -1, width)
    if static_v is not None:
        value = static_v.reshape(batch, num_heads, -1, width)
    if add_zero_attn:
        key, value = (rt.cat([part, rt.zeros(batch, num_heads, 1, width, dtype=part.dtype)], 2) for part in (key, value))
        mask, padding = with_place(mask), with_place(padding)
    if mask is not None and mask.ndim == 3:
        mask = mask.reshape(batch, num_heads, length, -1)
    if padding is not None:
        padding = padding.reshape(batch, 1, 1, -1)
        mask = padding if mask is None else mask + padding
    scores = query @ key.transpose(-2, -1) / math.sqrt(width)
    shares = (scores if mask is None else scores + mask).softmax(-1)
    shares = F.dropout(shares, dropout_p, training) if dropout_p else shares
    output = F.linear((shares @ value).transpose(1, 2).reshape(batch, length, size), out_proj_weight, out_proj_bias)
    shares = (shares.mean(1) if average_attn_weights else shares) if need_weights else None
    if single:
        return output.squeeze(0), None if shares is None else shares.squeeze(0)
    output = output.transpose(0, 1)
    # A dropout after this drops the same numbers as in PyTorch only for the same order in memory.
    return output.contiguous() if training else output, shares


class NonDynamicallyQuantizableLinear(Linear):
    """The last layer of the attention. PyTorch has a name of its own for it, which programs can see."""


class MultiheadAttention(Module):
    def __init__(
        self, embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False,
        device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError(f"embed_dim and num_heads must be greater than 0, got embed_dim={embed_dim} and num_heads={num_heads} instead")
        if embed_dim % num_heads:
            raise AssertionError("embed_dim must be divisible by num_heads")
        self.embed_dim, self.num_heads, self.dropout, self.batch_first = embed_dim, num_heads, dropout, batch_first
        self.head_dim, self.kdim, self.vdim = embed_dim // num_heads, kdim or embed_dim, vdim or embed_dim
        self._qkv_same_embed_dim, self.add_zero_attn = self.kdim == self.vdim == embed_dim, add_zero_attn
        dtype, same = dtype or rt.get_default_dtype(), self._qkv_same_embed_dim
        shapes = {
            "in_proj_weight": (3 * embed_dim, embed_dim) if same else None, "q_proj_weight": None if same else (embed_dim, embed_dim),
            "k_proj_weight": None if same else (embed_dim, self.kdim), "v_proj_weight": None if same else (embed_dim, self.vdim),
            "in_proj_bias": (3 * embed_dim,) if bias else None,
        }
        for name, shape in shapes.items():
            self.register_parameter(name, None if shape is None else nn.Parameter(rt.zeros(shape, dtype=dtype)))
        self.out_proj = NonDynamicallyQuantizableLinear(embed_dim, embed_dim, bias, dtype=dtype)
        for name in ("bias_k", "bias_v"):
            self.register_parameter(name, nn.Parameter(rt.zeros(1, 1, embed_dim, dtype=dtype)) if add_bias_kv else None)
        self._reset_parameters()

    def _reset_parameters(self):
        for name in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"):
            if getattr(self, name) is not None:
                nn.init.xavier_uniform_(getattr(self, name))
        if self.in_proj_bias is not None:
            nn.init.constant_(self.in_proj_bias, 0)
            nn.init.constant_(self.out_proj.bias, 0)
        for part in (self.bias_k, self.bias_v):
            if part is not None:
                nn.init.xavier_normal_(part)

    def forward(
        self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False,
    ):
        turned = self.batch_first and query.ndim == key.ndim == value.ndim == 3
        parts = [part.transpose(0, 1) for part in (query, key, value)] if turned else (query, key, value)
        output, shares = multi_head_attention_forward(
            *parts, self.embed_dim, self.num_heads, self.in_proj_weight, self.in_proj_bias, self.bias_k, self.bias_v, self.add_zero_attn,
            self.dropout, self.out_proj.weight, self.out_proj.bias, self.training, key_padding_mask, need_weights, attn_mask,
            not self._qkv_same_embed_dim, self.q_proj_weight, self.k_proj_weight, self.v_proj_weight,
            average_attn_weights=average_attn_weights, is_causal=is_causal,
        )
        return output.transpose(0, 1) if turned else output, shares


class TransformerLayer(Module):
    """What the layers of the encoder and the decoder share. `attentions` are the names of their attention layers."""

    attentions = ("self_attn",)

    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", layer_norm_eps=1e-5, batch_first=False, norm_first=False,
        bias=True, device=None, dtype=None,
    ):
        super().__init__()
        # The order decides the starting weights and the order of the parameters.
        for name in self.attentions:
            setattr(self, name, MultiheadAttention(d_model, nhead, dropout, bias, batch_first=batch_first, device=device, dtype=dtype))
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias, device, dtype)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias, device, dtype)
        self.norm_first = norm_first
        places = range(1, len(self.attentions) + 2)
        for place in places:
            setattr(self, f"norm{place}", nn.LayerNorm(d_model, layer_norm_eps, bias=bias, device=device, dtype=dtype))
        for place in places:
            setattr(self, f"dropout{place}", nn.Dropout(dropout))
        if isinstance(activation, str):
            if activation not in ("relu", "gelu"):
                raise RuntimeError(f"activation should be relu/gelu, not {activation}")
            activation = getattr(F, activation)
        self.activation = activation

    def add(self, place, x, change):
        """Adds one change to `x`, with the normalization and the dropout of this place."""
        norm, dropout = getattr(self, f"norm{place}"), getattr(self, f"dropout{place}")
        return x + dropout(change(norm(x))) if self.norm_first else norm(x + dropout(change(x)))

    def feed(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerEncoderLayer(TransformerLayer):
    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        src = self.add(1, src, lambda x: self.self_attn(x, x, x, src_key_padding_mask, False, src_mask, is_causal=is_causal)[0])
        return self.add(2, src, self.feed)


class TransformerDecoderLayer(TransformerLayer):
    attentions = ("self_attn", "multihead_attn")

    def forward(
        self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None, tgt_is_causal=False,
        memory_is_causal=False,
    ):
        tgt = self.add(1, tgt, lambda x: self.self_attn(x, x, x, tgt_key_padding_mask, False, tgt_mask, is_causal=tgt_is_causal)[0])
        tgt = self.add(
            2, tgt, lambda x: self.multihead_attn(x, memory, memory, memory_key_padding_mask, False, memory_mask, is_causal=memory_is_causal)[0]
        )
        return self.add(3, tgt, self.feed)


class TransformerEncoder(Module):
    def __init__(self, encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers, self.norm = num_layers, norm

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        for layer in self.layers:
            src = layer(src, src_mask=mask, src_key_padding_mask=src_key_padding_mask, is_causal=bool(is_causal))
        return src if self.norm is None else self.norm(src)


class TransformerDecoder(Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers, self.norm = num_layers, norm

    def forward(
        self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None, tgt_is_causal=None,
        memory_is_causal=False,
    ):
        for layer in self.layers:
            tgt = layer(
                tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask, tgt_is_causal=bool(tgt_is_causal), memory_is_causal=memory_is_causal,
            )
        return tgt if self.norm is None else self.norm(tgt)


class Transformer(Module):
    def __init__(
        self, d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, activation="relu",
        custom_encoder=None, custom_decoder=None, layer_norm_eps=1e-5, batch_first=False, norm_first=False, bias=True, device=None, dtype=None,
    ):
        super().__init__()

        def stack(whole, layer, count):
            layer = layer(d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first, norm_first, bias, device, dtype)
            return whole(layer, count, nn.LayerNorm(d_model, layer_norm_eps, bias=bias, device=device, dtype=dtype))

        self.encoder = stack(TransformerEncoder, TransformerEncoderLayer, num_encoder_layers) if custom_encoder is None else custom_encoder
        self.decoder = stack(TransformerDecoder, TransformerDecoderLayer, num_decoder_layers) if custom_decoder is None else custom_decoder
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        self.d_model, self.nhead, self.batch_first = d_model, nhead, batch_first

    def forward(
        self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None, src_key_padding_mask=None, tgt_key_padding_mask=None,
        memory_key_padding_mask=None, src_is_causal=None, tgt_is_causal=None, memory_is_causal=False,
    ):
        batch = 0 if self.batch_first else 1
        if src.ndim == 3 and src.shape[batch] != tgt.shape[batch]:
            raise RuntimeError("the batch number of src and tgt must be equal")
        if src.shape[-1] != self.d_model or tgt.shape[-1] != self.d_model:
            raise RuntimeError("the feature number of src and tgt must be equal to d_model")
        memory = self.encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask, is_causal=src_is_causal)
        return self.decoder(
            tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask, tgt_is_causal=tgt_is_causal, memory_is_causal=memory_is_causal,
        )

    @staticmethod
    def generate_square_subsequent_mask(sz, device=None, dtype=None):
        on_cpu(device)
        return full((sz, sz), -math.inf, dtype=dtype or rt.get_default_dtype()).triu(1)


def install():
    for kind in (
        RNNBase, RNN, LSTM, GRU, RNNCellBase, RNNCell, LSTMCell, GRUCell, MultiheadAttention, TransformerEncoderLayer, TransformerDecoderLayer, TransformerEncoder, TransformerDecoder,
        Transformer,
    ):
        kind.__module__ = "rustorch.nn"
        setattr(nn, kind.__name__, kind)
    F.scaled_dot_product_attention, F.multi_head_attention_forward = scaled_dot_product_attention, multi_head_attention_forward
    for name, cell, pair in (("rnn_tanh", simple_cell("tanh"), False), ("rnn_relu", simple_cell("relu"), False), ("lstm", lstm_cell, True), ("gru", gru_cell, False)):
        setattr(rt, name, layer_function(cell, pair))
        setattr(rt, f"{name}_cell", step_function(cell, pair))
    tools = (PackedSequence, invert_permutation, pack_padded_sequence, pad_packed_sequence, pad_sequence, unpad_sequence, pack_sequence, unpack_sequence)
    submodule("nn.utils.rnn", **{tool.__name__: tool for tool in tools})
