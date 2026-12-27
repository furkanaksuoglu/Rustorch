"""Recurrent layers and attention, with the parameters and results of PyTorch."""

import math

import rustorch._native as rt
from rustorch._layers import Module, not_supported, on_cpu
from rustorch._tensors import Tensor, full

nn = rt.nn
F = nn.functional


class RNNBase(Module):
    """Runs over a sequence step by step. `gates` is how many parts the weights have."""

    gates = 1

    def __init__(
        self, input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False, proj_size=0,
        device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        not_supported(type(self).__name__, proj_size=(proj_size, 0))
        self.input_size, self.hidden_size, self.num_layers, self.bias = input_size, hidden_size, num_layers, bias
        self.batch_first, self.dropout, self.bidirectional = batch_first, dropout, bidirectional
        for index in range(num_layers):
            for ending in self.directions():
                inputs = input_size if index == 0 else hidden_size * len(self.directions())
                sizes = {"weight_ih": (inputs,), "weight_hh": (hidden_size,)}
                sizes.update({"bias_ih": (), "bias_hh": ()} if bias else {})
                for name, size in sizes.items():
                    values = rt.zeros(self.gates * hidden_size, *size, dtype=dtype or "float32")
                    setattr(self, f"{name}_l{index}{ending}", nn.Parameter(values))
        self.reset_parameters()

    def directions(self):
        return ("", "_reverse") if self.bidirectional else ("",)

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.hidden_size) if self.hidden_size else 0
        for parameter in self.parameters():
            parameter.data.uniform_(-bound, bound)

    def flatten_parameters(self):
        """Only for the memory of GPUs."""

    def forward(self, input, hx=None):
        if not isinstance(input, Tensor):
            raise NotImplementedError("packed sequences are not supported")
        if input.ndim not in (2, 3) or input.shape[-1] != self.input_size:
            raise RuntimeError(f"input must be 2-D or 3-D with input.size(-1) equal to input_size {self.input_size}, got {list(input.shape)}")
        single = input.ndim == 2
        if single:
            input = input.unsqueeze(1)
        elif self.batch_first:
            input = input.transpose(0, 1)
        count = self.num_layers * len(self.directions())
        states = [hx] if isinstance(hx, Tensor) else [] if hx is None else list(hx)
        states = [state.unsqueeze(1) for state in states] if single else states
        wanted = (count, input.shape[1], self.hidden_size)
        for state in states:
            if tuple(state.shape) != wanted:
                raise RuntimeError(f"Expected hidden size {wanted}, got {list(state.shape)}")
        states = states or [rt.zeros(wanted, dtype=input.dtype) for _ in range(self.states)]
        finals = []
        for index in range(self.num_layers):
            outputs = []
            for direction, ending in enumerate(self.directions()):
                place = index * len(self.directions()) + direction
                output, final = self.run(input, [state[place] for state in states], f"_l{index}{ending}")
                outputs.append(rt.stack(output[::-1] if ending else output))
                finals.append(final)
            input = rt.cat(outputs, -1) if len(outputs) > 1 else outputs[0]
            if self.dropout and index + 1 < self.num_layers:
                input = F.dropout(input, self.dropout, self.training)
        finals = [rt.stack(parts) for parts in zip(*finals)]
        if single:
            input, finals = input.squeeze(1), [final.squeeze(1) for final in finals]
        elif self.batch_first:
            input = input.transpose(0, 1)
        return input, tuple(finals) if self.states > 1 else finals[0]

    states = 1

    def run(self, input, state, ending):
        of_input, of_hidden = getattr(self, f"weight_ih{ending}"), getattr(self, f"weight_hh{ending}")
        biases = [getattr(self, f"{name}{ending}") if self.bias else None for name in ("bias_ih", "bias_hh")]
        outputs = []
        # One product for all steps is faster than one for each.
        steps = F.linear(input, of_input, biases[0]).unbind(0)
        for step in steps[::-1] if ending.endswith("_reverse") else steps:
            state = self.cell(step, lambda hidden: F.linear(hidden, of_hidden, biases[1]), *state)
            outputs.append(state[0])
        return outputs, state

    def extra_repr(self):
        text = f"{self.input_size}, {self.hidden_size}"
        for name, usual in (("num_layers", 1), ("bias", True), ("batch_first", False), ("dropout", 0), ("bidirectional", False)):
            if getattr(self, name) != usual:
                text += f", {name}={getattr(self, name)}"
        return text


class RNN(RNNBase):
    def __init__(self, input_size, hidden_size, num_layers=1, nonlinearity="tanh", *args, **options):
        if nonlinearity not in ("tanh", "relu"):
            raise ValueError(f"Unknown nonlinearity '{nonlinearity}'. Select from 'tanh' or 'relu'.")
        super().__init__(input_size, hidden_size, num_layers, *args, **options)
        self.nonlinearity = nonlinearity

    def cell(self, input, linear, hidden):
        return (getattr(input + linear(hidden), self.nonlinearity)(),)


class LSTM(RNNBase):
    gates, states = 4, 2

    def cell(self, input, linear, hidden, memory):
        keep_new, keep_old, new, show = (input + linear(hidden)).chunk(4, -1)
        memory = keep_old.sigmoid() * memory + keep_new.sigmoid() * new.tanh()
        return show.sigmoid() * memory.tanh(), memory


class GRU(RNNBase):
    gates = 3

    def cell(self, input, linear, hidden):
        reset, update, new = input.chunk(3, -1)
        old_reset, old_update, old_new = linear(hidden).chunk(3, -1)
        update = (update + old_update).sigmoid()
        new = (new + (reset + old_reset).sigmoid() * old_new).tanh()
        return (new - update * (new - hidden),)


# Attention


def as_added(mask, dtype):
    """A mask as numbers to add to the scores. True means left out."""
    if mask is None or mask.dtype != "bool":
        return mask
    return rt.zeros(tuple(mask.shape), dtype=dtype).masked_fill(mask, -math.inf)


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    not_supported("scaled_dot_product_attention", enable_gqa=(enable_gqa, False))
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


class MultiheadAttention(Module):
    def __init__(
        self, embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False,
        device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        not_supported("MultiheadAttention", add_bias_kv=(add_bias_kv, False), add_zero_attn=(add_zero_attn, False))
        if embed_dim <= 0 or num_heads <= 0 or embed_dim % num_heads:
            raise AssertionError("embed_dim must be divisible by num_heads")
        self.embed_dim, self.num_heads, self.dropout, self.batch_first = embed_dim, num_heads, dropout, batch_first
        self.head_dim, self.kdim, self.vdim = embed_dim // num_heads, kdim or embed_dim, vdim or embed_dim
        not_supported("MultiheadAttention", kdim=(self.kdim, embed_dim), vdim=(self.vdim, embed_dim))
        dtype = dtype or "float32"
        self.in_proj_weight = nn.Parameter(rt.zeros(3 * embed_dim, embed_dim, dtype=dtype))
        if bias:
            self.in_proj_bias = nn.Parameter(rt.zeros(3 * embed_dim, dtype=dtype))
        else:
            self.register_parameter("in_proj_bias", None)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias, dtype=dtype)
        nn.init.xavier_uniform_(self.in_proj_weight)
        if bias:
            nn.init.constant_(self.out_proj.bias, 0)

    def forward(
        self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False,
    ):
        if is_causal and attn_mask is None:
            raise RuntimeError("Need attn_mask if specifying the is_causal hint.")
        single = query.ndim == 2
        if single:
            query, key, value = (part.unsqueeze(0) for part in (query, key, value))
            key_padding_mask = None if key_padding_mask is None else key_padding_mask.unsqueeze(0)
        elif not self.batch_first:
            query, key, value = (part.transpose(0, 1) for part in (query, key, value))
        batch, length, _ = query.shape
        weights = self.in_proj_weight.chunk(3)
        biases = (None,) * 3 if self.in_proj_bias is None else self.in_proj_bias.chunk(3)
        parts = [
            F.linear(part, weight, bias).reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
            for part, weight, bias in zip((query, key, value), weights, biases)
        ]
        mask = as_added(attn_mask, query.dtype)
        if mask is not None and mask.ndim == 3:
            mask = mask.reshape(batch, self.num_heads, length, -1)
        padding = as_added(key_padding_mask, query.dtype)
        if padding is not None:
            padding = padding.reshape(batch, 1, 1, -1)
            mask = padding if mask is None else mask + padding
        scores = parts[0] @ parts[1].transpose(-2, -1) / math.sqrt(self.head_dim)
        shares = (scores if mask is None else scores + mask).softmax(-1)
        shares = F.dropout(shares, self.dropout, self.training) if self.dropout else shares
        output = self.out_proj((shares @ parts[2]).transpose(1, 2).reshape(batch, length, self.embed_dim))
        shares = (shares.mean(1) if average_attn_weights else shares) if need_weights else None
        if single:
            return output.squeeze(0), None if shares is None else shares.squeeze(0)
        return output if self.batch_first else output.transpose(0, 1), shares


class TransformerEncoderLayer(Module):
    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", layer_norm_eps=1e-5, batch_first=False, norm_first=False,
        bias=True, device=None, dtype=None,
    ):
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout, bias, batch_first=batch_first, device=device, dtype=dtype)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias, device, dtype)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias, device, dtype)
        self.norm_first = norm_first
        self.norm1, self.norm2 = (nn.LayerNorm(d_model, layer_norm_eps, bias=bias, device=device, dtype=dtype) for _ in range(2))
        self.dropout1, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)
        if isinstance(activation, str):
            if activation not in ("relu", "gelu"):
                raise RuntimeError(f"activation should be relu/gelu, not {activation}")
            activation = getattr(F, activation)
        self.activation = activation

    def attend(self, x, mask, padding):
        return self.dropout1(self.self_attn(x, x, x, padding, False, mask)[0])

    def feed(self, x):
        return self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        if self.norm_first:
            src = src + self.attend(self.norm1(src), src_mask, src_key_padding_mask)
            return src + self.feed(self.norm2(src))
        src = self.norm1(src + self.attend(src, src_mask, src_key_padding_mask))
        return self.norm2(src + self.feed(src))


class TransformerEncoder(Module):
    def __init__(self, encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True):
        super().__init__()
        import copy

        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers, self.norm = num_layers, norm

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        if is_causal and mask is None:
            raise RuntimeError("Need attn_mask if specifying the is_causal hint.")
        for layer in self.layers:
            src = layer(src, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        return src if self.norm is None else self.norm(src)


def square_mask(size, device=None, dtype=None):
    return full((size, size), -math.inf, dtype=dtype or "float32").triu(1)


def install():
    for kind in (RNNBase, RNN, LSTM, GRU, MultiheadAttention, TransformerEncoderLayer, TransformerEncoder):
        kind.__module__ = "rustorch.nn"
        setattr(nn, kind.__name__, kind)
    F.scaled_dot_product_attention = scaled_dot_product_attention
    nn.Transformer = type("Transformer", (), {"generate_square_subsequent_mask": staticmethod(square_mask), "__init__": no_transformer})


def no_transformer(self, *args, **options):
    raise NotImplementedError("nn.Transformer is not supported, only TransformerEncoder and TransformerEncoderLayer")
