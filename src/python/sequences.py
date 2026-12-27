"""Recurrent layers and attention, with the parameters and results of PyTorch."""

import copy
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
        if query.ndim not in (2, 3) or not query.ndim == key.ndim == value.ndim:
            raise AssertionError(f"query, key and value must all be 2-D or all 3-D, got {query.ndim}-D, {key.ndim}-D and {value.ndim}-D")
        single = query.ndim == 2
        if single:
            query, key, value = (part.unsqueeze(0) for part in (query, key, value))
            key_padding_mask = None if key_padding_mask is None else key_padding_mask.unsqueeze(0)
        elif not self.batch_first:
            query, key, value = (part.transpose(0, 1) for part in (query, key, value))
        batch, length, _ = query.shape
        places = key.shape[1]
        if key.shape[0] != batch or key.shape[:2] != value.shape[:2]:
            raise RuntimeError(f"the batches or lengths of query, key and value do not fit: {batch}, {list(key.shape[:2])}, {list(value.shape[:2])}")
        if key_padding_mask is not None and tuple(key_padding_mask.shape) != (batch, places):
            raise AssertionError(f"expecting key_padding_mask shape of {(batch, places)}, but got {list(key_padding_mask.shape)}")
        shapes = (length, places), (batch * self.num_heads, length, places)
        if attn_mask is not None and tuple(attn_mask.shape) not in shapes:
            raise RuntimeError(f"The shape of attn_mask is {list(attn_mask.shape)}, but should be {shapes[0]} or {shapes[1]}.")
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
        return full((sz, sz), -math.inf, dtype=dtype or "float32").triu(1)


def install():
    for kind in (
        RNNBase, RNN, LSTM, GRU, MultiheadAttention, TransformerEncoderLayer, TransformerDecoderLayer, TransformerEncoder, TransformerDecoder,
        Transformer,
    ):
        kind.__module__ = "rustorch.nn"
        setattr(nn, kind.__name__, kind)
    F.scaled_dot_product_attention = scaled_dot_product_attention
