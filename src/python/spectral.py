"""`rustorch.fft`, the short-time Fourier transform, and `rustorch.signal.windows`."""

import math
import warnings

import rustorch._native as rt
from rustorch._functions import FUNCTIONS, waves, window_of, with_out
from rustorch._operations import METHODS, TYPES, position
from rustorch._tensors import DTYPES, HALVES, Tensor, as_dtype, finish, floating, submodule


def padded(input, pad, mode="constant"):
    return rt.nn.functional.pad(input, pad, mode)


# Helpers


def prepared(input, name=None):
    """The input as numbers that Rust can transform, or an error if `name` needs real ones."""
    if name and input.is_complex():
        raise RuntimeError(f"{name} expects a real input tensor, but got {TYPES[input.dtype][:-6]}")
    if input.dtype in HALVES:
        raise RuntimeError(f"Unsupported dtype {TYPES[input.dtype][:-6]}")
    return floating(input)


def as_complex(input):
    return input if input.is_complex() else input.to(input.dtype.to_complex())


def scale(norm, count, inverse):
    """The factor for a transform of `count` numbers."""
    if norm not in (None, "backward", "ortho", "forward"):
        raise RuntimeError(f'Invalid normalization mode: "{norm}"')
    if norm == "ortho":
        return 1 / math.sqrt(count)
    return 1 / count if inverse == (norm != "forward") else 1.0


def resized(input, dim, size):
    """The first `size` numbers along `dim`, with zeros after the end."""
    if size < 1:
        raise RuntimeError(f"Invalid number of data points ({size}) specified")
    missing = size - input.shape[dim]
    if missing <= 0:
        return input.narrow(dim, 0, size) if missing else input
    shape = list(input.shape)
    shape[dim] = missing
    return rt.cat([input, rt.zeros(shape, dtype=input.dtype)], dim)


def place(input, dim):
    if not input.ndim:
        raise IndexError(f"Dimension specified as {dim} but tensor has no dimensions")
    return position(dim, input.ndim)


def places(input, s, dim):
    """The dimensions to transform, and the length for each, or None if it stays."""
    if dim is not None:
        dims = [place(input, each) for each in ([dim] if isinstance(dim, int) else dim)]
        if len(set(dims)) < len(dims):
            raise RuntimeError("FFT dims must be unique")
        if s is not None and len(s) != len(dims):
            raise RuntimeError("When given, dim and shape arguments must have the same length")
    elif s is not None:
        if len(s) > input.ndim:
            raise RuntimeError(f"Got shape with {len(s)} values but input tensor only has {input.ndim} dimensions.")
        dims = list(range(input.ndim - len(s), input.ndim))
    else:
        dims = list(range(input.ndim))
    return dims, [None if size == -1 else size for size in s or [-1] * len(dims)]


def transformed(input, dims, sizes, inverse, factor):
    """The transform of complex numbers along all of these dimensions."""
    for dim, size in zip(dims, sizes):
        input = resized(input, dim, input.shape[dim] if size is None else size)
    for dim in dims:
        input, factor = input._fft(dim, inverse, factor), 1.0
    return input


# Transforms along one dimension


def one(name, inverse):
    def compute(input, n=None, dim=-1, norm=None):
        x, dim = as_complex(prepared(input)), place(input, dim)
        size = x.shape[dim] if n is None else n
        return transformed(x, [dim], [size], inverse, scale(norm, max(size, 1), inverse))

    compute.__name__ = name
    return compute


def from_real(name, inverse):
    """The first half of the transform of real numbers."""

    def compute(input, n=None, dim=-1, norm=None):
        x, dim = prepared(input, name), place(input, dim)
        x = resized(x, dim, x.shape[dim] if n is None else n)
        half = x._rfft(dim, scale(norm, x.shape[dim], inverse))
        # The inverse transform of real numbers is the mirror image.
        return half.conj() if inverse else half

    compute.__name__ = name
    return compute


def to_real(name, inverse):
    """The real numbers for the first half of their transform."""

    def compute(input, n=None, dim=-1, norm=None):
        x, dim = as_complex(prepared(input)), place(input, dim)
        size = 2 * (x.shape[dim] - 1) if n is None else n
        if size < 1:
            raise RuntimeError(f"Invalid number of data points ({size}) specified")
        x = resized(x, dim, size // 2 + 1)
        return (x if inverse else x.conj())._irfft(dim, size, scale(norm, size, inverse))

    compute.__name__ = name
    return compute


# Transforms along several dimensions


def several(name, inverse, dims=None):
    def compute(input, s=None, dim=dims, norm=None):
        x = as_complex(prepared(input))
        dim, sizes = places(x, s, dim)
        count = math.prod(x.shape[each] if size is None else size for each, size in zip(dim, sizes))
        return transformed(x, dim, sizes, inverse, scale(norm, max(count, 1), inverse))

    compute.__name__ = name
    return compute


def several_from_real(name, last, others, inverse, dims=None):
    def compute(input, s=None, dim=dims, norm=None):
        dim, sizes = places(input, s, dim)
        if not dim:
            raise RuntimeError(f"{name} must transform at least one axis")
        half = last(prepared(input, name), sizes[-1], dim[-1], norm)
        return others(half, sizes[:-1], dim[:-1], norm) if dim[1:] else half

    compute.__name__ = name
    return compute


def several_to_real(name, last, others, dims=None):
    def compute(input, s=None, dim=dims, norm=None):
        x = as_complex(prepared(input))
        dim, sizes = places(x, s, dim)
        if not dim:
            raise RuntimeError(f"{name} must transform at least one axis")
        # The last dimension first loses what its transform does not need.
        size = 2 * (x.shape[dim[-1]] - 1) if sizes[-1] is None else sizes[-1]
        if 0 < size // 2 + 1 < x.shape[dim[-1]]:
            x = x.narrow(dim[-1], 0, size // 2 + 1)
        return last(others(x, [-1 if each is None else each for each in sizes[:-1]], dim[:-1], norm) if dim[1:] else x, size, dim[-1], norm)

    compute.__name__ = name
    return compute


def frequencies(name, count):
    def compute(n, d=1.0, *, dtype=None, layout=None, device=None, requires_grad=False):
        dtype = as_dtype(dtype) or rt.get_default_dtype()
        if not (DTYPES[dtype].is_floating_point or DTYPES[dtype].is_complex):
            raise RuntimeError(f"{name} requires a floating point or complex dtype")
        steps = rt.arange(count(n), dtype="float64")
        if name == "fftfreq":
            steps = steps - n * (steps >= (n + 1) // 2)  # The second half has the negative ones.
        return finish((steps / (n * d) if n else steps).to(dtype), device, requires_grad)

    compute.__name__ = name
    return with_out(compute)


def shifted(name, distance):
    def compute(input, dim=None):
        dims = range(input.ndim) if dim is None else [dim] if isinstance(dim, int) else dim
        dims = [position(each, input.ndim) for each in dims]
        return input.roll([distance(input.shape[each]) for each in dims], dims) if dims else input

    compute.__name__ = name
    return compute


def transforms():
    fft, ifft = one("fft", False), one("ifft", True)
    fftn, ifftn = several("fftn", False), several("ifftn", True)
    rfft, ihfft = from_real("rfft", False), from_real("ihfft", True)
    irfft, hfft = to_real("irfft", True), to_real("hfft", False)
    found = [fft, ifft, fftn, ifftn, rfft, ihfft, irfft, hfft]
    for ending, dims in (("2", (-2, -1)), ("n", None)):
        if dims:
            found += [several("fft2", False, dims), several("ifft2", True, dims)]
        found += [
            several_from_real(f"rfft{ending}", rfft, fftn, False, dims), several_from_real(f"ihfft{ending}", ihfft, ifftn, True, dims),
            several_to_real(f"irfft{ending}", irfft, ifftn, dims), several_to_real(f"hfft{ending}", hfft, fftn, dims),
        ]
    others = [
        frequencies("fftfreq", lambda n: n), frequencies("rfftfreq", lambda n: n // 2 + 1),
        shifted("fftshift", lambda size: size // 2), shifted("ifftshift", lambda size: (size + 1) // 2),
    ]
    return {function.__name__: function for function in [*map(with_out, found), *others]}


# The short-time Fourier transform


def centered(name, window, win_length, n_fft, dtype):
    """The window with zeros on both sides, so that it is as long as the transform."""
    if not 0 < win_length <= n_fft:
        raise RuntimeError(f"{name}: expected 0 < win_length <= n_fft, but got win_length={win_length} and n_fft={n_fft}")
    if window is None:
        window = rt.ones(win_length, dtype=dtype)
    elif window.ndim != 1 or window.shape[0] != win_length:
        raise RuntimeError(f"{name}: expected a 1D window tensor of size equal to win_length={win_length}, but got window with size {list(window.shape)}")
    left = (n_fft - win_length) // 2
    return padded(window, (left, n_fft - win_length - left)) if win_length < n_fft else window


def stft(
    input, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode="reflect", normalized=False, onesided=None, return_complex=None,
    align_to_window=None,
):
    """The transforms of windows of the signal, `[signals, frequencies, windows]`."""
    hop_length, win_length = n_fft // 4 if hop_length is None else hop_length, n_fft if win_length is None else win_length
    some_complex = input.is_complex() or window is not None and window.is_complex()
    if return_complex is None:
        if not some_complex:
            raise RuntimeError(
                "stft requires the return_complex parameter be given for real inputs, and will further require that return_complex=True in a future PyTorch release."
            )
        return_complex = True
    if center and align_to_window is not None:
        raise RuntimeError("stft align_to_window should only be set when center = false")
    if not (input.is_floating_point() or input.is_complex()):
        raise RuntimeError("stft: expected a tensor of floating point or complex values")
    if input.ndim not in (1, 2):
        raise RuntimeError("stft: expected a 1D or 2D tensor")
    x = prepared(input if input.ndim == 2 else input.unsqueeze(0))
    if center:
        x = padded(x.unsqueeze(0), (n_fft // 2, n_fft // 2), pad_mode).squeeze(0)
    elif align_to_window:
        x = padded(x, ((n_fft - win_length) // 2,) * 2)
    if not 0 < n_fft <= x.shape[1]:
        raise RuntimeError(f"stft: expected 0 < n_fft <= {x.shape[1]}, but got n_fft={n_fft}")
    if hop_length <= 0:
        raise RuntimeError(f"stft: expected hop_length > 0, but got hop_length={hop_length}")
    window = centered("stft", window, win_length, n_fft, x.dtype.to_real())
    onesided = not some_complex if onesided is None else onesided
    if onesided and some_complex:
        raise RuntimeError("Cannot have onesided output if window or input is complex")
    parts, factor = x.unfold(1, n_fft, hop_length) * window, 1 / math.sqrt(n_fft) if normalized else 1.0
    result = (parts._rfft(2, factor) if onesided else as_complex(parts)._fft(2, False, factor)).transpose(1, 2)
    result = result if input.ndim == 2 else result.squeeze(0)
    return result if return_complex else result.view_as_real()


def overlapped(parts, step):
    """The sum of the windows, each `step` after the one before."""
    signals, count, size = parts.shape
    where = (rt.arange(count).unsqueeze(1) * step + rt.arange(size)).reshape(-1)
    return rt.zeros(signals, size + step * (count - 1), dtype=parts.dtype).index_add(1, where, parts.reshape(signals, -1))


def istft(
    input, n_fft, hop_length=None, win_length=None, window=None, center=True, normalized=False, onesided=None, length=None, return_complex=False,
):
    """The signal whose `stft` comes closest to the input."""
    hop_length, win_length = n_fft // 4 if hop_length is None else hop_length, n_fft if win_length is None else win_length
    if not input.is_complex():
        raise RuntimeError("istft requires a complex-valued input tensor matching the output from stft with return_complex=True.")
    if not input.numel():
        raise RuntimeError("istft: input tensor cannot be empty.")
    if input.ndim not in (2, 3):
        raise RuntimeError(f"istft: expected a tensor with 2 or 3 dimensions, but got {input.ndim}")
    x = prepared(input if input.ndim == 3 else input.unsqueeze(0))
    count, windows = x.shape[1:]
    onesided = count != n_fft if onesided is None else onesided
    if count != (n_fft // 2 + 1 if onesided else n_fft):
        raise RuntimeError(
            f"istft: expected the frequency dimension of the input tensor to match {'n_fft / 2 + 1 when onesided=True' if onesided else 'n_fft when onesided=False'}, "
            f"but got {count} for n_fft={n_fft}"
        )
    if not 0 < hop_length <= win_length:
        raise RuntimeError(f"istft: expected 0 < hop_length <= win_length, but got hop_length={hop_length} and win_length={win_length}")
    if return_complex and onesided:
        raise RuntimeError("Cannot have onesided output if window or input is complex")
    if not return_complex and window is not None and window.is_complex():
        raise RuntimeError("Complex windows are incompatible with return_complex=False")
    window = centered("istft", window, win_length, n_fft, x.dtype.to_real())
    x, factor = x.transpose(1, 2), 1 / math.sqrt(n_fft) if normalized else 1 / n_fft
    parts = x._fft(2, True, factor) if return_complex else x.narrow(2, 0, n_fft // 2 + 1)._irfft(2, n_fft, factor)
    sums = overlapped(parts * window, hop_length)
    weights = overlapped(window.square().expand(1, windows, n_fft), hop_length)
    whole, start = sums.shape[1], n_fft // 2 if center else 0
    end = start + length if length is not None else whole - start
    kept = max(min(end, whole) - start, 0)
    sums, weights = sums.narrow(1, start, kept), weights.narrow(1, start, kept)
    if kept and bool(weights.detach().abs().min() < 1e-11):
        raise RuntimeError("istft: window overlap add min: 1, the windows leave parts of the signal out")
    result = sums / weights
    if end > whole:
        warnings.warn("The length of signal is shorter than the length parameter. Result is being padded with zeros in the tail.", stacklevel=2)
        result = padded(result, (0, end - whole))
    return result if input.ndim == 3 else result.squeeze(0)


# Windows


def signal_window(name, formula, check=lambda **settings: None):
    """A window with keyword settings. With `sym=False`, it leaves out the last number, which would repeat the first one."""

    def compute(M, *, sym=True, dtype=None, layout=None, device=None, requires_grad=False, **settings):
        check(sym=sym, **settings)
        dtype = as_dtype(dtype) or rt.get_default_dtype()
        if dtype not in ("float32", "float64"):
            raise ValueError(f"{name} expects float32 or float64 dtypes, got: {dtype!r}")
        if M < 0:
            raise ValueError(f"{name} requires non-negative window length, got M={M}")
        return finish(window_of(lambda places: formula(places, M - bool(sym), **settings), M, not sym, dtype), device, requires_grad)

    compute.__name__ = name
    return compute


def positive(name, title):
    def check(sym, **settings):
        if settings.get(name, 1) <= 0:
            raise ValueError(f"{title} must be positive, got: {settings[name]} instead.")
        if sym and settings.get("center") is not None:
            raise ValueError("Center must be None for symmetric windows")

    return check


def coefficients(sym, a):
    if not hasattr(a, "__iter__"):
        raise TypeError("Coefficients must be a list/tuple")
    if not len(a):
        raise ValueError("Coefficients cannot be empty")


def not_negative(sym, beta=12.0):
    if beta < 0:
        raise ValueError(f"beta must be non-negative, got: {beta} instead.")


def kaiser(places, steps, beta=12.0):
    return FUNCTIONS["i0"](beta * (1 - (2 * places - 1).square()).clamp(min=0).sqrt()) / FUNCTIONS["i0"](rt.tensor(beta, dtype="float64"))


# The formulas get the places from 0 to 1, and the number of steps between them.
WINDOWS = [
    signal_window("bartlett", lambda places, steps: 1 - (2 * places - 1).abs()),
    signal_window("blackman", lambda places, steps: waves(places, 0.42, 0.5, 0.08)),
    signal_window("cosine", lambda places, steps: (math.pi * (places * steps + 0.5) / (steps + 1)).sin()),
    signal_window(
        "exponential", lambda places, steps, center=None, tau=1.0: (-(places * steps - (steps / 2 if center is None else center)).abs() / tau).exp(),
        positive("tau", "Tau"),
    ),
    signal_window("gaussian", lambda places, steps, std=1.0: (-((places - 0.5) * steps / std).square() / 2).exp(), positive("std", "Standard deviation")),
    signal_window("general_cosine", lambda places, steps, a: waves(places, *a), coefficients),
    signal_window("general_hamming", lambda places, steps, alpha=0.54: waves(places, alpha, 1 - alpha)),
    signal_window("hamming", lambda places, steps: waves(places, 0.54, 0.46)),
    signal_window("hann", lambda places, steps: waves(places, 0.5, 0.5)),
    signal_window("kaiser", kaiser, not_negative),
    signal_window("nuttall", lambda places, steps: waves(places, 0.3635819, 0.4891775, 0.1365995, 0.0106411)),
]


def install():
    submodule("fft", **transforms())
    submodule("signal")
    submodule("signal.windows", **{function.__name__: function for function in WINDOWS})
    rt.stft, rt.istft, Tensor.stft, Tensor.istft = stft, istft, stft, istft
