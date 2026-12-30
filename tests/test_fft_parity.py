"""`rustorch.fft`, `stft` and the windows, compared with PyTorch: results, dtypes, gradients and errors."""

import inspect

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
RANDOM = numpy.random.default_rng(0)
# Powers of 2, products of small numbers, prime numbers, and numbers with a large prime factor.
LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 15, 16, 17, 30, 31, 34, 49, 60, 64, 97, 121, 128, 169, 210, 262, 625, 1009, 1024, 1701, 2310, 4096, 10007)
TOLERANCES = {"complex128": 1e-11, "float64": 1e-11, "complex64": 3e-5, "float32": 3e-5}


def close(want, found, tolerance):
    assert want.shape == found.shape and str(want.dtype).removeprefix("torch.") == str(found.dtype)
    want, found = want.detach().resolve_conj().numpy(), found.detach().numpy()
    numpy.testing.assert_allclose(found, want, rtol=0, atol=tolerance * max(1.0, abs(want).max(initial=0)))


def inputs(array, dtype, **options):
    array = array if dtype.startswith("complex") else array.real
    return [lib.tensor(array, dtype=getattr(lib, dtype), **options) for lib in LIBRARIES]


def values(*shape):
    return RANDOM.normal(size=shape) + 1j * RANDOM.normal(size=shape)


@pytest.mark.parametrize("length", LENGTHS)
def test_all_kinds_of_lengths(length):
    for shape in ((length,), (3, length)):
        array = values(*shape)
        for dtype, tolerance in TOLERANCES.items():
            x, y = inputs(array, dtype)
            for name in ("fft", "ifft", "hfft", "irfft") + (() if x.is_complex() else ("rfft", "ihfft")):
                options = {"n": length} if name in ("hfft", "irfft") else {}
                if shape == (length,) or name in ("fft", "irfft", "rfft"):
                    close(getattr(torch.fft, name)(x, **options), getattr(rustorch.fft, name)(y, **options), tolerance)


def test_other_dimensions():
    array = values(6, 5, 40, 3)
    for dtype in ("complex128", "float32"):
        x, y = inputs(array, dtype)
        for dim in (0, 1, 2, -1):
            for norm in (None, "backward", "ortho", "forward"):
                for n in (None, 4, 9):
                    for name in ("fft", "ifft", "irfft", "hfft"):
                        if name in ("fft", "ifft") or n:
                            close(*(getattr(lib.fft, name)(z, n, dim, norm) for lib, z in zip(LIBRARIES, (x, y))), TOLERANCES[dtype])
        # Not contiguous.
        close(torch.fft.fft(x.transpose(0, 2)[::2], dim=1), rustorch.fft.fft(y.transpose(0, 2)[::2], dim=1), TOLERANCES[dtype])


SEVERAL = [
    ("fft2", {}), ("ifft2", {"norm": "ortho"}), ("fftn", {}), ("fftn", {"s": (4, 7)}), ("ifftn", {"dim": (0, 2)}), ("fftn", {"s": (3, -1), "dim": (0, 1)}),
    ("irfft2", {}), ("irfftn", {"s": (5, 6)}), ("hfft2", {}), ("hfftn", {"s": (4, 5), "norm": "ortho"}), ("fftshift", {}), ("ifftshift", {"dim": 1}),
    ("rfft2", {}), ("rfftn", {}), ("rfftn", {"s": (4, 8), "dim": (2, 0), "norm": "forward"}), ("ihfft2", {}), ("ihfftn", {"dim": (0, 1)}),
]


@pytest.mark.parametrize("name, options", SEVERAL)
def test_several_dimensions(name, options):
    array = values(5, 4, 6)
    for dtype in ("float32", "float64") if name.startswith(("rfft", "ihfft")) else TOLERANCES:
        x, y = inputs(array, dtype, requires_grad=True)
        wanted, found = getattr(torch.fft, name)(x, **options), getattr(rustorch.fft, name)(y, **options)
        close(wanted, found, TOLERANCES[dtype])
        weight = numpy.cos(numpy.arange(wanted.numel())).reshape(tuple(wanted.shape))
        for lib, z, result in ((torch, x, wanted), (rustorch, y, found)):
            (result.abs() ** 2 * lib.tensor(weight).to(z.real.dtype)).sum().backward()
        close(x.grad, y.grad, 20 * TOLERANCES[dtype])


def test_frequencies_and_whole_numbers():
    for lib in LIBRARIES:
        assert lib.fft.fftfreq(5, 0.5).tolist() == pytest.approx([0, 0.4, 0.8, -0.8, -0.4]) and lib.fft.rfftfreq(4).tolist() == [0, 0.25, 0.5]
        assert lib.fft.fft(lib.tensor([1, 2, 3, 4])).tolist() == [10, -2 + 2j, -2, -2 - 2j] and lib.fft.fft(lib.tensor([True, False])).dtype == lib.complex64
        assert lib.fft.fft(lib.ones(2, dtype=lib.float64), out=lib.zeros(2, dtype=lib.complex128)).tolist() == [2, 0]


ERRORS = {
    "lib.fft.fft(lib.zeros(0))": "Invalid number of data points", "lib.fft.fft(lib.ones(3), n=0)": "Invalid number of data points",
    "lib.fft.fft(lib.ones(3), norm='x')": "(?i)invalid norm", "lib.fft.fft(lib.ones(3), dim=1)": "(?i)out of range|out of bounds",
    "lib.fft.rfft(lib.ones(3) * 1j)": "expects a real input", "lib.fft.fftn(lib.ones(3, 3), dim=(0, 0))": "unique",
    "lib.fft.fftn(lib.ones(3, 3), s=(1, 1), dim=(0,))": "same length", "lib.stft(lib.ones(4), 8, center=False, return_complex=True)": "(?i)n_fft",
    "lib.istft(lib.ones(3, 3), 4)": "complex",
}


@pytest.mark.parametrize("text", ERRORS)
def test_errors(text):
    for lib in LIBRARIES:
        with pytest.raises((RuntimeError, ValueError, IndexError), match=ERRORS[text]):
            eval(text, {"lib": lib})


@pytest.mark.filterwarnings("ignore")
def test_stft():
    signal = values(2, 200)
    for dtype in ("float64", "complex128", "float32"):
        for options in ({}, {"hop_length": 5, "win_length": 12, "normalized": True}, {"center": False}, {"pad_mode": "constant", "onesided": False}):
            x, y = inputs(signal, dtype, requires_grad=True)
            results = []
            for lib, z in ((torch, x), (rustorch, y)):
                window = lib.hann_window(options.get("win_length", 16), dtype=z.real.dtype) + 0.1
                spectrum = lib.stft(z, 16, window=window, return_complex=True, **options)
                back = {key: value for key, value in options.items() if key != "pad_mode"}
                signals = lib.istft(spectrum, 16, window=window, **{**back, **({"return_complex": True, "onesided": False} if z.is_complex() else {})})
                (spectrum.abs() ** 2).sum().backward()
                results.append((spectrum, signals, z.grad))
            for want, found in zip(*results):
                close(want, found, 10 * TOLERANCES[dtype])


WINDOWS = {name: () for name in ("bartlett", "blackman", "cosine", "hamming", "hann", "nuttall")} | {"exponential": (), "gaussian": (), "kaiser": (), "general_cosine": ([0.5, 0.3, 0.2],), "general_hamming": ()}


@pytest.mark.parametrize("name", WINDOWS)
def test_windows(name):
    for length in (0, 1, 2, 7, 16):
        for sym in (True, False):
            options = {"a": WINDOWS[name][0]} if WINDOWS[name] else {}
            want, found = (getattr(lib.signal.windows, name)(length, sym=sym, dtype=lib.float64, **options) for lib in LIBRARIES)
            close(want, found, 1e-14)
    assert set(torch.signal.windows.__all__) == set(WINDOWS) and all(hasattr(rustorch.fft, name) for name in torch.fft.__all__ if name != "Tensor")
    for lib in LIBRARIES:
        with pytest.raises(ValueError, match="non-negative"):
            getattr(lib.signal.windows, name)(-1, **options)
        assert "sym" in inspect.signature(getattr(lib.signal.windows, name)).parameters
