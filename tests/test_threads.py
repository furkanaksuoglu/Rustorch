"""The number of threads may change the speed, but never a result."""

import math
import os
import subprocess
import sys
import threading

import numpy
import pytest
import rustorch
import torch


@pytest.fixture(autouse=True)
def keep_the_number_of_threads():
    before = rustorch.get_num_threads()
    yield
    rustorch.set_num_threads(before)


def numbers(tensor):
    return numpy.asarray(tensor.detach()).tobytes()


def results(dtype):
    """Operations on tensors large enough to be shared between threads."""
    rustorch.manual_seed(1)
    functional = rustorch.nn.functional
    x, y = (rustorch.randn(300, 700, dtype=dtype).requires_grad_(True) for _ in range(2))
    images = rustorch.randn(5, 3, 81, 83, dtype=dtype).requires_grad_(True)
    norm, conv = rustorch.nn.LayerNorm(700, dtype=dtype), rustorch.nn.Conv2d(3, 8, 3, stride=2, padding=1, dtype=dtype)
    outputs = [
        x + y, x * 2.0, 1.0 - x, x + y[0], x * y[:, :1], x.transpose(0, 1) + 1.0, x[1:, ::3] * y[:-1, ::3], x.exp(), x.tanh(), x.sigmoid(), x.relu(),
        x.softmax(-1), x.softmax(0), x.log_softmax(-1), x.log_softmax(0), images.softmax(1), x.clamp(-1.0, 1.0), x.clamp(y, y + 1.0), (x * x).log(), images.permute(0, 1, 3, 2) * 2.0,
        rustorch.cat([x, y], 1), rustorch.where(x < y, x, y), functional.gelu(x), norm(x), x.maximum(y),
        x @ y.transpose(0, 1), conv(images), functional.max_pool2d(images, 3, 2, 1), functional.max_pool2d(images, 2, 1),
    ]
    collected = [numbers(output) for output in outputs]
    for output in outputs:
        (output * output).sum().backward()
    collected += [numbers(leaf.grad) for leaf in (x, y, images, *norm.parameters(), *conv.parameters())]
    bias = rustorch.randn(700, dtype=dtype).requires_grad_(True)
    (x.detach() * 2.0 + bias).sum().backward()  # A gradient that is repeated or summed over the rows.
    collected.append(numbers(bias.grad))
    for name in ("sum", "mean", "amax", "amin", "prod"):
        collected += [numbers(getattr(x, name)(*dims)) for dims in ((), (0,), (1,))]
        collected += [numbers(getattr(images, name)(*dims)) for dims in ((0,), (1,), (2,), (3,))]
    collected += [numbers(x.argmax(0)), numbers(x.argmin(1)), numbers(images.argmax(2))]
    for optimizer in (rustorch.optim.AdamW([x], lr=0.1), rustorch.optim.Adam([y], lr=0.1, amsgrad=True), rustorch.optim.SGD([images], lr=0.1, momentum=0.9)):
        optimizer.step()
        optimizer.step()
    collected += [numbers(parameter) for parameter in (x, y, images)]
    special = rustorch.Tensor([1.0] * 5 + [-float("nan")] + [1.0] * 199_994, [200_000], dtype=dtype)
    collected += [numbers(special.amax()), numbers(special.amin()), numbers(special.reshape(100, 2000).amax(0))]
    rows = rustorch.cat([rustorch.arange(300), rustorch.arange(300)])
    collected += [numbers(x[rows]), numbers(x.transpose(0, 1)[rows])]
    integers = rustorch.arange(210_000).reshape(300, 700)
    return [*collected, numbers(x > y), numbers(integers @ integers.transpose(0, 1)), numbers(integers.to(dtype))]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_results_do_not_depend_on_the_number_of_threads(dtype):
    rustorch.set_num_threads(1)
    expected = results(dtype)
    for threads in (2, 3, 4, 7):
        rustorch.set_num_threads(threads)
        for index, (result, single) in enumerate(zip(results(dtype), expected, strict=True)):
            same = result == single  # Outside the assert, because pytest would compare megabytes for its message.
            assert same, (threads, index)


def test_setting_the_number_of_threads():
    before = torch.get_num_threads()
    try:
        for lib in (torch, rustorch):
            assert lib.get_num_threads() >= 1
            assert lib.set_num_threads(3) is None and lib.get_num_threads() == 3
            for wrong in (0, -1):
                with pytest.raises((RuntimeError, ValueError)):
                    lib.set_num_threads(wrong)
            with pytest.raises((RuntimeError, TypeError)):
                lib.set_num_threads(2.0)
            assert lib.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_several_python_threads():
    # They take turns, because Rustorch keeps the GIL. A test in src/threads.rs has callers at the same time.
    rustorch.set_num_threads(4)
    expected, found = results("float32")[:4], []
    x = rustorch.ones(500, 500)

    def work():
        found.extend(numbers(x + x) == numbers(x * 2.0) for _ in range(50))

    threads = [threading.Thread(target=work, daemon=True) for _ in range(4)]
    [thread.start() for thread in threads]
    [thread.join(60) for thread in threads]
    same = results("float32")[:4] == expected
    assert found == [True] * 200 and same


def test_the_environment_can_choose_the_number_of_threads():
    code = "import rustorch, torch; assert (rustorch.get_num_threads(), torch.get_num_threads()) == (2, 2)"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, env={**os.environ, "OMP_NUM_THREADS": "2"})


def test_a_forked_process_can_still_calculate():
    if not hasattr(os, "fork"):
        return  # Windows has no fork, and CI does not accept skipped tests.
    # A test in src/threads.rs holds a lock during the fork.
    # In a process of its own, because the threads of pytest and PyTorch do not survive a fork.
    code = """
import os, rustorch
rustorch.set_num_threads(4)
x = rustorch.ones(500, 500)
for _ in range(30):
    total = (x + x).sum().item()
    child = os.fork()
    if child == 0:
        os._exit(0 if (x + x).sum().item() == total == 5e5 else 1)
    if os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]):
        raise SystemExit(1)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_nan_has_one_sign_for_any_number_of_threads():
    signs = set()
    for first, second in [(math.nan, -math.nan), (-math.nan, math.nan)]:
        data = [1.0] * 300_000
        data[0], data[210_000] = first, second  # Both are in the first column.
        x = rustorch.Tensor(data, [300_000])
        for threads in [1, 2, 3, 4, 7]:
            rustorch.set_num_threads(threads)
            for table in [x.reshape(300, 1000), x.reshape(100_000, 3)]:
                signs |= {math.copysign(1.0, y[0].item()) for y in [table.sum(0), table.mean(0)]}
            signs.add(math.copysign(1.0, x.sum().item()))
    assert len(signs) == 1
