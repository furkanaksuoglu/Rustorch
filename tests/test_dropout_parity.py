"""Official PyTorch 2.9.1 comparisons for Dropout and ModuleList."""

import pytest
import rustorch
import rustorch.nn
import torch
from test_activations_parity import values
from test_autograd_parity import make
from test_nn_parity import dtype_of, flat
from test_where_clamp_math_parity import check

FLOATS = ["float32", "float64"]
# With Intel's library, on Linux and Windows, PyTorch draws the dropped elements from another generator.
SAME_GENERATOR = not torch.backends.mkl.is_available()


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_dropout(request, p, dtype, result):
    data = [value + 7 for value in values(40)]

    def run(lib, kept=None):
        lib.manual_seed(4)
        x = make(lib, data, (5, 8), dtype)
        if kept is None:
            out = lib.nn.functional.dropout(x, p)
            following = lib.rand(1, dtype=dtype_of(lib, dtype))
        else:  # The same formula with Rustorch's choice of elements.
            out, following = x * kept / (1 - p), torch.tensor([0.0])
        if result == "value":
            return lib.cat([out.detach().reshape(40), following]) if kept is None else out.detach()
        (out * out).sum().backward()
        return x.grad

    if SAME_GENERATOR:
        check(request, f"dropout.{result}", {"p": p, "dtype": dtype}, lambda: run(torch), lambda: run(rustorch), atol=1e-6, rtol=1e-6)
    else:
        rustorch.manual_seed(4)
        out = rustorch.nn.functional.dropout(make(rustorch, data, (5, 8), dtype, False), p)
        kept = torch.tensor((out != 0).tolist())

        def candidate():
            value = run(rustorch)
            return value[:40].reshape(5, 8) if result == "value" else value

        check(request, f"dropout.formula.{result}", {"p": p, "dtype": dtype}, lambda: run(torch, kept), candidate, atol=1e-6, rtol=1e-6)


def test_dropout_rate():
    rustorch.manual_seed(0)
    x = rustorch.ones(200, 500)
    out = rustorch.nn.functional.dropout(x, 0.2)
    assert abs((out == 0).to("float32").mean().item() - 0.2) < 0.01 and abs(out.mean().item() - 1) < 0.01
    assert sorted(set(out[0].tolist())) == [0.0, 1.25]
    assert x.tolist() == rustorch.ones(200, 500).tolist()


def test_dropout_only_while_training():
    for lib in (torch, rustorch):
        x, layer = make(lib, [1.0, 2.0, 3.0], (3,)), lib.nn.Dropout(0.5)
        assert repr(layer) == "Dropout(p=0.5, inplace=False)" and layer.p == 0.5
        assert {layer(x)[2].item() for _ in range(40)} == {0.0, 6.0}
        model = lib.nn.Sequential(layer).eval()
        assert model(x).tolist() == lib.nn.functional.dropout(x, 0.5, False).tolist() == [1, 2, 3]
        assert lib.nn.functional.dropout(x, 0.0).tolist() == [1, 2, 3] and lib.nn.functional.dropout(x, 1.0).tolist() == [0, 0, 0]
        model(x).sum().backward()
        assert x.grad.tolist() == [1, 1, 1]
        ints = make(lib, [1, 2], (2,), "int64", False)
        assert layer(ints).tolist() == [1, 2]
        assert lib.nn.functional.dropout(x, 0.5, True, False).shape == x.shape
        for wrong in (lambda: lib.nn.Dropout(1.5), lambda: lib.nn.Dropout(-0.1), lambda: lib.nn.functional.dropout(x, 2.0),
                      lambda: lib.nn.functional.dropout(ints, 0.5)):
            with pytest.raises((RuntimeError, ValueError)):
                wrong()


def test_module_list():
    for lib in (torch, rustorch):
        nn = lib.nn
        blocks = nn.ModuleList(nn.Linear(2, 2) for _ in range(3))
        assert (len(blocks), len(nn.ModuleList()), len(list(blocks.parameters()))) == (3, 0, 6)
        assert [name for name, _ in blocks.named_parameters()][:3] == ["0.weight", "0.bias", "1.weight"]
        assert list(blocks)[1] is blocks[1] is blocks[-2]
        assert type(blocks[1:]) is nn.ModuleList and list(blocks[1:]) == [blocks[1], blocks[2]]
        assert blocks.append(nn.ReLU()) is blocks and blocks.extend([nn.Tanh(), None]) is blocks and len(blocks) == 6
        blocks[0] = nn.Sigmoid()
        assert repr(blocks) == ("ModuleList(\n  (0): Sigmoid()\n  (1-2): 2 x Linear(in_features=2, out_features=2, bias=True)\n"
                                "  (3): ReLU()\n  (4): Tanh()\n  (5): None\n)")
        two = nn.ModuleList([nn.Sequential(nn.ReLU()), nn.Sequential(nn.ReLU())])
        assert repr(two) == "ModuleList(\n  (0-1): 2 x Sequential(\n    (0): ReLU()\n  )\n)"
        if lib is rustorch:  # PyTorch raises an error here.
            assert len(two.extend(two)) == 4
        assert repr(nn.ModuleList()) == "ModuleList()"
        assert not two.eval()[0].training
        for error, wrong in ((TypeError, lambda: nn.ModuleList([1])), (TypeError, lambda: nn.ModuleList(nn.ReLU())),
                             (TypeError, lambda: blocks.append("x")), (TypeError, lambda: blocks["0"]), (TypeError, lambda: nn.ModuleList({"a": nn.ReLU()})),
                             (IndexError, lambda: blocks[6]), (IndexError, lambda: blocks[-7]), (NotImplementedError, lambda: blocks(1))):
            with pytest.raises(error):
                wrong()


def test_module_list_subclass():
    for lib in (torch, rustorch):
        class Blocks(lib.nn.ModuleList):
            def forward(self, x):
                for block in self:
                    x = block(x)
                return x

        blocks = Blocks([lib.nn.ReLU(), lib.nn.Tanh()])
        assert type(blocks[:1]) is Blocks and blocks(make(lib, [-1.0], (1,), "float32", False)).item() == 0


def test_training_a_stack_of_blocks(request):
    def run(lib):
        class Model(lib.nn.Module):
            def __init__(self):
                super().__init__()
                options = {"dtype": dtype_of(lib, "float64")}
                self.blocks = lib.nn.ModuleList(lib.nn.Linear(4, 4, **options) for _ in range(3))
                self.drop = lib.nn.Dropout(0.0)

            def forward(self, x):
                for block in self.blocks:
                    x = x + self.drop(block(x).tanh())
                return x

        lib.manual_seed(1)
        model = Model()
        x = lib.randn(6, 4, dtype=dtype_of(lib, "float64"))
        optimizer = lib.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(10):
            optimizer.zero_grad()
            (model(x) - 1).square().mean().backward()
            optimizer.step()
        saved = model.state_dict()
        assert list(saved)[-1] == "blocks.2.bias"
        return flat(lib, model)

    check(request, "module_list.training", {}, lambda: run(torch), lambda: run(rustorch), atol=1e-10, rtol=1e-10)
