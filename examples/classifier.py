"""Train a small classifier, save it, and load it again.

The model learns whether a point of a square lies inside a circle.
"""

import sys

import rustorch
from rustorch import nn, optim
from rustorch.nn import functional as F
from rustorch.safetensors import load_file, save_file


def make_data(count):
    points = rustorch.rand(count, 2) * 2 - 1
    inside = points.square().sum(dim=1) < 0.6
    return points, inside.to("int64")


def make_model():
    return nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))


def accuracy(model, points, labels):
    with rustorch.no_grad():
        scores = model(points)
    predicted = scores[:, 1] > scores[:, 0]
    return (predicted == labels).to("float32").mean().item()


def main(path="classifier.safetensors"):
    rustorch.manual_seed(0)
    train_points, train_labels = make_data(1000)
    test_points, test_labels = make_data(1000)

    model = make_model()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    for step in range(1, 301):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(train_points), train_labels)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step}: loss {loss:.3f}")
    print(f"accuracy on new points: {accuracy(model, test_points, test_labels):.1%}")

    save_file(model.state_dict(), path)
    loaded = make_model()
    print(f"before loading: {accuracy(loaded, test_points, test_labels):.1%}")
    loaded.load_state_dict(load_file(path))
    print(f"after loading: {accuracy(loaded, test_points, test_labels):.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
