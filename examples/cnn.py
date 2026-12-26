"""Train a small image model (CNN) on MNIST, 70,000 pictures of handwritten digits.

    python examples/cnn.py             # trains, then tests on 10,000 new pictures
    python examples/cnn.py --epochs 5  # looks at every picture 5 times

The first run downloads the pictures (11 MB) to the folder mnist.
"""

import argparse
import gzip
import http.client
import pathlib
import random
import time
import urllib.request
import zlib

import rustorch
from rustorch import nn, optim
from rustorch.nn import functional as F
from rustorch.safetensors import save_file

MNIST = "https://ossci-datasets.s3.amazonaws.com/mnist/"
SIZE = 28  # The pictures have 28 x 28 points.
BATCH = 64


def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2),  # 28 -> 26 -> 13 points wide
        nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2),  # 13 -> 11 -> 5
        nn.Flatten(), nn.Linear(32 * 5 * 5, 10),
    )


def read(path, header):
    """The bytes of an MNIST file after its header: one for each point or label."""
    if path.exists():
        return gzip.decompress(path.read_bytes())[header:]
    print(f"downloading {path.name} ...", flush=True)
    with urllib.request.urlopen(MNIST + path.name, timeout=60) as response:
        data = response.read()
    content = gzip.decompress(data)[header:]  # Fails for a damaged file, before it is saved.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return content


def load(folder, name):
    points = read(folder / f"{name}-images-idx3-ubyte.gz", 16)
    labels = read(folder / f"{name}-labels-idx1-ubyte.gz", 8)
    if not labels or len(points) != len(labels) * SIZE * SIZE:
        raise ValueError(f"the {name} files in {folder} do not belong together")
    starts = range(0, len(points), SIZE * SIZE)
    return [(points[start : start + SIZE * SIZE], label) for start, label in zip(starts, labels)]


def batches(pictures):
    for start in range(0, len(pictures), BATCH):
        points, labels = zip(*pictures[start : start + BATCH])
        x = rustorch.Tensor(b"".join(points), [len(labels), 1, SIZE, SIZE], dtype="float32") / 255
        yield x, rustorch.Tensor(labels, [len(labels)], dtype="int64")


def train(model, pictures, epochs):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    order = random.Random(0)
    for epoch in range(1, epochs + 1):
        start, total = time.time(), 0.0
        order.shuffle(pictures)
        for x, labels in batches(pictures):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        print(f"epoch {epoch}: loss {total / len(pictures):.3f}, {time.time() - start:.1f} seconds", flush=True)


def guess(model, pictures):
    with rustorch.no_grad():
        return [digit for x, _ in batches(pictures) for digit in model(x).argmax(1).tolist()]


def show(points):
    for row in range(0, SIZE * SIZE, 2 * SIZE):  # Letters are about twice as high as wide.
        print("".join(" .:*#"[point // 52] for point in points[row : row + SIZE]).rstrip())


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=pathlib.Path, default="mnist", help="where the pictures are")
    parser.add_argument("--epochs", type=int, default=2, help="how often to look at every picture")
    parser.add_argument("--save", default="cnn.safetensors", help="where to save the model")
    options = parser.parse_args(arguments)
    try:
        training, test = (load(options.folder, name) for name in ("train", "t10k"))
    except (OSError, EOFError, ValueError, zlib.error, http.client.HTTPException) as error:
        parser.error(f"cannot load the pictures ({error}); delete the folder {options.folder} and try again")

    rustorch.manual_seed(0)
    model = make_model()
    print(f"{sum(weight.numel() for weight in model.parameters())} weights, {len(training)} pictures")
    train(model, training, options.epochs)
    save_file(model.state_dict(), options.save)

    answers = guess(model, test)
    wrong = [index for index, (_, label) in enumerate(test) if answers[index] != label]
    print(f"new pictures: {100 - 100 * len(wrong) / len(test):.2f}% right")
    if wrong:
        points, label = test[wrong[0]]
        print(f"\nThe model thinks this {label} is a {answers[wrong[0]]}:")
        show(points)


if __name__ == "__main__":
    main()
