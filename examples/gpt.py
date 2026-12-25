"""Train a small GPT on Shakespeare, letter by letter, and let it write.

    python examples/gpt.py                         # trains for a few minutes, then writes
    python examples/gpt.py --load gpt.safetensors  # writes with the saved model
    python examples/gpt.py --text my_text.txt      # learns from your own text

The first run downloads the text (1 MB) to shakespeare.txt.
"""

import argparse
import pathlib
import time
import urllib.request

import rustorch
from rustorch import nn, optim
from rustorch.nn import functional as F
from rustorch.safetensors import load_file, save_file

SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CONTEXT = 48  # How many letters the model looks back.
WIDTH = 64  # How many numbers describe a letter inside the model.
HEADS = 4
BLOCKS = 3
BATCH = 16


class Attention(nn.Module):
    """Lets every letter collect information from the letters before it."""

    def __init__(self):
        super().__init__()
        self.query_key_value = nn.Linear(WIDTH, 3 * WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        batch, length, _ = x.shape
        size = WIDTH // HEADS
        parts = self.query_key_value(x).view(batch, length, 3, HEADS, size)
        query, key, value = parts.permute(2, 0, 3, 1, 4)
        scores = query @ key.transpose(-2, -1) * size**-0.5
        future = rustorch.tril(rustorch.ones(length, length)) == 0
        weights = scores.masked_fill(future, float("-inf")).softmax(-1)
        return self.output((weights @ value).transpose(1, 2).reshape(batch, length, WIDTH))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.attention = Attention()
        self.norm2 = nn.LayerNorm(WIDTH)
        self.network = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.network(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, letters):
        super().__init__()
        self.letters = nn.Embedding(letters, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.norm = nn.LayerNorm(WIDTH)
        self.output = nn.Linear(WIDTH, letters)

    def forward(self, tokens):
        x = self.letters(tokens) + self.positions(rustorch.arange(tokens.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.output(self.norm(x))


def random_loss(model, tokens):
    """How badly the model predicts the next letters in random pieces of the text."""
    starts = rustorch.randint(0, len(tokens) - CONTEXT, (BATCH,)).tolist()
    x = rustorch.stack([tokens[start : start + CONTEXT] for start in starts])
    y = rustorch.stack([tokens[start + 1 : start + CONTEXT + 1] for start in starts])
    return F.cross_entropy(model(x).view(BATCH * CONTEXT, -1), y.view(-1))


def train(model, tokens, steps):
    split = len(tokens) * 9 // 10  # The last tenth is only for testing.
    optimizer = optim.AdamW(model.parameters(), lr=3e-3)
    start = time.time()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = random_loss(model, tokens[:split])
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            print(f"step {step}: loss {loss:.3f}, {time.time() - start:.0f} seconds", flush=True)
    with rustorch.no_grad():
        test_loss = sum(random_loss(model, tokens[split:]).item() for _ in range(10)) / 10
    print(f"loss on new text: {test_loss:.3f}")


def write(model, tokens, count):
    """Add `count` letters, choosing likely ones more often. `tokens` has shape (1, length)."""
    with rustorch.no_grad():
        for _ in range(count):
            scores = model(tokens[:, -CONTEXT:])[:, -1]
            letter = rustorch.multinomial((scores / 0.8).softmax(-1), 1)
            tokens = rustorch.cat([tokens, letter], dim=1)
    return tokens


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", type=pathlib.Path, help="a UTF-8 text file to learn from")
    parser.add_argument("--steps", type=int, default=2000, help="how long to train")
    parser.add_argument("--save", default="gpt.safetensors", help="where to save the model")
    parser.add_argument("--load", help="use this saved model instead of training (with the same --text)")
    parser.add_argument("--letters", type=int, default=500, help="how much to write")
    parser.add_argument("--seed", type=int, default=0, help="another number gives another text")
    options = parser.parse_args(arguments)

    path = options.text or pathlib.Path("shakespeare.txt")
    if options.text is None and not path.exists():
        print("downloading Shakespeare ...")
        try:
            with urllib.request.urlopen(SHAKESPEARE, timeout=60) as response:
                path.write_bytes(response.read())
        except OSError as error:
            parser.error(f"cannot download the text ({error}); save {SHAKESPEARE} as {path} and try again")
    text = path.read_text(encoding="utf-8")
    if len(text) // 10 < CONTEXT + 2:
        parser.error(f"the text is too short, it needs at least {10 * (CONTEXT + 2)} letters")
    alphabet = sorted(set(text))
    numbers = {letter: number for number, letter in enumerate(alphabet)}

    rustorch.manual_seed(options.seed)
    model = GPT(len(alphabet))
    if options.load:
        model.load_state_dict(load_file(options.load))
    else:
        print(f"{sum(weight.numel() for weight in model.parameters())} weights, {len(alphabet)} different letters")
        train(model, rustorch.Tensor([numbers[letter] for letter in text], [len(text)], dtype="int64"), options.steps)
        save_file(model.state_dict(), options.save)
        print(f"saved to {options.save}\n")

    first = rustorch.Tensor([numbers.get("\n", 0)], [1, 1], dtype="int64")
    print("".join(alphabet[number] for number in write(model, first, options.letters)[0].tolist()))


if __name__ == "__main__":
    main()
