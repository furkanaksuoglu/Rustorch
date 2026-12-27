# Compare CPU training steps

Use the development environment with Rustorch and official CPU PyTorch 2.9.1 installed. Run from the repository root on each machine.

```sh
python examples/benchmark_cnn.py --threads 1
python examples/benchmark_cnn.py --threads 4
```

The script trains the [digit CNN](cnn.py) and a matching PyTorch model on the same synthetic batch of 64 grayscale images. Both start from the same weights and use Adam. Each timed step includes clearing gradients, computing the loss, running backward and updating the weights. The script alternates which model goes first, discards four warmup timings and prints the median of the next 20 steps. Change these counts with `--warmup` and `--steps`.

Use the two medians from the same run to compare libraries. For comparisons across machines, keep the CPU model, operating system, installed wheel version and thread settings with the output. The thread counts describe each library’s CPU setting. On macOS, Accelerate may manage its own threads for matrix products.

The synthetic benchmark checks the loss after every step, including warmup. It stops if the losses differ beyond a relative tolerance of `1e-5` and an absolute tolerance of `1e-6`.

## Full MNIST training and accuracy

```sh
python examples/benchmark_cnn.py --threads 4 --mnist mnist
```

The argument to `--mnist` is the dataset folder. The [MNIST loader](cnn.py) downloads missing files on the first run. Each library trains on all 60,000 images for three epochs with batches of 64. Seeds 0, 1 and 2 give three independent starting models and shuffles. Within each seed, the libraries use identical weights, normalized float32 inputs, batch order and Adam settings.

The reported training time sums all forward, backward and optimizer steps, including the first one. Data preparation and scoring take place outside the timer. After training, each model predicts the labels of the same 10,000 held-out images. The summary reports median training time and mean test accuracy across seeds. The output for each seed shows how much those results vary.

### Measured on Apple Silicon

Python 3.12.14, Rustorch 0.1.0 and PyTorch 2.9.1 on macOS arm64. Each time below covers three epochs. Accuracy uses the same 10,000 held-out images per seed. Changing the configured thread count gave the same number correct for each library and seed.

| Seed | Rustorch (1 thread) | PyTorch (1 thread) | Rustorch (4 threads) | PyTorch (4 threads) | Rustorch correct | PyTorch correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8.936 s | 18.618 s | 5.574 s | 15.529 s | 9,858 | 9,861 |
| 1 | 8.728 s | 18.400 s | 5.436 s | 14.806 s | 9,815 | 9,811 |
| 2 | 9.083 s | 18.994 s | 5.463 s | 14.943 s | 9,834 | 9,835 |

Both libraries averaged 98.357% test accuracy. Dividing the median PyTorch training time by the median Rustorch training time gives 2.08× on one thread and 2.74× on four for this CNN and machine.
