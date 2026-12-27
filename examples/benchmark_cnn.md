# Compare CPU training steps

Use the development environment with Rustorch and official CPU PyTorch 2.9.1 installed. Run from the repository root on each machine.

```sh
python examples/benchmark_cnn.py --threads 1
python examples/benchmark_cnn.py --threads 4
```

The script trains the [digit CNN](cnn.py) and a matching PyTorch model on the same synthetic batch of 64 grayscale images. Both start from the same weights and use Adam. Each timed step includes clearing gradients, computing the loss, running backward and updating the weights. The script alternates which model goes first, discards four warmup timings and prints the median of the next 20 steps. Change these counts with `--warmup` and `--steps`.

Use the two medians from the same run to compare libraries. For comparisons across machines, keep the CPU model, operating system, installed wheel version and thread settings with the output. The thread counts describe each library’s CPU setting. On macOS, Accelerate may manage its own threads for matrix products.

The script checks the loss after every step, including warmup. It stops if the losses differ beyond a relative tolerance of `1e-5` and an absolute tolerance of `1e-6`. This checks agreement on a fixed workload. To measure digit recognition accuracy, run [the MNIST example](cnn.py) on the real dataset.
