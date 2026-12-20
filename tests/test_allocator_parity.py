"""Differential regression for the large fallible zeroed allocation path."""

import rustorch
import torch


def test_large_zeros_allocation(compare):
    shape = [256, 256]
    compare("zeros.large_allocation", {"shape": shape},
            lambda: torch.zeros(shape, dtype=torch.float32),
            lambda: rustorch.Tensor.zeros(shape))
