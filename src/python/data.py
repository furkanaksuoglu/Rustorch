"""`rustorch.utils.data`: datasets and `DataLoader`."""

import bisect
import itertools
import math
import numbers

import rustorch._native as rt
from rustorch._tensors import Tensor, drawn, randperm, tensor


class Dataset:
    def __getitem__(self, index):
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __add__(self, other):
        return ConcatDataset([self, other])


class IterableDataset(Dataset):
    pass


class TensorDataset(Dataset):
    def __init__(self, *tensors):
        if any(len(tensor) != len(tensors[0]) for tensor in tensors):
            raise AssertionError("Size mismatch between tensors")
        self.tensors = tensors

    def __getitem__(self, index):
        return tuple(tensor[index] for tensor in self.tensors)

    def __len__(self):
        return len(self.tensors[0])


class Subset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def __len__(self):
        return len(self.indices)


class ConcatDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = list(datasets)
        self.ends = list(itertools.accumulate(len(dataset) for dataset in self.datasets))

    def __getitem__(self, index):
        index = index + len(self) if index < 0 else index
        if not 0 <= index < len(self):
            raise IndexError("index out of range")
        which = bisect.bisect_right(self.ends, index)
        return self.datasets[which][index - (self.ends[which - 1] if which else 0)]

    def __len__(self):
        return self.ends[-1] if self.ends else 0


def random_split(dataset, lengths, generator=None):
    if math.isclose(sum(lengths), 1) and sum(lengths) <= 1:
        sizes = [math.floor(len(dataset) * share) for share in lengths]
        for index in range(len(dataset) - sum(sizes)):
            sizes[index % len(sizes)] += 1
        lengths = sizes
    if sum(lengths) != len(dataset):
        raise ValueError("Sum of input lengths does not equal the length of the input dataset!")
    order = randperm(len(dataset), generator=generator).tolist()
    return [Subset(dataset, order[end - size : end]) for end, size in zip(itertools.accumulate(lengths), lengths)]


class SequentialSampler:
    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        return iter(range(len(self.data_source)))

    def __len__(self):
        return len(self.data_source)


class RandomSampler(SequentialSampler):
    def __init__(self, data_source, generator=None):
        super().__init__(data_source)
        self.generator = generator

    def __iter__(self):
        if self.generator is None:
            order = randperm(len(self), generator=rt.Generator().manual_seed(rt._random_seed()))
        else:
            order = randperm(len(self), generator=self.generator)
        yield from order.tolist()
        if self.generator is not None:
            randperm(len(self), generator=self.generator)  # PyTorch draws one more order, which it does not use.


class SubsetRandomSampler:
    def __init__(self, indices, generator=None):
        self.indices, self.generator = indices, generator

    def __iter__(self):
        for place in randperm(len(self.indices), generator=self.generator).tolist():
            yield self.indices[place]

    def __len__(self):
        return len(self.indices)


class WeightedRandomSampler:
    """Draws samples with the given weights, but not the same ones as PyTorch."""

    def __init__(self, weights, num_samples, replacement=True, generator=None):
        if not isinstance(num_samples, int) or num_samples <= 0:
            raise ValueError(f"num_samples should be a positive integer value, but got num_samples={num_samples}")
        if generator is not None:
            raise NotImplementedError("a generator is not supported here")
        self.weights, self.num_samples, self.replacement = tensor(weights, dtype="float64"), num_samples, replacement

    def __iter__(self):
        return iter(self.weights.multinomial(self.num_samples, self.replacement).tolist())

    def __len__(self):
        return self.num_samples


class BatchSampler:
    def __init__(self, sampler, batch_size, drop_last):
        self.sampler, self.batch_size, self.drop_last = sampler, batch_size, drop_last

    def __iter__(self):
        source = iter(self.sampler)
        while batch := list(itertools.islice(source, self.batch_size)):
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch

    def __len__(self):
        return len(self.sampler) // self.batch_size if self.drop_last else -(-len(self.sampler) // self.batch_size)


def get_worker_info():
    """None: the samples are loaded in the main process."""
    return None


def default_collate(batch):
    """Joins samples to a batch: tensors are stacked, and numbers become tensors."""
    first = batch[0]
    if isinstance(first, Tensor):
        return rt.stack(batch)
    if hasattr(first, "__array_interface__"):
        return rt.stack([tensor(item) for item in batch])
    if isinstance(first, float):
        return tensor(batch, dtype="float64")
    if isinstance(first, numbers.Number):
        return tensor(batch)
    if isinstance(first, (str, bytes)):
        return batch
    if isinstance(first, dict):
        return {key: default_collate([item[key] for item in batch]) for key in first}
    if isinstance(first, (tuple, list)):
        if any(len(item) != len(first) for item in batch):
            raise RuntimeError("each element in list of batch should be of equal size")
        parts = [default_collate(list(part)) for part in zip(*batch)]
        return type(first)(*parts) if hasattr(first, "_fields") else parts
    raise TypeError(f"default_collate: batch must contain tensors, numpy arrays, numbers, dicts or lists; found {type(first)}")


class DataLoader:
    """Batches of a dataset. The samples are loaded in this process, whatever `num_workers` says."""

    def __init__(
        self, dataset, batch_size=1, shuffle=None, sampler=None, batch_sampler=None, num_workers=0, collate_fn=None, pin_memory=False,
        drop_last=False, timeout=0, worker_init_fn=None, multiprocessing_context=None, generator=None, *, prefetch_factor=None,
        persistent_workers=False, pin_memory_device="", in_order=True,
    ):
        if sampler is not None and shuffle:
            raise ValueError("sampler option is mutually exclusive with shuffle")
        if batch_sampler is not None and (batch_size != 1 or shuffle or sampler is not None or drop_last):
            raise ValueError("batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last")
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size should be a positive integer value, but got batch_size={batch_size}")
        self.dataset, self.batch_size, self.num_workers, self.drop_last = dataset, batch_size, num_workers, drop_last
        self.batch_sampler, self.generator = batch_sampler, generator
        self.collate_fn = collate_fn or (default_collate if batch_size is not None else lambda sample: sample)
        self.iterable = isinstance(dataset, IterableDataset)
        if self.iterable and (shuffle or sampler is not None or batch_sampler is not None):
            option = f"shuffle option, but got shuffle={shuffle}" if shuffle else "sampler and batch_sampler options"
            raise ValueError(f"DataLoader with IterableDataset: expected unspecified {option}")
        if sampler is None and not self.iterable:
            sampler = RandomSampler(dataset, generator) if shuffle else SequentialSampler(dataset)
        self.sampler = sampler

    def batches(self):
        """The positions of the samples of each batch, or for an iterable dataset the samples."""
        source = iter(self.dataset if self.iterable else self.sampler)
        while batch := list(itertools.islice(source, self.batch_size)):
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch

    def __iter__(self):
        drawn(self.generator, rt._random_seed)  # PyTorch draws a number for its workers.
        return self.load()

    def load(self):
        if self.batch_sampler is None and self.batch_size is None:
            for item in self.dataset if self.iterable else self.sampler:
                yield self.collate_fn(item if self.iterable else self.dataset[item])
            return
        # The usual case without a Python loop over the samples.
        whole = type(self.dataset) is TensorDataset and self.collate_fn is default_collate
        for batch in self.batches() if self.batch_sampler is None else self.batch_sampler:
            if whole:
                index = tensor(list(batch), dtype="int64")
                yield [part[index] for part in self.dataset.tensors]
            else:
                yield self.collate_fn(list(batch) if self.iterable else [self.dataset[index] for index in batch])

    def __len__(self):
        if self.batch_sampler is not None:
            return len(self.batch_sampler)
        count = len(self.dataset if self.iterable else self.sampler)
        if self.batch_size is None:
            return count
        return count // self.batch_size if self.drop_last else -(-count // self.batch_size)
