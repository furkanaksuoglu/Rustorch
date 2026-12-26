"""`rustorch.save` and `rustorch.load`, in the file format of PyTorch."""

import io
import math
import pickle
import sys
import zipfile
from collections import OrderedDict

import rustorch._native as rt
from rustorch._tensors import Size, Tensor, device, dtype, finish

nn = rt.nn


STORAGES = {"FloatStorage": "float32", "DoubleStorage": "float64", "LongStorage": "int64", "BoolStorage": "bool"}


class Global:
    """A name in PyTorch, which does not need to be installed."""

    def __init__(self, module, name):
        self.text = f"c{module}\n{name}\n".encode()


class Storage:
    def __init__(self, dtype, key, count):
        self.id = ("storage", STORAGE_TYPES[dtype], key, "cpu", count)


STORAGE_TYPES = {name: Global("torch", storage) for storage, name in STORAGES.items()}
REBUILD_TENSOR = Global("torch._utils", "_rebuild_tensor_v2")
REBUILD_PARAMETER = Global("torch._utils", "_rebuild_parameter")


class Writer(pickle._Pickler):
    """Writes tensors like PyTorch: their bytes go to files of their own."""

    dispatch = dict(pickle._Pickler.dispatch)

    def __init__(self, file, contents):
        super().__init__(file, protocol=2)
        self.contents = contents

    def persistent_id(self, value):
        return value.id if isinstance(value, Storage) else None

    def save_name(self, value):
        self.write(value.text)

    def save_tensor(self, value):
        strides = [math.prod(value.shape[index + 1 :]) for index in range(value.ndim)]
        storage = Storage(value.dtype, str(len(self.contents)), value.numel())
        self.contents.append(value._bytes())
        is_parameter = isinstance(value, nn.Parameter)
        flag = value.requires_grad and not is_parameter
        arguments = (storage, 0, tuple(value.shape), tuple(strides), flag, OrderedDict())
        self.save_reduce(REBUILD_TENSOR, arguments, obj=None if is_parameter else value)

    def save_parameter(self, value):
        self.save_reduce(REBUILD_PARAMETER, (value.detach(), value.requires_grad, OrderedDict()), obj=value)

    def save_string(self, value):
        pickle._Pickler.save_str(self, str(value))

    def save_size(self, value):
        self.save_tuple(tuple(value))

    dispatch[Global] = save_name
    dispatch[Tensor] = save_tensor
    dispatch[nn.Parameter] = save_parameter
    dispatch[dtype] = dispatch[device] = save_string
    dispatch[Size] = save_size


# `save_reduce` asks for something that can be called.
Global.__call__ = lambda self: None


def save(obj, f, pickle_module=None, pickle_protocol=2, _use_new_zipfile_serialization=True):
    """Saves a `state_dict`, or anything made of tensors, numbers, strings, lists and dicts. PyTorch can
    read the file."""
    if isinstance(obj, nn.Module):
        raise TypeError("saving a whole model is not supported; save model.state_dict() instead")
    contents, text = [], io.BytesIO()
    Writer(text, contents).dump(obj)
    # Only opened now, so that an error above keeps an older file.
    with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/data.pkl", text.getvalue())
        archive.writestr("archive/byteorder", sys.byteorder)
        for key, data in enumerate(contents):
            archive.writestr(f"archive/data/{key}", data)
        archive.writestr("archive/version", "3\n")


class Reader(pickle.Unpickler):
    """Reads tensors and plain values, and refuses everything else, since a pickle can run any code."""

    def __init__(self, file, read):
        super().__init__(file)
        self.read_storage, self.storages = read, {}

    def persistent_load(self, saved):
        _, kind, key, _, count = saved
        if key not in self.storages:
            self.storages[key] = (self.read_storage(key), kind)
        return self.storages[key]

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict, ("torch._utils", "_rebuild_tensor_v2"): self.rebuild,
            ("torch._utils", "_rebuild_parameter"): lambda data, requires_grad, hooks: nn.Parameter(data, requires_grad),
            ("torch", "Size"): Size, ("torch", "device"): device,
        }
        if module == "torch" and name.endswith("Storage"):
            if name not in STORAGES:
                raise TypeError(f"the file has a tensor of a dtype that Rustorch does not have: torch.{name}")
            return STORAGES[name]
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(
                f"{module}.{name} is not allowed in a file, because it could run any code. Save model.state_dict(), not a whole model"
            )
        return allowed[module, name]

    @staticmethod
    def rebuild(storage, offset, shape, strides, requires_grad, hooks, metadata=None):
        data, name = storage
        return finish(Tensor._from_bytes(data, name, offset, list(shape), list(strides)), None, requires_grad)


def load(f, map_location=None, pickle_module=None, *, weights_only=True, mmap=None):
    """Reads a file of `rustorch.save` or `torch.save`."""
    if isinstance(map_location, str):
        device(map_location)
    if not zipfile.is_zipfile(f):
        if not hasattr(f, "read"):
            open(f, "rb").close()  # Raises if the file does not exist.
        raise RuntimeError("this is not a file of rustorch.save or of torch.save since PyTorch 1.6")
    with zipfile.ZipFile(f) as archive:
        names = [name for name in archive.namelist() if name.count("/") == 1 and name.endswith("/data.pkl")]
        if len(names) != 1:
            raise RuntimeError("the file has no data.pkl, so it is not a file of torch.save")
        folder = names[0].split("/")[0]
        if f"{folder}/byteorder" in archive.namelist() and archive.read(f"{folder}/byteorder").decode() != sys.byteorder:
            raise RuntimeError("the file was saved on a computer with another byte order")
        return Reader(io.BytesIO(archive.read(names[0])), lambda key: archive.read(f"{folder}/data/{key}")).load()
