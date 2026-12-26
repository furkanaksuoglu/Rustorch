"""`rustorch.save` and `rustorch.load`, in the file format of PyTorch."""

import codecs
import io
import math
import pickle
import sys
import types
import zipfile
from collections import Counter, OrderedDict

import rustorch._native as rt
from rustorch._tensors import DTYPES, Size, Tensor, device, dtype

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

    def save_dtype(self, value):
        self.save_name(Global("torch", str(value)))

    def save_device(self, value):
        self.save_reduce(Global("torch", "device"), (str(value),), obj=value)

    def save_global(self, value, name=None):
        if not any(value is known for known in (Counter, OrderedDict, bytearray, bytes, codecs.encode, complex, set)):
            raise TypeError(f"cannot save {value!r}: only tensors, numbers, strings, lists, dicts and other plain values can be loaded again")
        super().save_global(value, name)

    def save_size(self, value):
        self.save_reduce(Global("torch", "Size"), (tuple(value),), obj=value)

    dispatch[Global] = save_name
    dispatch[Tensor] = save_tensor
    dispatch[nn.Parameter] = save_parameter
    dispatch[dtype], dispatch[device] = save_dtype, save_device
    for kind in (types.FunctionType, type):
        dispatch[kind] = save_global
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


PLAIN = """PROTO STOP FRAME MARK POP POP_MARK DUP NONE NEWTRUE NEWFALSE INT BININT BININT1 BININT2 LONG LONG1 LONG4 FLOAT BINFLOAT
STRING BINSTRING SHORT_BINSTRING BINBYTES SHORT_BINBYTES UNICODE BINUNICODE SHORT_BINUNICODE EMPTY_TUPLE TUPLE TUPLE1 TUPLE2 TUPLE3
EMPTY_LIST LIST APPEND APPENDS EMPTY_DICT DICT SETITEM SETITEMS EMPTY_SET ADDITEMS GET BINGET LONG_BINGET PUT BINPUT LONG_BINPUT MEMOIZE
GLOBAL BINPERSID REDUCE BUILD""".split()
MOST_COPIED = 2**24


# The Python version of the unpickler: the numbers in a file cannot make it reserve much memory, and it can
# leave out instructions.
class Reader(pickle._Unpickler):
    """Reads tensors and plain values, and refuses everything else, since a pickle can run any code."""

    dispatch = {getattr(pickle, name)[0]: pickle._Unpickler.dispatch[getattr(pickle, name)[0]] for name in PLAIN}

    def __init__(self, file, read):
        super().__init__(file)
        self.read_storage, self.storages, self.copied = read, {}, 0
        self.most = MOST_COPIED + 4 * len(file.getbuffer())  # Honest values are copied once or twice.

    def load_build(self):
        """Only the attributes of an OrderedDict, where `state_dict` keeps its version numbers."""
        state = self.stack.pop()
        if type(self.stack[-1]) is not OrderedDict or type(state) is not dict:
            raise pickle.UnpicklingError(f"attributes of {type(self.stack[-1]).__name__} are not allowed in a file")
        vars(self.stack[-1]).update(state)

    dispatch[pickle.BUILD[0]] = load_build

    def count(self, size):
        """A few bytes can ask for a copy of something large, again and again."""
        self.copied += size
        if self.copied > self.most:
            raise RuntimeError("the file would need too much memory. Tensors made with expand() are saved better as x.clone()")

    def plain(self, create, *kinds):
        """`create`, only for arguments of these kinds, or equal to these strings."""

        def call(*data):
            if len(data) > len(kinds) or any(item != kind if isinstance(kind, str) else not isinstance(item, kind) for item, kind in zip(data, kinds)):
                raise pickle.UnpicklingError(f"unexpected arguments of {create.__name__} in a file")
            self.count(sum(len(item) for item in data if hasattr(item, "__len__")))
            return create(*data)

        return call

    def persistent_load(self, saved):
        _, kind, key, _, count = saved
        if not isinstance(key, str) or kind not in STORAGES.values():
            raise pickle.UnpicklingError("unexpected storage in a file")
        if key not in self.storages:
            self.storages[key] = Tensor._from_bytes(self.read_storage(key), kind, 0, [count], None)
        return self.storages[key]

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): self.plain(OrderedDict, (list, dict)), ("collections", "Counter"): self.plain(Counter, dict),
            ("torch._utils", "_rebuild_tensor_v2"): self.rebuild,
            ("torch._utils", "_rebuild_parameter"): lambda data, requires_grad, hooks: nn.Parameter(data, requires_grad),
            ("torch", "Size"): self.plain(Size, (tuple, list)), ("torch", "device"): self.plain(device, str, int),
            ("_codecs", "encode"): self.plain(codecs.encode, str, "latin1"),
        }
        if module in ("builtins", "__builtin__"):
            allowed = {
                (module, "set"): self.plain(set, (list, tuple)), (module, "complex"): self.plain(complex, (int, float), (int, float)),
                (module, "bytearray"): self.plain(bytearray, (bytes, str), "latin1"), (module, "bytes"): self.plain(bytes, (bytes, tuple, list)),
            }
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
        if module == "torch" and name.endswith("Storage"):
            if name not in STORAGES:
                raise TypeError(f"the file has a tensor of a dtype that Rustorch does not have: torch.{name}")
            return STORAGES[name]
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(
                f"{module}.{name} is not allowed in a file, because it could run any code. Save model.state_dict(), not a whole model"
            )
        return allowed[module, name]

    def rebuild(self, storage, offset, shape, strides, requires_grad, hooks, metadata=None):
        """A part of a storage. As in PyTorch, tensors that were saved with one storage share it again."""
        shape, strides = list(shape), list(strides)
        repeated = [size > 1 and stride == 0 for size, stride in zip(shape, strides)]
        result = storage._part(offset, [1 if repeat else size for size, repeat in zip(shape, repeated)], [stride or 1 for stride in strides])
        if any(repeated):
            self.count(math.prod(shape))
            result = result.expand(*shape)
        return result.requires_grad_() if requires_grad else result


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
        if any(entry.compress_type != zipfile.ZIP_STORED for entry in archive.infolist()):
            raise RuntimeError("the file is compressed, which rustorch.save and torch.save never do")
        return Reader(io.BytesIO(archive.read(names[0])), lambda key: archive.read(f"{folder}/data/{key}")).load()
