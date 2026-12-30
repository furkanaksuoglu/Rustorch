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
from rustorch._sparse import KINDS, LAYOUTS, layout
from rustorch._tensors import DTYPES, Size, Tensor, device, dtype

nn = rt.nn


STORAGES = {
    "FloatStorage": "float32", "DoubleStorage": "float64", "LongStorage": "int64", "BoolStorage": "bool", "ByteStorage": "uint8", "CharStorage": "int8",
    "ShortStorage": "int16", "IntStorage": "int32", "HalfStorage": "float16", "BFloat16Storage": "bfloat16",
    "ComplexFloatStorage": "complex64", "ComplexDoubleStorage": "complex128",
}
UNTYPED = "bytes"  # PyTorch has no storage types for the other dtypes, and names the dtype of each tensor.


class Global:
    """A name in PyTorch, which does not need to be installed."""

    def __init__(self, module, name):
        self.text = f"c{module}\n{name}\n".encode()


class Storage:
    def __init__(self, dtype, key, count):
        if dtype not in STORAGE_TYPES:
            count *= dtype.itemsize
        self.id = ("storage", STORAGE_TYPES.get(dtype, UNTYPED_STORAGE), key, "cpu", count)


STORAGE_TYPES = {name: Global("torch", storage) for storage, name in STORAGES.items()}
UNTYPED_STORAGE = Global("torch.storage", "UntypedStorage")
REBUILD_TENSOR = Global("torch._utils", "_rebuild_tensor_v2")
REBUILD_UNTYPED = Global("torch._utils", "_rebuild_tensor_v3")
REBUILD_PARAMETER = Global("torch._utils", "_rebuild_parameter")
REBUILD_SPARSE = Global("torch._utils", "_rebuild_sparse_tensor")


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
        if value.layout != rt.strided:
            if value.layout == rt.sparse_coo:
                parts = value._indices(), value._values(), Size(value.shape), value.is_coalesced()
            else:
                rows = value.layout in (rt.sparse_csr, rt.sparse_bsr)
                places = (value.crow_indices(), value.col_indices()) if rows else (value.ccol_indices(), value.row_indices())
                parts = *places, value.values(), Size(value.shape)
            return self.save_reduce(REBUILD_SPARSE, (value.layout, tuple(part.detach() if isinstance(part, Tensor) else part for part in parts)), obj=value)
        strides = [math.prod(value.shape[index + 1 :]) for index in range(value.ndim)]
        storage = Storage(value.dtype, str(len(self.contents)), value.numel())
        self.contents.append(value._bytes())
        is_parameter = isinstance(value, nn.Parameter)
        flag = value.requires_grad and not is_parameter
        arguments = (storage, 0, tuple(value.shape), tuple(strides), flag, OrderedDict())
        untyped = value.dtype not in STORAGE_TYPES
        self.save_reduce(REBUILD_UNTYPED if untyped else REBUILD_TENSOR, arguments + (value.dtype,) * untyped, obj=None if is_parameter else value)

    def save_parameter(self, value):
        self.save_reduce(REBUILD_PARAMETER, (value.detach(), value.requires_grad, OrderedDict()), obj=value)

    def save_dtype(self, value):
        self.save_name(Global("torch", str(value)))

    def save_device(self, value):
        self.save_reduce(Global("torch", "device"), (str(value),), obj=value)

    def save_layout(self, value):
        self.save_reduce(Global("torch.serialization", "_get_layout"), (str(value),), obj=value)

    def save_global(self, value, name=None):
        if not any(value is known for known in (Counter, OrderedDict, bytearray, bytes, codecs.encode, complex, set)):
            raise TypeError(f"cannot save {value!r}: only tensors, numbers, strings, lists, dicts and other plain values can be loaded again")
        super().save_global(value, name)

    def save_size(self, value):
        self.save_reduce(Global("torch", "Size"), (tuple(value),), obj=value)

    dispatch[Global] = save_name
    dispatch[Tensor] = save_tensor
    dispatch[nn.Parameter] = save_parameter
    dispatch[dtype], dispatch[device], dispatch[layout] = save_dtype, save_device, save_layout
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
EMPTY_LIST LIST APPEND APPENDS EMPTY_DICT DICT SETITEM SETITEMS EMPTY_SET ADDITEMS BINGET LONG_BINGET BINPUT LONG_BINPUT MEMOIZE
GLOBAL BINPERSID REDUCE BUILD""".split()
MOST_COPIED = 2**24  # Bytes, roughly.
MOST_NESTED = 100
MOST_DIMENSIONS = 64
MOST_EQUAL_HASHES = 64
ENTRY, OBJECT, TENSOR = 20, 80, 200  # What an entry of a dict or a set, another object and a small tensor count.


def size(numbers=()):
    """A `Size`, which is a tuple too and must not hide others."""
    if not all(isinstance(number, int) and abs(number) < 2**63 for number in numbers):
        raise pickle.UnpicklingError("a Size in a file can only have whole numbers of 64 bits")
    return Size(numbers)


def get_layout(name):
    if name not in KINDS:
        raise pickle.UnpicklingError(f"unknown layout in a file: {name}")
    return LAYOUTS[KINDS[name]]


# The Python version of the unpickler: the numbers in a file cannot make it reserve much memory, and it can
# leave out instructions.
class Reader(pickle._Unpickler):
    """Reads tensors and plain values, and refuses everything else, since a pickle can run any code."""

    dispatch = {getattr(pickle, name)[0]: pickle._Unpickler.dispatch[getattr(pickle, name)[0]] for name in PLAIN}

    def __init__(self, file, read):
        super().__init__(file)
        self.read_storage, self.storages, self.copied, self.tuples, self.hashes = read, {}, 0, {}, {}
        self.most = MOST_COPIED + 4 * len(file.getbuffer())  # Honest values are copied once or twice.

    def count(self, size):
        """A few bytes can ask for a copy of something large, or to compare it, again and again."""
        self.copied += size
        if self.copied > self.most:
            raise RuntimeError("the file would need too much memory or time. Tensors made with expand() are saved better as x.clone()")

    def weight(self, value):
        """How much work it is to hash `value` and to compare it."""
        if isinstance(value, tuple):
            return self.tuples.get(id(value), (1, 1 + len(value)))[1]
        if isinstance(value, (str, bytes)):
            return 1 + len(value) // 64
        return 1 + value.bit_length() // 64 if isinstance(value, int) else 1

    def check(self, keys):
        """Call this before a dict or a set gets these keys. If many have the same hash, each is compared with all others."""
        self.count(sum(map(self.weight, keys)))
        for key in keys:
            # Hashes of text are different in each process, and those of smaller whole numbers are the numbers.
            if isinstance(key, (tuple, float, complex)) or isinstance(key, int) and key.bit_length() > 60:
                same = self.hashes.setdefault(hash(key), [])
                if key not in same:
                    same.append(key)
                if len(same) > MOST_EQUAL_HASHES:
                    raise pickle.UnpicklingError("too many keys in the file have the same hash")

    def limited(load):
        """An instruction that makes a tuple. Python crashes when it hashes too many inside of each other, and a tuple
        that has another one twice, which has another one twice..., takes forever."""

        def call(self):
            load(self)
            made = self.stack[-1]
            depth = 1 + max((self.tuples.get(id(item), (1,))[0] for item in made if isinstance(item, tuple)), default=0)
            weight = 1 + sum(map(self.weight, made))
            if depth > MOST_NESTED or weight > self.most:
                raise pickle.UnpicklingError(f"more than {MOST_NESTED} tuples inside of each other, or huge ones, are not allowed in a file")
            if depth > 1 or weight > 1 + len(made):
                self.tuples[id(made)] = depth, weight, made  # Kept, so that no other tuple gets this id.

        return call

    for made in (pickle.TUPLE, pickle.TUPLE1, pickle.TUPLE2, pickle.TUPLE3):
        dispatch[made[0]] = limited(dispatch[made[0]])

    def target(self, *kinds):
        """What the next instruction changes. Others have methods with the same names: a tensor adds and copies."""
        if type(self.stack[-1]) not in kinds:
            raise pickle.UnpicklingError(f"a file cannot change a {type(self.stack[-1]).__name__} like this")
        return self.stack[-1]

    def fill(self, items):
        target = self.target(dict, OrderedDict, Counter)
        self.check(items[::2])
        for key, value in zip(items[::2], items[1::2]):
            target[key] = value

    def load_setitem(self):
        value, key = self.stack.pop(), self.stack.pop()
        self.fill([key, value])

    def load_setitems(self):
        self.fill(self.pop_mark())

    def load_dict(self):
        items = self.pop_mark()
        self.stack.append({})
        self.fill(items)

    def load_append(self):
        value = self.stack.pop()
        self.target(list).append(value)

    def load_appends(self):
        items = self.pop_mark()
        self.target(list).extend(items)

    def load_additems(self):
        items = self.pop_mark()
        self.check(items)
        self.target(set).update(items)

    def load_empty_set(self):
        self.count(OBJECT)
        self.stack.append(set())

    def load_build(self):
        """Only the attributes of an OrderedDict, where `state_dict` keeps its version numbers."""
        state = self.stack.pop()
        if type(self.stack[-1]) is not OrderedDict or type(state) is not dict:
            raise pickle.UnpicklingError(f"attributes of {type(self.stack[-1]).__name__} are not allowed in a file")
        self.check(state)
        self.count(ENTRY * len(state))
        vars(self.stack[-1]).update(state)

    dispatch.update({
        pickle.SETITEM[0]: load_setitem, pickle.SETITEMS[0]: load_setitems, pickle.DICT[0]: load_dict, pickle.APPEND[0]: load_append,
        pickle.APPENDS[0]: load_appends, pickle.ADDITEMS[0]: load_additems, pickle.BUILD[0]: load_build,
        pickle.EMPTY_SET[0]: load_empty_set,
    })

    def plain(self, create, *kinds):
        """`create`, only for arguments of these kinds, or equal to these strings."""

        def call(*data):
            if len(data) > len(kinds) or any(item != kind if isinstance(kind, str) else not isinstance(item, kind) for item, kind in zip(data, kinds)):
                raise pickle.UnpicklingError(f"unexpected arguments of {create.__name__} in a file")
            self.count(OBJECT)
            for item in data:
                if create in (set, Counter):
                    self.check(item)
                    self.count(ENTRY * len(item))
                elif hasattr(item, "__len__"):
                    self.count(len(item))
            return create(*data)

        return call

    def persistent_load(self, saved):
        _, kind, key, _, count = saved
        if not isinstance(key, str) or kind not in (*STORAGES.values(), UNTYPED) or not isinstance(count, int) or count < 0:
            raise pickle.UnpicklingError("unexpected storage in a file")
        if kind == UNTYPED:
            return key, count
        if key not in self.storages:
            self.storages[key] = Tensor._from_bytes(self.read_storage(key), kind, 0, [count], None)
        return self.storages[key]

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): self.plain(OrderedDict), ("collections", "Counter"): self.plain(Counter, dict),
            ("torch._utils", "_rebuild_tensor_v2"): self.rebuild,
            ("torch._utils", "_rebuild_tensor_v3"): self.rebuild_untyped,
            ("torch._utils", "_rebuild_parameter"): self.parameter,
            ("torch._utils", "_rebuild_sparse_tensor"): self.rebuild_sparse,
            ("torch.serialization", "_get_layout"): self.plain(get_layout, str),
            ("torch", "Size"): self.plain(size, (tuple, list)), ("torch", "device"): self.plain(device, str, int),
            ("_codecs", "encode"): self.plain(codecs.encode, str, "latin1"),
        }
        if module in ("builtins", "__builtin__"):
            allowed = {
                (module, "set"): self.plain(set, (list, tuple)), (module, "complex"): self.plain(complex, (int, float), (int, float)),
                (module, "bytearray"): self.plain(bytearray, (bytes, str), "latin1"), (module, "bytes"): self.plain(bytes, (bytes, tuple, list)),
            }
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
        if (module, name) == ("torch.storage", "UntypedStorage"):
            return UNTYPED
        if module == "torch" and name.endswith("Storage"):
            if name not in STORAGES:
                raise TypeError(f"the file has a tensor of a dtype that Rustorch does not have: torch.{name}")
            return STORAGES[name]
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(
                f"{module}.{name} is not allowed in a file, because it could run any code. Save model.state_dict(), not a whole model"
            )
        return allowed[module, name]

    def parameter(self, data, requires_grad, hooks):
        self.count(TENSOR)
        return nn.Parameter(data, requires_grad)

    def rebuild_sparse(self, kind, parts):
        self.count(TENSOR)
        count = 2 if kind == rt.sparse_coo else 3
        if not isinstance(kind, layout) or not isinstance(parts, tuple) or len(parts) not in (count + 1, count + 1 + (count == 2)):
            raise pickle.UnpicklingError("unexpected parts of a sparse tensor in the file")
        tensors, shape, coalesced = parts[:count], parts[count], parts[count + 1 :]
        if not all(isinstance(tensor, Tensor) for tensor in tensors) or type(shape) is not Size or len(shape) > MOST_DIMENSIONS:
            raise pickle.UnpicklingError("unexpected parts of a sparse tensor in the file")
        if count == 2 and tensors[0].dtype != "int64":
            raise pickle.UnpicklingError("the positions of a sparse tensor in the file must be int64")
        # Both check all positions.
        self.count(sum(tensor.numel() * tensor.itemsize for tensor in tensors))
        if count == 2:
            return rt.sparse_coo_tensor(*tensors, shape, is_coalesced=True if coalesced == (True,) else None)
        return rt.sparse_compressed_tensor(*tensors, shape, layout=kind)

    def rebuild_untyped(self, storage, offset, shape, strides, requires_grad, hooks, dtype, metadata=None):
        if not isinstance(storage, tuple) or list(map(type, storage)) != [str, int] or storage[1] < 0 or dtype not in DTYPES.values():
            raise pickle.UnpicklingError("unexpected storage in a file")
        key, size = storage
        count, rest = divmod(size, DTYPES[dtype].itemsize)
        if rest:
            raise pickle.UnpicklingError("a storage in the file ends inside a number")
        known = self.storages.get((key, dtype))
        if known is None:
            known = self.storages[key, dtype] = Tensor._from_bytes(self.read_storage(key), dtype, 0, [count], None)
        return self.rebuild(known, offset, shape, strides, requires_grad, hooks, metadata)

    def rebuild(self, storage, offset, shape, strides, requires_grad, hooks, metadata=None):
        """A part of a storage. As in PyTorch, tensors that were saved with one storage share it again."""
        if not isinstance(storage, Tensor) or not isinstance(offset, int) or not 0 <= offset < 2**63:
            raise pickle.UnpicklingError("unexpected storage in a file")
        if len(shape) > MOST_DIMENSIONS or len(strides) > MOST_DIMENSIONS or not all(isinstance(number, int) and 0 <= number < 2**63 for number in (*shape, *strides)):
            raise pickle.UnpicklingError("unexpected shape or strides of a tensor in the file")
        self.count(TENSOR + ENTRY * len(shape))
        shape, strides = list(shape), list(strides)
        repeated = [size > 1 and stride == 0 for size, stride in zip(shape, strides)]
        result = storage._part(offset, [1 if repeat else size for size, repeat in zip(shape, repeated)], [stride or 1 for stride in strides])
        if any(repeated):
            self.count(math.prod(shape))
            result = result.expand(*shape)
        # PyTorch saves the numbers of a conjugate or negative view as they are, with a note.
        notes = {name for name, value in (metadata or {}).items() if value}
        if notes - {"conj", "neg"}:
            raise pickle.UnpicklingError(f"the file has a tensor with the unknown property {', '.join(map(str, notes))}")
        result = result.conj() if "conj" in notes else result
        result = -result if "neg" in notes else result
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
        # Before anything is read, because a small file could become huge.
        # Some versions of Python reserve the compressed size before they look at the data.
        if any(entry.compress_type != zipfile.ZIP_STORED or entry.compress_size != entry.file_size for entry in archive.infolist()):
            raise RuntimeError("the file is compressed, which rustorch.save and torch.save never do")
        # Some versions of Python 3.9 to 3.12 do not notice this. The data ends where the list of contents starts.
        if sum(entry.file_size for entry in archive.infolist()) > archive.start_dir:
            raise RuntimeError("parts of the file overlap, so that it would need much more memory than its size")
        names = [name for name in archive.namelist() if name.count("/") == 1 and name.endswith("/data.pkl")]
        if len(names) != 1:
            raise RuntimeError("the file has no data.pkl, so it is not a file of torch.save")
        folder = names[0].split("/")[0]
        if f"{folder}/byteorder" in archive.namelist() and archive.read(f"{folder}/byteorder").decode() != sys.byteorder:
            raise RuntimeError("the file was saved on a computer with another byte order")
        return Reader(io.BytesIO(archive.read(names[0])), lambda key: archive.read(f"{folder}/data/{key}")).load()
