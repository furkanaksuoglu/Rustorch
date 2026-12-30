"""Saving and loading safetensors files, compared with the official package."""

import math
import os
import pathlib
import struct

import pytest
import rustorch
import rustorch.nn
from rustorch.safetensors import load_file, save_file
from test_nn_parity import network

# Written by the official safetensors 0.8.0 with PyTorch 2.9.1, from the values below.
OFFICIAL = (
    b'h\x01\x00\x00\x00\x00\x00\x00'
    b'{"n":{"dtype":"I64","shape":[2],"data_offsets":[0,16]},'
    b'"d":{"dtype":"F64","shape":[],"data_offsets":[16,24]},'
    b'"b.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[24,32]},'
    b'"e":{"dtype":"F32","shape":[2,0],"data_offsets":[32,32]},'
    b'"q\\"\\\\\\n\\u0001\xc3\xa9/\xf0\x9f\x98\x80":{"dtype":"F32","shape":[1],"data_offsets":[32,36]},'
    b'"a":{"dtype":"BOOL","shape":[3],"data_offsets":[36,39]}}'
    b'\xfe\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x00\x00\x01\x00\x00\x9a\x99\x99\x99\x99\x99\xb9?\x00\x00\xc0?\x00\x00\x00\x80\x00\x00@@\x01\x00\x01'
)
VALUES = {
    "b.weight": ([1.5, -0.0], [1, 2], "float32"),
    "a": ([True, False, True], [3], "bool"),
    "n": ([-2, 2**40], [2], "int64"),
    "d": ([0.1], [], "float64"),
    "e": ([], [2, 0], "float32"),
    'q"\\\n\x01é/😀': ([3.0], [1], "float32"),
}


def tensors():
    return {name: rustorch.Tensor(data, shape, dtype=dtype) for name, (data, shape, dtype) in VALUES.items()}


def describe(loaded):
    return {name: (repr(tensor._values), tensor.shape, tensor.dtype) for name, tensor in loaded.items()}


def file(header, data=b""):
    header = header.encode() if isinstance(header, str) else header
    return struct.pack("<Q", len(header)) + header + data


def entry(name="x", dtype="F32", shape="[1]", offsets="[0,4]"):
    return f'"{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":{offsets}}}'


def test_writes_the_same_bytes_as_the_official_package(tmp_path):
    save_file(tensors(), tmp_path / "model.safetensors")
    assert (tmp_path / "model.safetensors").read_bytes() == OFFICIAL
    save_file({}, str(tmp_path / "empty"))
    assert (tmp_path / "empty").read_bytes() == file("{}      ")
    assert load_file(tmp_path / "empty") == {}


def test_reads_the_official_file(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(OFFICIAL)
    loaded = load_file(path)
    assert describe(loaded) == describe(tensors())
    assert list(loaded)[0] == "n" and not any(tensor.requires_grad for tensor in loaded.values())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_saving_a_model(tmp_path, dtype):
    path = tmp_path / "model.safetensors"
    rustorch.manual_seed(1)
    first, second = network(rustorch, dtype), network(rustorch, dtype)
    save_file(first.state_dict(), path)
    x = rustorch.rand(3, 2, dtype=dtype)
    assert first(x).tolist() != second(x).tolist()
    second.load_state_dict(load_file(path))
    assert first(x).tolist() == second(x).tolist()


def test_views_parameters_and_many_elements(tmp_path):
    base = rustorch.rand(200, 101)
    values = {"part": base[3:, 5:7], "turned": base.transpose(0, 1), "parameter": rustorch.nn.Parameter(base), "same": base}
    save_file(values, tmp_path / "x")
    loaded = load_file(tmp_path / "x")
    assert all(loaded[name].tolist() == value.tolist() for name, value in values.items())


def test_special_values(tmp_path):
    data = [math.nan, math.inf, -math.inf, 5e-324, 1.7976931348623157e308]
    save_file({"x": rustorch.Tensor(data, [5], dtype="float64")}, tmp_path / "x")
    assert repr(load_file(tmp_path / "x")["x"]._values) == repr(data)


def test_other_valid_headers(tmp_path):
    path = tmp_path / "x"
    header = ' { "__metadata__" : { "format" : "pt" } ,\n "\\u0061\\ud83d\\ude00\\/" : { "shape" : [ 1 , 1 ] , "data_offsets" : [ 4 , 8 ] , "dtype" : "F32" } , ' + entry("b") + "}"
    path.write_bytes(file(header, struct.pack("<ff", 1, 2)))
    loaded = load_file(path)
    assert {name: tensor.tolist() for name, tensor in loaded.items()} == {"b": [1.0], "a😀/": [[2.0]]}


DATA = bytes(4)
BAD = {
    "empty": b"",
    "short": bytes(7),
    "length": struct.pack("<Q", 99) + b"{}",
    "huge_length": struct.pack("<Q", 2**64 - 1) + b"{}",
    "not_utf8": file(b'{"\xff":1}'),
    "no_header": file(""),
    "list": file("[]"),
    "unclosed": file("{"),
    "text_after": file("{}x"),
    "comma": file("{" + entry() + ",}", DATA),
    "twice": file("{" + entry() + "," + entry(offsets="[4,8]") + "}", DATA * 2),
    "no_dtype": file('{"x":{"shape":[1],"data_offsets":[0,4]}}', DATA),
    "field": file('{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"y":1}}', DATA),
    "negative": file("{" + entry(shape="[-1]") + "}", DATA),
    "leading_zero": file("{" + entry(shape="[01]") + "}", DATA),
    "fraction": file("{" + entry(shape="[1.0]") + "}", DATA),
    "big_number": file("{" + entry(shape="[99999999999999999999999]") + "}", DATA),
    "big_shape": file("{" + entry(shape="[4294967296,4294967296]") + "}", DATA),
    "claims_much": file("{" + entry(shape="[1099511627776]", offsets="[0,4398046511104]") + "}", DATA),
    "one_offset": file("{" + entry(offsets="[4]") + "}", DATA),
    "backwards": file("{" + entry(offsets="[4,0]") + "}", DATA),
    "wrong_size": file("{" + entry(offsets="[0,3]") + "}", DATA),
    "gap": file("{" + entry(offsets="[4,8]") + "}", DATA * 2),
    "overlap": file("{" + entry() + "," + entry("y") + "}", DATA),
    "data_missing": file("{" + entry() + "}", bytes(3)),
    "data_left": file("{" + entry() + "}", bytes(5)),
    "unsupported": file("{" + entry(dtype="C32", offsets="[0,8]") + "}", bytes(8)),
    "escape": file('{"\\x":1}'),
    "half_pair": file('{"\\ud83d":1}'),
    "wrong_pair": file('{"\\ud83d\\u0061":1}'),
    "hex": file('{"\\u+123":1}'),
    "control": file('{"\n":1}'),
}


@pytest.mark.parametrize("name", BAD)
def test_wrong_files(tmp_path, name):
    (tmp_path / "x").write_bytes(BAD[name])
    with pytest.raises(ValueError, match="safetensors file|unsupported dtype C32"):
        load_file(tmp_path / "x")


def test_a_failed_save_keeps_the_old_file(tmp_path):
    path = tmp_path / "x"
    save_file(tensors(), path)
    with pytest.raises(ValueError, match="reserved"):
        save_file({"__metadata__": rustorch.rand(1)}, path)
    for wrong in ({"a": 1}, {1: rustorch.rand(1)}):
        with pytest.raises(TypeError):
            save_file(wrong, path)
    assert path.read_bytes() == OFFICIAL
    (tmp_path / "folder").mkdir()
    with pytest.raises(OSError):
        save_file(tensors(), tmp_path / "folder")
    assert sorted(item.name for item in pathlib.Path(tmp_path).iterdir()) == ["folder", "x"]


def test_replacing_files(tmp_path):
    path = tmp_path / ("m" * (250 if os.name == "posix" else 50))  # Windows limits whole paths.
    save_file({}, path)
    if os.name == "posix":
        path.chmod(0o600)
        (tmp_path / "link").symlink_to(path)
        save_file(tensors(), tmp_path / "link")
        assert (tmp_path / "link").is_symlink() and path.stat().st_mode & 0o777 == 0o600
    save_file(tensors(), path)
    assert path.read_bytes() == OFFICIAL
    path.chmod(0o400)
    with pytest.raises(PermissionError):
        save_file({}, path)
    assert path.read_bytes() == OFFICIAL
    path.chmod(0o600)  # Otherwise Windows cannot delete it.


def test_device(tmp_path):
    save_file({}, tmp_path / "x")
    assert load_file(tmp_path / "x", device="cpu") == load_file(tmp_path / "x", "cpu") == {}
    with pytest.raises(ValueError, match="cuda"):
        load_file(tmp_path / "x", device="cuda")


def test_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_file(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError):
        save_file({}, tmp_path / "nothing" / "x")
