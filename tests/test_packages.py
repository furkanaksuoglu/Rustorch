"""What must never be published, and what macOS 27 cannot load."""

import io
import struct
import tarfile
import zipfile

import pytest

from scripts.ci.packages import check


def source(folder, *names, content=b""):
    path = folder / "rustorch-0.1.0.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            entry = tarfile.TarInfo(f"rustorch-0.1.0/{name}")
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
    return path


def wheel(folder, strings, *names, text=b""):
    """A macOS library with one command: the names start at `strings`."""
    library = struct.pack("<8I", 0xFEEDFACF, 0, 0, 6, 1, 24, 0, 0) + struct.pack("<6I", 2, 24, 0, 0, strings, 0) + text
    path = folder / "rustorch-0.1.0-cp39-abi3-macosx_11_0_arm64.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("rustorch/rustorch.abi3.so", library)
        for name in names:
            archive.writestr(name, "")
    return path


def test_source_package(tmp_path):
    check(source(tmp_path, "PKG-INFO", "Cargo.toml", "src/lib.rs", "src/python/layers.py"))
    for name in ["WHAT_WE_BUILT.md", "logs/runtime/x.json", "src/notes.md", "examples/gpt.py"]:
        with pytest.raises(ValueError, match="Unexpected files"):
            check(source(tmp_path, "PKG-INFO", name))


def test_macos_library(tmp_path):
    check(wheel(tmp_path, 4096, "rustorch/__init__.py", "rustorch-0.1.0.dist-info/METADATA"))
    with pytest.raises(ValueError, match="Unexpected files"):
        check(wheel(tmp_path, 4096, "rustorch/notes.md"))
    with pytest.raises(ValueError, match="macOS 27"):
        check(wheel(tmp_path, 4100))


def test_names_of_users(tmp_path):
    for text in (b"/Users/runner/work/lib.rs", rb"C:\Users\runneradmin\.cargo\lib.rs", b"/home/runner/.cargo/lib.rs", b"/rustc/1/lib.rs"):
        check(wheel(tmp_path, 4096, text=b"\0" + text + b"\0"))
        check(source(tmp_path, "src/lib.rs", content=text))
    for text in (b"/Users/somebody/code/lib.rs", rb"C:\Users\SOMEBO~1\lib.rs", b"/home/runner2/.cargo/lib.rs", "/Users/Some Bodyğ/lib.rs".encode()):
        for package in (wheel(tmp_path, 4096, text=b"\0" + text + b"\0"), source(tmp_path, "src/lib.rs", content=text)):
            with pytest.raises(ValueError, match="folder of a user"):
                check(package)
