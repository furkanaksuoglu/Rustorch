"""Check the files in a folder before they are published: only our code, and importable on new versions of macOS."""

import argparse
import re
import struct
import tarfile
import zipfile
from pathlib import Path

SOURCE = re.compile(r"src/[\w/]+\.(rs|py)|Cargo\.(toml|lock)|pyproject\.toml|PKG-INFO|README\.md|LICENSE-(APACHE|MIT)")
WHEEL = re.compile(r"rustorch/(__init__\.py|rustorch(\.abi3)?\.(so|pyd))|rustorch-[\w.]+\.dist-info/.+")
SYMBOL_TABLE = 2


def strings_aligned(library):
    """macOS 27 does not load a library whose names (the string table) do not start at a multiple of 8 bytes, and
    some versions of Apple's linker write such files."""
    magic, *_, commands, _, _, _ = struct.unpack_from("<8I", library)
    if magic != 0xFEEDFACF:
        raise ValueError("Not a 64-bit macOS library")
    at = 32
    for _ in range(commands):
        command, size = struct.unpack_from("<2I", library, at)
        if command == SYMBOL_TABLE:
            return struct.unpack_from("<I", library, at + 16)[0] % 8 == 0
        at += size
    raise ValueError("No symbol table")


def check(path):
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path) as archive:
            names = [name.partition("/")[2] for name in archive.getnames()]
        unknown = [name for name in names if not SOURCE.fullmatch(name)]
    else:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            unknown = [name for name in names if not WHEEL.fullmatch(name)]
            for name in names:
                if "macosx" in path.name and name.endswith(".so") and not strings_aligned(archive.read(name)):
                    raise ValueError(f"macOS 27 cannot load {name} in {path.name}")
    if unknown or not names:
        raise ValueError(f"Unexpected files in {path.name}: {unknown[:5]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, required=True)
    options = parser.parse_args()
    paths = sorted(options.folder.iterdir())
    if len(paths) != options.count:
        raise ValueError(f"Expected {options.count} packages, not {[path.name for path in paths]}")
    for path in paths:
        check(path)
        print("OK", path.name)


if __name__ == "__main__":
    main()
