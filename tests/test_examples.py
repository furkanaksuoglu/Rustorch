"""The example script and the code in the README must keep working."""

import gzip
import io
import pathlib
import re
import runpy
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).parents[1]


def test_classifier(tmp_path, capsys):
    path = tmp_path / "classifier.safetensors"
    runpy.run_path(str(ROOT / "examples" / "classifier.py"))["main"](path)
    trained, new, loaded = map(float, re.findall(r"([\d.]+)%", capsys.readouterr().out))
    assert path.exists()
    assert trained == loaded > 95 > new


def test_readme(tmp_path, monkeypatch):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    [code] = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    monkeypatch.chdir(tmp_path)
    names = {}
    exec(code, names)
    assert names["loss"].item() < 0.1
    assert (tmp_path / "classifier.safetensors").exists()


def test_gpt(tmp_path, capsys):
    text, model = tmp_path / "text.txt", tmp_path / "gpt.safetensors"
    text.write_text("to be, or not to be: that is the question.\n" * 30, encoding="utf-8")
    main = runpy.run_path(str(ROOT / "examples" / "gpt.py"))["main"]
    options = ["--text", str(text), "--letters", "60"]
    main([*options, "--steps", "15", "--save", str(model)])
    trained = capsys.readouterr().out
    assert float(re.search(r"loss on new text: ([\d.]+)", trained)[1]) < 2.5  # Guessing gives 2.8.
    main([*options, "--load", str(model)])
    written = capsys.readouterr().out
    text.write_text("short", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(options)
    text.write_text("to be, or not to be: that is the question.\n", encoding="utf-8")
    assert len(written) == 62 and set(written) <= set(text.read_text(encoding="utf-8"))


def test_cnn(tmp_path, capsys, monkeypatch):
    """With invented pictures: a bright bar in one of ten places."""
    folder, model = tmp_path / "mnist", tmp_path / "cnn.safetensors"
    folder.mkdir()
    for name, count in (("train", 640), ("t10k", 100)):
        labels = bytes(index * 7 % 10 for index in range(count))
        rows = [bytes(200 if column // 2 == label + 2 else index % 50 for column in range(28)) for index, label in enumerate(labels)]
        (folder / f"{name}-images-idx3-ubyte.gz").write_bytes(gzip.compress(bytes(16) + b"".join(row * 28 for row in rows)))
        (folder / f"{name}-labels-idx1-ubyte.gz").write_bytes(gzip.compress(bytes(8) + labels))
    main = runpy.run_path(str(ROOT / "examples" / "cnn.py"))["main"]
    options = ["--folder", str(folder), "--save", str(model)]
    main([*options, "--epochs", "4"])
    assert float(re.search(r"([\d.]+)% right", capsys.readouterr().out)[1]) > 90  # Guessing gives 10%.
    assert model.exists()
    (folder / "t10k-labels-idx1-ubyte.gz").write_bytes(gzip.compress(bytes(8) + labels[1:]))
    with pytest.raises(SystemExit):
        main(options)
    assert "do not belong together" in capsys.readouterr().err

    # The download, without a network: a wrong or damaged answer must not be saved.
    files = {path.name: path.read_bytes() for path in folder.iterdir()}
    files["t10k-labels-idx1-ubyte.gz"] = gzip.compress(bytes(8) + labels)
    options[1] = str(tmp_path / "new" / "mnist")
    first = files["train-images-idx3-ubyte.gz"]
    for wrong in (b"<html>", first[:-20], first[:20] + bytes(20) + first[40:]):
        monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(wrong))
        with pytest.raises(SystemExit):
            main(options)
        assert not pathlib.Path(options[1]).exists()
    addresses = []

    def answer(url, timeout):
        addresses.append(url)
        return io.BytesIO(files[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(urllib.request, "urlopen", answer)
    for _ in range(2):  # The second time, the files are there.
        main([*options, "--epochs", "1"])
    assert len(addresses) == 4 and all(url.startswith("https://") for url in addresses)
