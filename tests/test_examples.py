"""The example script and the code in the README must keep working."""

import pathlib
import re
import runpy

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
