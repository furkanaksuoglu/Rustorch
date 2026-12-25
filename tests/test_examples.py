"""The example script and the code in the README must keep working."""

import pathlib
import re
import runpy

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
