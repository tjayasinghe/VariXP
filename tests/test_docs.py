"""The Python examples in the documentation must run. They use the stars that come with VariXP."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import varixp

DOCS = Path(__file__).parents[1] / "docs"
BLOCK = re.compile(r"(<!-- needs download -->\n)?```python\n(.*?)```", re.DOTALL)
PAGES = sorted(p for p in DOCS.rglob("*.md") if "```python" in p.read_text("utf-8"))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_examples_run(page, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("An example asked for the network. Mark it with 'needs download'.")

    monkeypatch.setattr("socket.socket.connect", refuse)
    monkeypatch.chdir(tmp_path)
    text, names = page.read_text("utf-8"), {"vx": varixp}
    for block in BLOCK.finditer(text):
        needs_download, code = block.groups()
        line = text[: block.start(2)].count("\n")
        where = compile("\n" * line + code, str(page), "exec")  # errors then name the right line
        if not needs_download:
            exec(where, names)
    plt.close("all")
