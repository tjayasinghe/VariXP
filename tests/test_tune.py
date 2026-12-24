"""The "Tune a star" page of the documentation: its own arithmetic must give VariXP's numbers."""

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
PAGE = ROOT / "docs" / "extra" / "tune"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


@pytest.fixture(scope="module")
def tune():
    spec = importlib.util.spec_from_file_location("tune", ROOT / "scripts" / "tune.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_node
@pytest.mark.parametrize("key", ["contact-binary", "quiet-star"])
def test_the_page_repeats_varixp(tune, key, tmp_path):
    star, result = tune.analyse(key)
    data = tmp_path / "stars.js"
    tune.write([tune.pack_star(key, star, result)], data)
    worst = tune.differences(key, star, result, data)
    assert max(worst[k] for k in ("curve", "band", "spectrum")) < 2e-4
    assert worst["points"] < 1e-3
    assert max(worst[k] for k in ("errors", "interval", "rejected")) < 1e-2


def test_packing_keeps_five_digits(tune):
    import base64

    def unpack(a):
        x = np.frombuffer(base64.b64decode(a["data"]), "<i2").reshape(a["shape"]) * a["scale"]
        return np.exp(x + a["shift"]) if a.get("log") else x

    values = np.random.default_rng(0).normal(size=(7, 5)) * 1e-16
    assert np.abs(unpack(tune.pack(values)) - values).max() < 2e-5 * np.abs(values).max()
    wide = np.geomspace(1e-3, 1e3, 50)
    assert unpack(tune.pack(wide, log=True)) == pytest.approx(wide, rel=5e-4)
    assert not unpack(tune.pack(np.zeros(3))).any()
    with pytest.raises(ValueError, match="finite"):
        tune.pack([1.0, np.nan])


def test_the_published_page_is_complete(tune):
    data = tune.read(PAGE / "stars.js")
    assert [s["key"] for s in data["stars"]] == list(tune.STARS)
    assert [s["verdict"]["supported"] for s in data["stars"]] == [True] * 4 + [False]
    for star in data["stars"]:
        known, arrays = tune.STARS[star["key"]], star["arrays"]
        assert star["source_id"] == str(known["source_id"])
        assert (star["name"], star["text"]) == (known["name"], known["text"])
        assert star["code"] == tune.code(star["key"])
        assert arrays["pwl"]["shape"][1] == len(star["time"]) == len(star["used"])
        assert arrays["draws"]["shape"][1:] == arrays["coefficients"]["shape"]
    assert "ESA/Gaia/DPAC" in data["credit"]


def test_the_script_finds_every_element():
    html, script = ((PAGE / name).read_text("utf-8") for name in ("index.html", "page.js"))
    wanted = set(re.findall(r'\$\("([\w-]+)"\)', script))
    assert wanted and wanted <= set(re.findall(r'\bid="([\w-]+)"', html))


@needs_node
@pytest.mark.parametrize("name", ["tune.js", "page.js"])
def test_the_scripts_parse(name):
    subprocess.run(["node", "--check", str(PAGE / name)], check=True)
