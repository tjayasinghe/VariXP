"""Analyse an eclipsing binary from the files in this repository. Needs no download.

Run from the repository folder: python examples/quickstart.py
"""

from pathlib import Path

import varixp as vx

DATA = Path(__file__).parents[1] / "tests" / "data"
OUT = Path("out")
OUT.mkdir(exist_ok=True)

star = vx.Source(
    vx.io.read_epochs(DATA / "showcase.parquet"),
    calibration=DATA / "calibration_mini.h5",
    use_archive=False,  # stay offline: no catalogue period and no G photometry
)
print(star.quality())

search = star.periodogram()
period = 2 / search.best_frequency  # two eclipses per orbit
print(f"Orbital period: {period:.6f} d")

result = star.fit(star.periodic(period))
print(result.verdict)

result.dashboard(OUT / "eclipse.png")
print("Report:", result.report(OUT / "eclipse.html"))
