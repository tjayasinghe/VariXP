"""Two real stars that come with VariXP, to try it and to test it without any download."""

from __future__ import annotations

import json
from pathlib import Path

from .io import cache, read_epochs
from .source import Source

FOLDER = Path(__file__).parent / "data" / "sample"
SAMPLES = ("eclipsing binary", "quiet star")


def sample(name: str = "eclipsing binary") -> Source:
    """A real star that comes with VariXP. It needs no calibration file and no internet.

    * ``"eclipsing binary"``: Gaia DR4 203551385701760, G = 13.4, a contact binary: two
      stars that touch and circle each other in 5.8 hours.
    * ``"quiet star"``: Gaia DR4 288832256435328, G = 13.7, whose colour does not change. Use it to
      see what "no change" looks like.

    The spectra, photometry and catalogue values are those of the Gaia Archive. Only the model
    atmospheres and the dust map, for temperatures and radii, are downloaded when first needed.

    Credit: ESA/Gaia/DPAC, licence CC BY-NC 3.0 IGO, so not for commercial use.
    """
    if name not in SAMPLES:
        raise ValueError(f"There is no sample {name!r}. Choose from: {', '.join(SAMPLES)}.")
    stem = name.replace(" ", "_")
    known = json.loads((FOLDER / f"{stem}.json").read_text("utf-8"))
    star = Source(
        read_epochs(FOLDER / f"{stem}_spectra.parquet"),
        known["source_id"],
        calibration=FOLDER / "calibration.h5",
        use_archive=False,
    )
    # What the Archive would have answered.
    star.summary, star.variability = known["summary"], known["variability"]
    star.neighbours = known["neighbours"]
    star.infrared, star.esa_parameters = known["infrared"], known["esa_parameters"]
    star.photometry = cache.read_frame(FOLDER / f"{stem}_photometry.parquet")
    star.mean_spectrum = cache.read_frame(FOLDER / f"{stem}_mean.parquet")
    return star
