# VariXP

Time-resolved spectroscopy with Gaia DR4 epoch BP/RP (XP) spectra. Give it a star, and it shows how
the star's spectrum changes, in physical units, and tests whether the change of colour is real.

![A 0.24-day eclipsing binary](docs/gallery/eclipsing_binary.gif)

Status: early development. Results are checked on real stars (below), but the interface may change.

## Try it now, without downloading data

```
uv sync --python 3.12
uv run python examples/quickstart.py
```

This finds the period of an eclipsing binary, fits it, and writes a figure and an HTML report to
`out/`. It uses small files that come with the repository.

## Analyse any star

Predicting epoch spectra needs ESA's calibration file (1.9 GB, once). Point VariXP to a copy, or
let it download one:

```
uv run varixp calibration --set path/to/xp_epoch_calibration_dr4.h5
uv run varixp calibration --download
```

Then, from the command line or from Python:

```
uv run varixp report 203551385701760
uv run varixp period 203551385701760
```

```python
import varixp as vx

star = vx.load("Gaia DR4 203551385701760")
star.quality()  # what was kept, what was dropped, and why
star.lightcurves(["SDSS g", "SDSS r", (750, 900)])
star.periodogram()  # in brightness and in colour

result = star.fit()  # period and eclipses from the DR4 catalogue
result = star.fit(vx.Periodic(0.2405))  # or your own: Eclipses, Template, Smooth, States
result.verdict
result.spectrum(phase=0.0)  # W m-2 nm-1, with a 68% interval
result.depth_spectrum()
result.dashboard("star.pdf")
result.animate("star.gif")
result.report("star.html")  # one file that opens offline
```

Spectra come from the Gaia Archive. If it does not answer within 45 seconds, VariXP reads ESA's bulk
files, which hold stars brighter than G = 16.

## What it draws

| RR Lyrae pulsation | A 1% colour change at G = 10 |
|---|---|
| ![RR Lyrae](docs/gallery/rr_lyrae.png) | ![Bright binary](docs/gallery/bright_binary.png) |
| **Eclipsing binary** | **Constant star: no detection** |
| ![Eclipsing binary](docs/gallery/eclipsing_binary.png) | ![Quiet star](docs/gallery/quiet_star.png) |

## How it works

DR4 epoch spectra are only partly calibrated: each transit has its own wavelength sampling and
response. VariXP never compares them directly. It predicts every transit from one steady spectrum,
the instrument response from GaiaXPy, and a smooth change in time and wavelength, and fits BP and
RP together with one brightness for each transit.

A colour change is called *supported* only if it predicts visits left out of the fit better than all
of 99 repeats with shuffled visit times. Each repeat chooses its settings again. The gain must also
survive leaving out any one CCD strip. Unsupported results are labelled on every figure.

## Checks on real data

| Check | Result |
|---|---|
| Archive, bulk and local files | identical for the test star |
| False detections: 60 stars*, 3 random periods each | 0 of 180 (threshold 1%) |
| 1% colour slope added to the same 60 stars | found in 83% of bright, 75% of middling and 33% of faint stars (brightness thirds) |
| 3% colour slope added to the same stars | found in 87%, 100% and 100%; median amplitude 94 to 99% of the truth |
| 68% intervals on those slopes | contain the truth in 70% (1% slope) and 62% (3% slope) of trials |
| Colour scatter of quiet stars, 400–500 against 750–900 nm | 6.5 mmag at G ≈ 11.5, 14.8 mmag at G ≈ 14.5 |
| Calibrated spectra against ESA's DR3 mean spectra, 42 stars | level within 0.5% (scatter), average shape within about 1% from 440 to 950 nm |

\* Picked at random and never used to develop the detection test. Some may be among the 179 stars that
measured the instrument's noise.

## Known limits

- **Bright stars** (about G < 11): calibrated spectra show a false spike near 640 nm of about 10%,
  where BP hands over to RP. GaiaXPy's own matrices give 11 to 19%.
- **Red stars**: single spectra differ from DR3 by 5 to 15% below 620 nm. The cause is not known.
- **Total depth** of a change that is equal at all wavelengths relies on the brightness scale. It is
  tied to G photometry when that is available, and the result says so when it is not.
- **Strong changes in bright stars**: 68% intervals are too narrow. They held the truth in 43% of
  23 trials with a 3% slope.
- **Slow trends** (`Smooth`): shuffled visits cannot imitate slow calibration drift. Be careful.
- An eclipse depth is the light lost, not the spectrum of one star.
- ESA lists known issues with DR4 epoch data. Check them before publishing.

## Credits

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data
Processing and Analysis Consortium (DPAC), and the GaiaXPy package. Please cite both, and
[VariXP](CITATION.cff). BSD 3-clause licence.
