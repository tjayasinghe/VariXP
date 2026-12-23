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
uv run varixp report 4285195248971297920 --smooth  # no period: an outburst or a slow change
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
result.local_spectra()  # the whole spectrum through time, when lines or bands change
result.dashboard("star.pdf")
result.animate("star.gif")
result.report("star.html")  # one file that opens offline
```

Spectra come from the Gaia Archive. If it does not answer within 45 seconds, VariXP reads ESA's bulk
files, which hold stars brighter than G = 16.

Two situations need a choice from you, and VariXP warns about both:

- **Lines or bands change.** The colour model is smooth in wavelength, so it cannot follow them. Use
  `local_spectra`, which refits the spectrum from the transits near each date or phase. The dashboard
  and the time-lapse of a star without a period do this by themselves.
- **A deep dip.** ESA's sample masks can remove the event itself. Repeat with
  `vx.load(source_id, dpac_masks=False)` or `--ignore-dpac-masks`, and describe a short dip with
  `vx.States`, not `vx.Smooth`.

## What it draws

| RR Lyrae pulsation | A 1% colour change at G = 10 |
|---|---|
| ![RR Lyrae](docs/gallery/rr_lyrae.png) | ![Bright binary](docs/gallery/bright_binary.png) |
| **Eclipsing binary** | **Constant star: no detection** |
| ![Eclipsing binary](docs/gallery/eclipsing_binary.png) | ![Quiet star](docs/gallery/quiet_star.png) |
| **Cepheid** | **Symbiotic star in outburst** |
| ![Cepheid](docs/gallery/cepheid.png) | ![Outburst](docs/gallery/outburst.png) |

The same outburst, as calibrated spectra through time:

![Spectra of the outburst](docs/gallery/outburst_spectra.png)

## How it works

DR4 epoch spectra are only partly calibrated: each transit has its own wavelength sampling and
response. VariXP never compares them directly. It predicts every transit from one steady spectrum,
the instrument response from GaiaXPy, and a smooth change in time and wavelength, and fits BP and
RP together with one brightness for each transit.

A colour change is called *supported* only if it predicts visits left out of the fit better than all
of 99 repeats with shuffled visit times. Each repeat chooses its settings again. The gain must also
survive leaving out any one CCD strip. Unsupported results are labelled on every figure.

## Published results, repeated

`python scripts/benchmarks.py` downloads three stars and compares VariXP with published work.

| Star | Compared with | Result |
|---|---|---|
| Cepheid 2020938380858128896 | Gaia's own photometry | measured change / VariXP: 1.000 ± 0.002 in G, 1.000 ± 0.003 in RP, 1.013 ± 0.004 in BP, 1.04 ± 0.01 in BP − RP; scatter 2 to 4 mmag |
| Symbiotic star 4285195248971297920 | the recipe in [DPAC's XP paper](https://arxiv.org/abs/2612.18888), run on the same spectra | medians agree within 0.3%, scatter 1 to 2%, from 550 to 980 nm (630 to 680 nm not compared); TiO bands span the same range of depth |
| Dip star 420785642573832576 | dust slopes in [Wolk & Guillochon](https://arxiv.org/abs/2612.21476) | 0.24 (0.11 to 0.43) against 0.22 ± 0.19; 0.78 (0.54 to 0.98) against 0.87 ± 0.28 (0.51 ± 0.24 with the red edge); 1.25 (0.92 to 1.63) against 1.33 ± 0.56 |

- The Cepheid's change in BP is 1.3% smaller than the photometry gives, which makes its colour change
  4% too small. The cause is not known.
- In the symbiotic star, Hα over continuum runs from 1.6 to 4.9 here and from 2.0 to 5.0 with the
  DPAC recipe. The lines differ most when they are weak.
- VariXP does not call the dip star's colour change *supported* (p = 0.1). Each state of the dip was
  seen in one visit, so it cannot be tested on visits left out of the fit.

## Checks on real data

| Check | Result |
|---|---|
| Archive, bulk and local files | identical for the test star |
| False detections: 60 stars*, 3 random periods each | 0 of 180 (threshold 1%) |
| 1% colour slope added to the same 60 stars, 600 trials | found in 83% of trials in bright, 82% in middling and 30% in faint stars (brightness thirds) |
| 3% colour slope added to the same stars, 600 trials | found in 88%, 100% and 99% |
| Size of those slopes | median 99 to 100% of the truth |
| Intervals on those slopes, 480 fresh trials | the 68% interval held the truth in 66%, the 95% interval in 93% |
| Colour scatter of quiet stars, 400–500 against 750–900 nm | 6.5 mmag at G ≈ 11.5, 14.8 mmag at G ≈ 14.5 |
| Calibrated spectra against ESA's DR3 mean spectra, 42 stars | level within 0.5% (scatter), average shape within about 1% from 440 to 950 nm |

\* Picked at random and never used to develop the detection test. Some may be among the 179 stars that
measured the instrument's noise. Other trials with the same stars set how much intervals are widened
(10%) when VariXP chooses its own settings.

## Known limits

- **Bright stars** (about G < 11): calibrated spectra show a false spike near 640 nm of about 10%,
  where BP hands over to RP. GaiaXPy's own matrices give 11 to 19%.
- **Red stars**: single spectra differ from DR3 by 5 to 15% below 620 nm. The cause is not known.
- **Total depth** of a change that is equal at all wavelengths relies on the brightness scale. It is
  tied to G photometry when that is available, and the result says so when it is not.
- **Slow trends** (`Smooth`): shuffled visits cannot imitate slow calibration drift. Be careful. The
  curve can also overshoot next to a short, deep dip. VariXP warns when it misses whole visits.
- **States seen in one visit**: 68% intervals are too wide. They held the truth in 78 to 96% of 245
  trials.
- An eclipse depth is the light lost, not the spectrum of one star.
- ESA lists known issues with DR4 epoch data. Check them before publishing.

## Credits

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data
Processing and Analysis Consortium (DPAC), and the GaiaXPy package. Please cite both, and
[VariXP](CITATION.cff). BSD 3-clause licence.
