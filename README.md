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
uv run varixp parameters 6275814115655025024 --cycle  # temperature, dust, radius, luminosity
uv run varixp binary 2205311401215067904  # both stars of an eclipsing binary (WX Cep)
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
star.esa_mean()  # ESA's own mean spectrum, to check against
result.local_spectra()  # the whole spectrum through time, when lines or bands change
result.dashboard("star.pdf")
result.animate("star.gif")
result.report("star.html")  # one file that opens offline
```

Temperature, extinction, radius and luminosity come from model atmospheres:

```python
found = star.parameters()  # ESA's mean spectrum, 2MASS and WISE, the parallax
found["teff"], found.summary["radius"]  # median, and (median, low, high) at 68%
star.dust_map()  # A0 at this star's distance, from the 3D dust map (below)
star.parameters(extinction=(0.31, 0.05))  # or your own A0; None leaves it to the spectrum
star.esa_parameters  # ESA's own values, to compare

cycle = result.parameters(found)  # temperature and radius through the cycle
vx.plot.plot_parameters(found, star.esa_parameters)
vx.plot.plot_cycle(cycle)
```

The first call downloads the model atmospheres (43 MB) from STScI.

Dust is hard to tell from temperature in a spectrum, so VariXP takes it from the 3D map of
[Wang et al. (2025)](https://arxiv.org/abs/2509.07640), which covers the whole sky. There is nothing to
set up: the first fit that needs the map downloads it from the authors' GitHub page (421 MB, of which
0.2 GB is kept), and every result says whether it used the map. If the download fails, the fit goes on
with the spectrum alone and warns.

```
uv run varixp dust-map --download  # get it now, for example before you go offline
uv run varixp dust-map --download path/to/data_v3.fits.gz  # from a copy that you have
uv run varixp parameters 6275814115655025024 --no-dust-map  # leave the dust to the spectrum
```

For an eclipsing binary, VariXP can fit both stars at once:

```python
result = star.fit()  # the eclipses in the DR4 catalogue
pair = result.binary_parameters()  # takes the same options as star.parameters()
print(pair)  # both stars, the dust they share, and the orbit
pair["teff2"], pair.summary["radius1"]
vx.plot.plot_binary(pair)

star.fit(star.timebasis().doubled())  # when Gaia lists half the true period
```

Spectra come from the Gaia Archive. If it does not answer within 45 seconds, VariXP reads ESA's bulk
files, which hold stars brighter than G = 16. ESA's mean spectra work the same way.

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

A quiet star's parameters, and an RR Lyrae star's temperature and radius through its cycle (two
harmonics):

![Spectrum, model and parameters](docs/gallery/parameters.png)

<img src="docs/gallery/pulsation_parameters.png" alt="Temperature and radius of an RR Lyrae star" width="60%">

## How it works

DR4 epoch spectra are only partly calibrated: each transit has its own wavelength sampling and
response. VariXP never compares them directly. It predicts every transit from one steady spectrum,
the instrument response from GaiaXPy, and a smooth change in time and wavelength, and fits BP and
RP together with one brightness for each transit.

A colour change is called *supported* only if it predicts visits left out of the fit better than all
of 99 repeats with shuffled visit times. Each repeat chooses its settings again. The gain must also
survive leaving out any one CCD strip. Unsupported results are labelled on every figure.

### Temperature, dust, radius and luminosity

VariXP takes the flux of a [Castelli & Kurucz (2004)](https://archive.stsci.edu/hlsp/reference-atlases)
model star, adds dust with the Fitzpatrick (1999) law, and passes it through ESA's own instrument
simulator. It compares the result with the coefficients of ESA's mean spectrum, using their full
covariance, and with 2MASS and WISE. The parallax, with ESA's own correction, turns the size on the sky
into a radius.

The dust map gives the extinction at the star's distance. Its error adds the scatter of stars around the
map, the error of the distance, and 6% for differences in the dust itself. A spectrum that clearly
disagrees may overrule the map in two cases where the map did harm in tests: where it gives more than
1 mag, and in stars below about 4,300 K. A star behind the last star of the map is fitted without it.

Through a cycle, dust, metallicity and mass stay fixed. Only the *change* from the mean spectrum is
fitted, so constant errors in the calibration and the models cancel. That is why a change of temperature
is known far better than the temperature itself.

### Both stars of an eclipsing binary

The colour of the light lost in the two eclipses shows how the temperatures differ, and the mean spectrum
fixes their level and the dust. The depth and shape of the eclipses in G give the radii relative to the
orbit, and the parallax gives them in solar radii. VariXP fits all of this at once: two model
atmospheres at one distance, behind the same dust, on an eccentric orbit, with limb darkening from
Claret & Bloemen (2011). It needs no velocities. The masses, which set the size of the orbit, come from a
relation with temperature and radius, with 15% allowed for its scatter, so they are assumed, not measured.

![Both stars of WX Cephei](docs/gallery/two_stars.png)

A first catalogue of 141 systems from one patch of sky is in [`catalogue/`](catalogue/README.md). Most of them
nearly touch, so only four pass every check.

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
| Calibrated spectra against ESA's DR4 mean spectra, 97 stars with BP − RP from 0 to 3.3 | shape within 0.9% (median star, 450 to 950 nm without 625 to 690 nm), brightness within 0.1%; 54 of 97 stars within 1%, 15 differ by more than 2%, mostly faint or red |
| Parameters against ESA's own, 79 stars above 4,000 K | median difference and scatter: temperature +0.8% ± 1.8%, A0 +0.01 ± 0.08 mag, radius −1.8% ± 2.5%, luminosity +2% ± 6%; 74 of 79 temperatures within 5% |
| The same, 22 stars below 4,000 K | temperature +3% ± 3%, A0 +0.24 ± 0.21 mag, radius −7% ± 5%; the models miss these spectra by about 11% |
| The same with the dust map, 73 stars above 4,000 K | temperature −1.1% ± 2.1%, radius −0.4% ± 2.4%. The map gives 0.14 mag less dust than the spectra alone. Against Gaia's RVS spectra (47 stars): +3.4% ± 6.5% with the map, +5.3% ± 5.8% without, +4.5% ± 6.4% for ESA |
| Radii of 26 red dwarfs against [their infrared brightness](https://arxiv.org/abs/1501.01635) | +4.8% ± 3.6% with the dust map, +3.2% ± 3.1% without, +11% ± 5% for ESA |
| Radii of 65 Cepheids, 58 without a warning, against [13 published period–radius relations](https://arxiv.org/abs/2602.11994) | with the dust map, a 10-day Cepheid has 71.1 ± 1.0 solar radii here, 61 to 74 in print; log R = 1.852 + 0.717 (log P − 1), slopes of 0.65 to 0.77 in print; scatter 10%. Without the map: 70.5 ± 1.0, scatter 9% |
| Temperatures of 54 of those Cepheids against Gaia's RVS spectra, as calibrated by ESA | +3.3% ± 5.3% with the dust map, +5.0% ± 4.7% without; ESA's own XP temperatures give −13.1% ± 6.6% |
| Pulsations added to 55 real stars: temperature changes of 190 to 690 K, radius changes of 2 to 12% | 51 unflagged stars: median size 101% of the truth in temperature and 103% in radius, typical error 9 K and 0.35%; the 68% intervals held the true curves 83% and 76% of the time |
| Companions added to 46 quiet stars, 92 binaries | temperatures +0.8% ± 1.7%, their ratio +0.1% ± 0.8%, radius −2% ± 4% for star 1 and +3% ± 10% for star 2; the 68% intervals held the truth 61 to 68% of the time, before published binaries widened them |
| Both stars of 95 published eclipsing binaries without a warning of a third star or a misfit | with the dust map: temperatures +0.7% ± 4.2%, their ratio 0.0% ± 2.6%, radii −0.1% ± 5.7%; 92% of temperatures and 85% of radii are within 10%, and so is the sum of both radii for 98% |
| 56 of these, not used to develop the fit | temperatures +0.7% ± 3.9%, their ratio +0.1% ± 2.8%, radii −0.2% ± 6.9%; 89% of temperatures and 82% of radii are within 10% |
| The same 95 without the dust map | temperatures +2.2% ± 3.7%, their ratio −0.1% ± 2.8%, radii −0.9% ± 5.3%; 91% of temperatures and 87% of radii are within 10% |
| The same with published dust, 72 of the 95 | temperatures +0.5% ± 3.5%, radii 0.0% ± 6.0% |
| 23 binaries of the LAMOST survey, with less exact radii | temperatures +2.0% ± 4.3%, radii −2% ± 17% |

ESA's parameters come from the same Gaia spectra, so the comparison tests the method, not the truth. The
pulsations and the companions were made with the same model atmospheres as the fit, so they do not test the
models. Trials
on 24 of the 55 stars set part of the error bars.

The rule for when a spectrum may overrule the dust map was chosen with the Cepheids, the red dwarfs and
39 of the 95 binaries, so those do not test it independently. The other 56 and the LAMOST binaries do. The
rule did as well there as always or never overruling the map, but only 12 new ones fall where it acts. The
same test exposed a fault in the search for the best fit. The table was made after that was fixed.

The error bars of two-star fits were set with the 95 binaries. When only the 39 or only the 56 set them,
63 to 76% of the temperatures and radii of the others agreed within one error.

\* Picked at random and never used to develop the detection test. Some may be among the 179 stars that
measured the instrument's noise. Other trials with the same stars set how much intervals are widened
(10%) when VariXP chooses its own settings.

`python scripts/cepheid_radii.py` repeats the Cepheid test, with the dust map unless you add
`--dust spectrum`. The published radii do not come from Gaia spectra, but the rule for overruling the
map was chosen with these stars. The largest misses are Cepheids that pulse weakly:

![Radii of 65 Cepheids](docs/gallery/cepheid_radii.png)

`python scripts/binaries.py` repeats the test on published binaries, whose radii come from velocities and
light curves from the ground. `--dust published` and `--dust spectrum` give the other rows. The figure
leaves out the LAMOST binaries and six hotter than 20,000 K:

![Temperatures and radii of 113 eclipsing binaries](docs/gallery/binaries.png)

## Known limits

- **Bright stars** (about G < 11): calibrated spectra show a false spike near 640 nm of about 10%,
  where BP hands over to RP. GaiaXPy's own epoch matrices give 10 to 20%. ESA's mean spectra do not
  have it.
- **Where BP meets RP** (636 to 680 nm), other stars are 1 to 2% brighter than in ESA's mean spectra.
- **Faint red stars**: single wavelengths can differ from ESA's mean spectrum by 5 to 25% below 520 nm,
  where these stars give little light. The error bars there are 4 to 11%.
- **Changing stars**: the steady spectrum is not ESA's mean, because VariXP gives every transit a free
  brightness. In the showcase binary they differ by 3 to 5%, and averaging explains about half of that. The
  rest is not explained.
- **Total depth** of a change that is equal at all wavelengths relies on the brightness scale. It is
  tied to G photometry when that is available, and the result says so when it is not.
- **Slow trends** (`Smooth`): shuffled visits cannot imitate slow calibration drift. Be careful. The
  curve can also overshoot next to a short, deep dip. VariXP warns when it misses whole visits.
- **States seen in one visit**: 68% intervals are too wide. They held the truth in 78 to 96% of 245
  trials.
- An eclipse depth is the light lost, not the spectrum of one star.
- **Temperature and dust** look alike in one spectrum. Without the dust map a few stars allow two very
  different answers, and VariXP then warns.
- **The dust map helps samples more than single stars.** It removes most of the common offset in
  temperature. But the typical error for one binary falls only from 3.3 to 2.8% (2.4% with published
  dust), because the map is wrong by different amounts in different places.
- **The dust map misses dense dust.** For Cepheids behind more than 5 mag it finds about half of what the
  spectra need. VariXP then mostly follows the spectrum, and warns when the two disagree.
- **Without ESA's mean spectrum** (offline, or when the Archive fails), VariXP uses its own steady
  spectrum. In 8 of 10 test stars, all brighter than G = 11, the models then missed it badly and the
  temperature moved by up to 6%, and by half in one hot star. VariXP warns about the misfit.
- **Cool stars**: below about 4,000 K the model atmospheres misfit, and the parameters are rough.
- **Eclipsing stars** through their cycle are fitted as one star. Those temperatures and radii are not
  physical, and VariXP says so. Use `binary_parameters` for the two stars.
- **Two-star fits run hot without the dust map.** VariXP then finds about 0.05 mag more dust than
  published for the test binaries, and both stars come out about 2% too hot.
- **Error bars of two-star fits** include 3.6% for both temperatures at once, 2.5% for both radii at once
  and 1.3% for the ratio of the radii, which the fit cannot know. With these, 68% of the published values
  agree within one error, but only about 90% within two, so large misses are more common than usual.
- **Only one deep eclipse**: when VariXP warns that it sees only one, do not trust the temperature of the
  second star. In two of six such binaries it was 40 to 60% too low.
- **Hot binaries**: above 20,000 K Gaia's spectra say little about the temperature. In five binaries the
  typical error was 8.5%.
- **Close binaries**: the stars are treated as spheres that do not heat each other. VariXP warns when
  either radius exceeds a quarter of the separation, which includes the 0.24-day showcase star.
- **Light from a third star** is not fitted. It makes eclipses shallower and the radii wrong. VariXP warns
  about disturbed astrometry, which the three test binaries with more than 5% of such light all had. It
  also warns when both eclipses are much deeper in blue than in red, which two stars alone cannot do.
  That needs a cool and bright third star. V453 Cep and the showcase star look like this. Neither is
  proven.
- **Partial eclipses** of similar stars allow a range of radius ratios. Then the sum of the radii is good
  and the single radii are not. The printed range says so.
- **Half the true period**: Gaia lists it for 7 of 57 known binaries, whose two eclipses look alike. VariXP
  warns when only one deep eclipse is seen.
- **Bumps in a radius curve** depend on the number of harmonics. In the RR Lyrae star, one to six
  harmonics predict new visits equally well. The size of its radius change runs from 2.0 to 3.5%.
- **The largest changes in radius** are less certain than their error bars say: 61% of those intervals
  held the truth, not 68%.
- **The Cepheid 2020938380858128896** comes out 1.5 times too large (88 ± 3 solar radii). Cepheids that
  pulse as weakly as this one are often far too bright for their parallax: 16 of 38, against 25 of 436
  others. Light from another star, or a wrong class, would explain both. Neither is proven.
- **Errors on radii** can be too small. The Cepheids scatter by 9 to 10%, but their error bars are about 4%.
- **Very bright stars**: ESA's mean spectra of two Cepheids at G = 6 to 7 are badly distorted. VariXP
  warns about both.

## Credits

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data
Processing and Analysis Consortium (DPAC), and the GaiaXPy package. Please cite both, and
[VariXP](CITATION.cff). If you use stellar parameters, also cite Castelli & Kurucz (2004), Fitzpatrick
(1999), 2MASS and WISE. With the dust map, cite Wang et al. (2025, ApJS 280, 15), and for two-star fits
Claret & Bloemen (2011) and Eker et al. (2014). BSD 3-clause licence.
