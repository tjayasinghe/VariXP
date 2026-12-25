<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" alt="VariXP" width="300">
  </picture>
</h1>

<p align="center">
  <strong>Watch the spectrum of a star change.</strong><br>
  Time-resolved spectroscopy with the epoch BP/RP spectra of Gaia DR4, from Python or the command line.
</p>

<p align="center">
  <a href="https://github.com/tjayasinghe/VariXP/actions/workflows/tests.yml"><img src="https://github.com/tjayasinghe/VariXP/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://tjayasinghe.github.io/VariXP/"><img src="https://img.shields.io/badge/docs-online-1c64b8" alt="Documentation"></a>
  <img src="https://img.shields.io/badge/python-3.11%20to%203.14-1c64b8" alt="Python 3.11 to 3.14">
  <a href="#licence"><img src="https://img.shields.io/badge/licence-BSD--3%20code%2C%20CC%20BY--NC%20data-1c64b8" alt="Licence: BSD 3-clause for the code, CC BY-NC for the data"></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.webp">
  <img src="docs/assets/hero-light.webp" alt="Animation: the spectrum of an eclipsing binary dims through one orbit, more in blue than in red" width="100%">
</picture>

<p align="center"><em>Two stars that circle each other every 5.8 hours. Every point is one passage across Gaia's detectors.</em></p>

Gaia took a spectrum every time it saw a star. DR4 releases these spectra one by one, but each has its own wavelength
sampling and its own response, so you cannot simply compare them. VariXP does the work in between. Give it a star, and it
shows how the spectrum changes, in physical units, and tests whether the change of colour is real.

## Try it now

```
pip install git+https://github.com/tjayasinghe/VariXP
varixp demo
```

The demo analyses the star above and writes a figure and a report that opens in your browser. The data come with the package.

Or install nothing and [tune a star](https://tjayasinghe.github.io/VariXP/tune-a-star.html) in your browser: drag a filter across its
spectrum, and the light curve follows.

For any other star, fetch ESA's calibration file once (1.9 GB). Then a name is enough. The first load of a star asks the Gaia
Archive, which can take a few minutes. After that it takes seconds.

```
varixp calibration --download
varixp report "IQ Per"
```

Or in Python:

```python
import varixp as vx

star = vx.load("IQ Per")  # a name, a position, or a Gaia number
result = star.fit()  # period and eclipses from the DR4 catalogue

print(result.verdict)  # is the change of colour real?
result.spectrum(phase=0.0)  # calibrated, with a 68% interval
result.report("star.html")  # one page with everything
```

## What you can do with it

<table>
<tr>
<td width="50%" valign="top">

**See a whole star on one page**<br>
Light curves in any band, the change at every wavelength, calibrated spectra and the test, for any variable star.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gallery/rr_lyrae_dark.webp">
  <img src="docs/gallery/rr_lyrae.webp" alt="Dashboard of an RR Lyrae star">
</picture>

`star.fit().dashboard("star.png")`

</td>
<td width="50%" valign="top">

**Follow an outburst**<br>
Spectra through real time, also when emission lines and molecular bands come and go.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gallery/outburst_spectra_dark.webp">
  <img src="docs/gallery/outburst_spectra.webp" alt="Spectra of a symbiotic star through its outburst">
</picture>

`result.local_spectra()`

</td>
</tr>
<tr>
<td valign="top">

**Tell the two stars of a binary apart**<br>
Two temperatures and two radii from the eclipses, without any velocities.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gallery/two_stars_dark.webp">
  <img src="docs/gallery/two_stars.webp" alt="Both stars of IQ Persei">
</picture>

`result.binary_parameters()`

</td>
<td valign="top">

**Measure temperature, dust, radius and luminosity**<br>
From model atmospheres, 2MASS, WISE, a 3D dust map and the parallax.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gallery/parameters_dark.webp">
  <img src="docs/gallery/parameters.webp" alt="Spectrum, model and parameters">
</picture>

`star.parameters()`

</td>
</tr>
<tr>
<td valign="top">

**Watch a star swell and cool**<br>
Temperature and radius through a pulsation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gallery/pulsation_parameters_dark.webp">
  <img src="docs/gallery/pulsation_parameters.webp" alt="Temperature and radius of an RR Lyrae star">
</picture>

`result.parameters()`

</td>
<td valign="top">

**Track one spectral line**<br>
The strength of Hα, or any other line, in every transit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gallery/line_dark.webp">
  <img src="docs/gallery/line.webp" alt="H alpha of a symbiotic star">
</picture>

`star.line("H alpha")`

</td>
</tr>
</table>

See them all in the [gallery](https://tjayasinghe.github.io/VariXP/gallery.html). There is more: [periods](https://tjayasinghe.github.io/VariXP/guide/stars.html) in brightness and in colour,
[hundreds of stars at once](https://tjayasinghe.github.io/VariXP/guide/batch.html),
[a search of thousands](https://tjayasinghe.github.io/VariXP/guide/screen.html) for those that change colour,
[films, reports and tables](https://tjayasinghe.github.io/VariXP/guide/output.html) in the formats astronomers use, and a
[command line](https://tjayasinghe.github.io/VariXP/guide/command-line.html) for all of it.

## It also tells you when nothing happens

A model with changing colour always fits better than one without. VariXP therefore asks whether it predicts visits that it has
**not** seen, and compares the answer with 99 repeats in which the times are shuffled. If a star fails, every figure says so.

`star.sensitivity()` then says how large a change would have been found, so that you can publish a limit.

If the change is real, `result.explain()` compares possible causes: temperature, size, dust, spots, hot light or a spectral line.
If several fit equally well, it says so.

| Tested on | Result |
|---|---|
| 60 random stars, 240 tries | 2 false detections, as expected at a threshold of 1% |
| The same stars with a 1% change of colour added | found in 83% of tries for bright stars, 30% for faint ones, with the right size |
| 702 more changes, each at the limit that VariXP gave for its star | 96% found, where 95% were promised |
| 5368 constant stars, scored by `vx.screen()` | 0.09% reached the score that 0.1% should reach |
| 420 changes of known cause, added to the same stars | 116 were given a single cause, all of them right. For most others VariXP said that it cannot tell |
| ESA's own mean spectra of 97 stars | the shape agrees within 0.9% for the median star |
| A Cepheid in Gaia's own photometry | the change in G agrees within 0.2% |
| 94 published eclipsing binaries | temperatures +0.7% ± 3.9%, radii −0.2% ± 5.3% |

[All tests](https://tjayasinghe.github.io/VariXP/validation.html), including those that did not go well, and
[what to watch out for](https://tjayasinghe.github.io/VariXP/limits.html), are in the documentation. Please read the second page before
you publish a number.

## Documentation

- [Install](https://tjayasinghe.github.io/VariXP/install.html): the calibration file, working offline
- [Your first star](https://tjayasinghe.github.io/VariXP/quickstart.html): from a name to a report, and how to read the figures
- [Guide](https://tjayasinghe.github.io/VariXP/guide/stars.html): stars without a period, lines, binaries, many stars, tables
- [How it works](https://tjayasinghe.github.io/VariXP/method.html): the model and the test
- [Python reference](https://tjayasinghe.github.io/VariXP/api.html): every object and its methods
- [A first catalogue](catalogue/README.md): temperatures and radii of 141 eclipsing binaries

VariXP builds on [GaiaXPy](https://gaia-dpci.github.io/GaiaXPy-website/), which calibrates Gaia's mean spectra, describes the
instrument for each transit and can fit your own models to the epoch spectra. Use GaiaXPy alone if you need mean spectra or
their synthetic photometry.

## Help and contributions

Something looks wrong, or your star does something that VariXP cannot describe? Please
[open an issue](https://github.com/tjayasinghe/VariXP/issues). [CONTRIBUTING.md](CONTRIBUTING.md) explains how to work on the code.
This is an early version: the results are tested, but names in the interface may still change.

## Cite it

If VariXP helps your work, please cite it with [CITATION.cff](CITATION.cff) (GitHub shows "Cite this repository" on the right),
together with the Gaia mission and GaiaXPy. Some results build on more work, so please cite that too:

- temperatures and radii: Castelli & Kurucz (2004), Fitzpatrick (1999), 2MASS and WISE;
- the dust map: Wang et al. (2025, ApJS 280, 15);
- two-star fits: Claret & Bloemen (2011) and Eker et al. (2014).

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis Consortium
(DPAC). VariXP is not an ESA product.

## Licence

- **The code** has a [BSD 3-clause licence](LICENSE).
- **The Gaia data** in the package, two sample stars and a small part of ESA's calibration, come from ESA/Gaia/DPAC under
  [CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/). You may share them with that credit, but not use them
  commercially. ESA's terms also hold for the Gaia data that VariXP downloads.

[LICENSE-DATA.md](src/varixp/data/LICENSE-DATA.md) lists every data file and its source.
