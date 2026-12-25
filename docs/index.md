# VariXP

:::{div} hero
```{image} assets/hero-light.webp
:class: only-light
:alt: The spectrum of an eclipsing binary dims through one orbit, more in blue than in red
```
```{image} assets/hero-dark.webp
:class: only-dark
:alt: The spectrum of an eclipsing binary dims through one orbit, more in blue than in red
```
:::

:::{div} lead
Gaia took a spectrum every time it saw a star. VariXP turns those spectra into a film: calibrated, in physical units, and with a
test of whether the change of colour is real.
:::

```
pip install git+https://github.com/tjayasinghe/VariXP
varixp demo
```

The demo analyses a real eclipsing binary that comes with the package. Nothing else needs to be downloaded.

:::{card} Tune a star
:link: tune-a-star
:link-type: doc
:img-top: gallery/tune_a_star.webp
:class-card: wide

Nothing to install: drag a filter across the spectrum of a real star in your browser, and its light curve follows.
:::

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Your first star
:link: quickstart
:link-type: doc
:img-top: gallery/light_curve.webp

From a name to a figure and a report, in five minutes.
:::
:::{grid-item-card} Spectra through time
:link: guide/spectra
:link-type: doc
:img-top: gallery/outburst_spectra.webp

Calibrated spectra at any phase or date, also when lines and bands change.
:::
:::{grid-item-card} Temperature and radius
:link: guide/parameters
:link-type: doc
:img-top: gallery/pulsation_parameters.webp

From model atmospheres, a 3D dust map and the parallax, once or through a whole cycle.
:::
:::{grid-item-card} Two stars at once
:link: guide/binaries
:link-type: doc
:img-top: gallery/two_stars.webp

Both temperatures and both radii of an eclipsing binary, without velocities.
:::
::::

## Can I trust it?

VariXP was tested on real stars with known answers: published binaries, Cepheids, red dwarfs, ESA's own spectra, and signals
that were added by hand. [All results are here](validation.md), the good and the bad. [What to watch out for](limits.md) lists
the situations in which it goes wrong.

## Licence

The code has a [BSD 3-clause licence](https://github.com/tjayasinghe/VariXP/blob/main/LICENSE). The Gaia data in the package
come from ESA/Gaia/DPAC under [CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/): share them with that credit,
but do not use them commercially.
[This list](https://github.com/tjayasinghe/VariXP/blob/main/src/varixp/data/LICENSE-DATA.md) names every data file and its source.

```{toctree}
:hidden:
:caption: Start

install
quickstart
tune-a-star
gallery
```

```{toctree}
:hidden:
:caption: Guide

guide/stars
guide/change
guide/sensitivity
guide/causes
guide/spectra
guide/lines
guide/parameters
guide/binaries
guide/batch
guide/screen
guide/output
guide/command-line
```

```{toctree}
:hidden:
:caption: Background

method
validation
limits
catalogue
```

```{toctree}
:hidden:
:caption: Reference

api
changelog
```
