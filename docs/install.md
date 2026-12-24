# Install

You need Python 3.11 or newer, and Git.

```
pip install git+https://github.com/tjayasinghe/VariXP
```

Then check that it works. This needs no further download:

```
varixp demo
```

It analyses an eclipsing binary that comes with the package and writes a figure and a report to the current folder. Open the
`.html` file in your browser.

## The calibration file

To analyse any other star, VariXP needs ESA's calibration file for the epoch spectra: 1.9 GB, once. Let VariXP fetch it, or
point to a copy that you have:

::::{tab-set}
:::{tab-item} Download it
```
varixp calibration --download
```
:::
:::{tab-item} Use a copy
```
varixp calibration --set path/to/xp_epoch_calibration_dr4.h5
```
:::
::::

`varixp calibration` alone says which file is in use. The environment variable `VARIXP_CALIBRATION` overrides it, which helps
on a cluster.

## What else is downloaded, and when

Nothing below needs a setup step. VariXP fetches each item the first time it is needed and keeps it.

| What | Size | When |
|---|---|---|
| Spectra, photometry and catalogue values of your star | about 0.3 MB | each new star, from the Gaia Archive |
| Model atmospheres (Castelli & Kurucz 2004) | 43 MB | the first time you ask for temperatures and radii |
| 3D dust map (Wang et al. 2025) | 421 MB, of which 0.2 GB is kept | the same |

Two things to get ready before you go offline:

```
varixp dust-map --download
varixp parameters "IQ Per"
```

The first time you ask for temperatures or for a spectral line, VariXP also builds a table of Gaia's response. That takes about half a
minute, once.

Everything lives in `.varixp` in your home folder. The `cache` folder in it is safe to delete. `VARIXP_CACHE` puts the cache
somewhere else.

## Films in MP4

Animations are GIFs unless you ask for `.mp4`, which needs one small extra package:

```
pip install imageio-ffmpeg
```

## Work on VariXP itself

See [CONTRIBUTING.md](https://github.com/tjayasinghe/VariXP/blob/main/CONTRIBUTING.md).
