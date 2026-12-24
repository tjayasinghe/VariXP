# Figures, films, reports and tables

```python
import varixp as vx

star = vx.sample()
result = star.fit()
```

## Figures

```python
result.dashboard("star.pdf")  # .pdf and .svg are vector graphics, .png has 300 dpi
result.dashboard("star.png", dark=True)  # for dark slides
```

Every result can also draw itself. `plot()` returns a matplotlib figure, so you can change it before you save it:

```python
figure = result.lightcurves().plot()
figure.axes[0].set_ylim(0.6, 1.3)
vx.save(figure, "lightcurve.pdf")
```

To draw into your own axes, use the functions of `vx.plot`, such as `vx.plot.plot_light_curve(curve, ax=ax)`.

## Films

```python
result.animate("star.gif")
```

![The spectrum of an RR Lyrae star through its pulsation](../gallery/rr_lyrae.gif)

*An RR Lyrae star. Left: the spectrum now, against its average. Right: where we are in the pulsation.*

A periodic star is shown through one cycle. Any other star is shown in real dates. `.mp4` works after
`pip install imageio-ffmpeg`.

## One file to share

```python
result.report("star.html")
```

The report is a single page with the verdict in plain words, the film, every figure and the numbers. It opens offline, and pointing
at a figure shows its values. `parameters=True` adds temperatures and radii, for both stars if it is an eclipsing binary.

## Tables

```python
result.export("star")  # a folder with everything
```

| File | Content |
|---|---|
| `lightcurves` | brightness of each transit in each band, with errors |
| `spectra` | calibrated spectra at the brightest and faintest moment |
| `minima` | light lost at each wavelength in each minimum |
| `verdict` | the test of the colour change |
| `quality` | every transit: detector, masks, misfit, and why it was left out |

Or save one result at a time:

```python
star.lightcurves(["SDSS g", "SDSS r"]).save("curve.ecsv")
result.spectrum(phase=0.0).save("eclipse.csv")
vx.save(result.local_spectra(), "spectra.fits")  # a list of spectra
table = star.periodogram().to_table()  # an astropy table, or .to_pandas()
```

The suffix sets the format: `.ecsv` (text, the best choice for most uses), `.fits`, `.vot`, `.parquet` or `.csv`. Every file says
which star, calibration and version of VariXP it comes from, except `.csv`, which holds only the numbers.
