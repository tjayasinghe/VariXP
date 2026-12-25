# Find and load a star

<!-- needs download -->
```python
import varixp as vx

star = vx.load("IQ Per")
```

## Ways to name it

| You have | Write |
|---|---|
| a name that SIMBAD, NED or VizieR knows | `vx.load("IQ Per")` |
| a Gaia DR4 number | `vx.load(246797724301643904)` or `vx.load("Gaia DR4 246797724301643904")` |
| a Gaia DR3 number | `vx.load("Gaia DR3 246797724301643904")`. Numbers can change between releases, so VariXP looks up the new one |
| a position | `vx.load("03:59:44.7 +48:09:04")` or `vx.load((59.9363, 48.1512))` in degrees |

For a position, VariXP takes the brightest star within 2 arcseconds, or else the nearest one within 6.

:::{warning}
Gaia numbers have up to 19 digits, more than a floating-point number can hold. Read them from a table as integers or text.
:::

## Where the data come from

`vx.load` first looks for a copy that you already have. Then it asks the Gaia Archive. If the Archive does not answer within 45
seconds, it reads ESA's bulk files, which hold stars brighter than G = 16. You can also choose:

<!-- needs download -->
```python
star = vx.load("IQ Per", source="archive")
star = vx.load("IQ Per", source="bulk")
star = vx.load(203551385701760, source="my_download.parquet")  # also CSV, ECSV, FITS or VOTable
```

Not every star has epoch spectra in DR4. VariXP says so when yours has none.

## What Gaia knows about it

```python
star = vx.sample()
star.summary  # position, magnitudes, colour, parallax
star.variability  # class, period and eclipses, from the DR4 variability tables
star.photometry  # G, BP and RP at each transit
star.neighbours  # other stars within 5 arcseconds, with their distance and brightness
star.quality()  # which transits are usable, and why others are not
```

A close and bright neighbour can fake a change of colour. VariXP then says so with every result, also if Gaia does not list the
neighbour but the spectra hold more light than the star.
[When that happens](../limits.md#changes-of-colour-and-brightness)

## Light curves in any band

```python
curve = star.lightcurves(["SDSS g", "Johnson V", (750, 900)])
curve.plot()
vx.available_filters()
```

A pair of numbers is a window in nm. Every error includes the scatter that constant stars show in that band.

For magnitudes, ask for them:

```python
curve = star.lightcurves(["Gaia G", "SDSS r"], unit="mag")
```

Johnson, Cousins and Gaia bands are in the Vega system, all others and windows in nm are AB magnitudes. For the quiet star that comes
with VariXP, they agree with Gaia's own G, BP and RP within 5 mmag.

## Look for a period

```python
search = star.periodogram()
print(1 / search.best_frequency)
search.plot()
```

The search looks at brightness and at colour separately. A real pulsation shows up in both. `search.aliases` lists other periods
that would look alike with Gaia's sampling. An eclipsing binary with two similar eclipses gives half its true period, as this one
does. `search.false_alarm` is the probability that noise alone gives such a peak, and `search.colour_false_alarm` is the same for the
peak in colour. If there is none, [find out what would have been seen](sensitivity.md).
