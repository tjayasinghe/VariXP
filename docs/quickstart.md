# Your first star

The star on this page comes with the package, so you can follow along offline.

```python
import varixp as vx

star = vx.sample()  # an eclipsing binary, the same as vx.load("Gaia DR4 203551385701760")
```

## What did Gaia see?

```python
print(star.quality())
```

This says how many transits are usable, and why others are not. Gaia took spectra of this star 78 times in five years, often in pairs a
few hours apart.

## How does it change?

```python
result = star.fit()
print(result.verdict)
```

`star.fit()` takes the period and the eclipses from the DR4 catalogue. The verdict says whether the data support a change of
colour. Here they do: the star turns redder in both eclipses.

It also mentions BP near 642 nm. BP hands over to RP there and the calibration is weakest, so do not read this as a line.
[What to watch out for](limits.md#calibration-of-the-spectra) says more.

## Draw it

```python
result.dashboard("star.png")
```

![Dashboard of the eclipsing binary](gallery/eclipsing_binary.webp)

How to read it:

- **a** shows the brightness in a blue and a red window, folded on the orbit. Points are single transits, lines are the model.
- **b** is the same for every wavelength at once. Blue means fainter than usual.
- **c** removes the change of brightness and leaves the change of colour.
- **d** shows calibrated spectra at the brightest and the faintest moment.
- **e** shows how much light each eclipse takes away at each wavelength. A flat line would be a grey eclipse.
- **f** is the test. The blue mark is this star, the grey bars are the same data with shuffled times.

## Share it

```python
result.report("star.html")  # one file with everything, opens offline
result.animate("star.gif")  # or .mp4
result.export("star")  # a folder of tables: light curves, spectra, verdict
```

## Now your own star

<!-- needs download -->
```python
star = vx.load("IQ Per")  # a name, a position, or a Gaia number
```

or without Python:

```
varixp report "IQ Per"
```

This needs the [calibration file](install.md#the-calibration-file). The Gaia Archive is often slow, so the first load of a star can
take a few minutes. After that it comes from your own disk.

Next: [what if my star has no period](guide/change.md), [spectra through time](guide/spectra.md),
[temperature and radius](guide/parameters.md).
