# Temperature, dust, radius and luminosity

<!-- needs download -->
```python
import varixp as vx

star = vx.load(288832256435328)
found = star.parameters()
print(found)
found["teff"], found.summary["radius"]  # median, and (median, low, high) at 68%
found.plot()
```

![Spectrum, best model and parameters of a quiet star](../gallery/parameters.webp)

VariXP fits model atmospheres to ESA's mean spectrum, 2MASS and WISE. The parallax turns the size on the sky into a radius. The
first call downloads the models (43 MB) and the dust map (421 MB).

`star.esa_parameters` holds ESA's own values, and `found.plot(esa=star.esa_parameters)` shows them beside VariXP's, as above.

## Dust

Dust and temperature look alike in a spectrum. By default the dust comes from a 3D map that covers the whole sky, and every result
says whether it used the map. A star without a good parallax gets the average dust over all distances that it may have.

<!-- needs download -->
```python
star.dust_map()  # A0 at the distance of this star
star.parameters(extinction=(0.31, 0.05))  # your own A0 and its error, in mag
star.parameters(extinction=None)  # let the spectrum decide
```

You can also pass your own `metallicity`, `parallax` (mas) or `infrared` magnitudes:

<!-- needs download -->
```python
star.parameters(metallicity=(-0.5, 0.1), infrared={"J": (12.31, 0.02), "Ks": (11.95, 0.02)})
```

## Through a cycle

<!-- needs download -->
```python
star = vx.load("Gaia DR4 6275814115655025024")  # an RR Lyrae star
result = star.fit(star.timebasis().with_harmonics(2))
cycle = result.parameters()
print(cycle)
cycle.plot()
```

![Temperature and radius of an RR Lyrae star through its cycle](../gallery/pulsation_parameters.webp)

The dark band is the uncertainty of the change, the light one adds the uncertainty of dust and distance. The change is known far
better than the level.

`star.fit()` alone chooses four harmonics here, which describe the brightness best. The radius then has bumps that
[these data cannot settle](../limits.md#through-a-cycle), so this example asks for a smoother pattern.

Read [what to watch out for](../limits.md#temperature-dust-and-radius) before you use these numbers, above all for stars below
4,000 K.
