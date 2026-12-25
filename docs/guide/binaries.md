# Both stars of an eclipsing binary

<!-- needs download -->
```python
import varixp as vx

star = vx.load("IQ Per")
result = star.fit()  # the eclipses in the DR4 catalogue
pair = result.binary_parameters()
print(pair)
pair["teff2"], pair.summary["radius1"]
pair.plot()
```

![Both stars of IQ Persei](../gallery/two_stars.webp)

VariXP finds 11,790 ± 490 and 7,990 ± 300 K, and 2.48 ± 0.08 and 1.54 ± 0.05 solar radii. Published velocities and light curves give
12,300 ± 200 and 7,670 ± 100 K, and 2.47 ± 0.03 and 1.51 ± 0.02 solar radii.

The colour of the light lost in each eclipse shows how the two temperatures differ. The shape of the eclipses gives the sizes
relative to the orbit, and the parallax turns them into solar radii. No velocities are needed. The masses are assumed from the usual
relation with temperature and radius, not measured.

Close or spotted stars also change slowly outside the eclipses. The fit takes smooth changes at one and two cycles per orbit out, and
the figure shows the brightness without them.

`binary_parameters` takes the same options as [`star.parameters`](parameters.md).

## When to trust it

For 97 published binaries, 92% of the temperatures and 86% of the radii are within 10% of the published values. It works best when

- both eclipses are deep and were seen several times;
- the stars are well apart: no radius above a quarter of the separation;
- both stars are between 4,000 and 20,000 K;
- there is no third star.

VariXP checks these and prints a warning for each that fails. Take them seriously. The
[catalogue of 141 binaries](../catalogue.md) shows how often they occur: only four systems pass every check.

## When Gaia lists no eclipses, or the wrong ones

Give the period. VariXP then finds the time, the length and the distance of both eclipses in the brightness:

<!-- needs download -->
```python
pair = star.fit(star.eclipses(1.74356)).binary_parameters()
```

In 239 real binaries the second eclipse was within 0.02 of a cycle of the place that Gaia lists in over 90% of cases, also where the
orbit is not round.

## When Gaia lists half the period

<!-- needs download -->
```python
pair = star.fit(star.timebasis().doubled()).binary_parameters()
```

or `varixp binary` with the option `--double-period`.
