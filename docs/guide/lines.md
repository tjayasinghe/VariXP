# One spectral line

The spectra are too coarse to show the shape of a line, but not too coarse to say how strong it is. VariXP measures one line in every
transit:

```python
import varixp as vx

star = vx.sample("quiet star")
line = star.line("H alpha")
print(line)
line.plot()
```

This is a quiet star, and the answer is that Hα does not change measurably. A symbiotic star in outburst looks different:

<!-- needs download -->
```python
star = vx.load(4285195248971297920)
line = star.line("H alpha")
line.changes, line.p_value
line.width, line.width_error  # nm, one per transit
line.flux, line.error  # W m⁻²
line.save("h_alpha.ecsv")
```

![H alpha of a symbiotic star through its outburst](../gallery/line.webp)

*Top: the light of the line divided by the continuum next to it, in nm. Bottom: the light of the line. The line and the
continuum both brightened in 2018.*

`width` is positive for emission and negative for absorption, which is the opposite of the usual sign of an equivalent width.

## Which line

Give a name or a wavelength in nm, from 400 to 960:

```python
from varixp.products import LINES

print(list(LINES))
line = star.line(501.6)
```

For a star with a period, `star.fit(...).line("H alpha")` also tests whether the line changes with phase.

## What it cannot do

- One transit has an error of 0.3 to 0.7 nm for ordinary stars. Weaker changes need a period or many visits.
- Gaia does not separate close lines. Hα includes the [N II] lines beside it, and He I at 587.6 nm includes sodium. A line that
  changes is also seen up to about 20 nm away. VariXP says so when a line that it knows by name fits the change better.
- Broad molecular bands look like lines. In M dwarfs the *steady* width of Hα is therefore about 5 nm too high. VariXP warns about it. A
  *change* of the line is safer than its steady width.
- If a line changes by 10 nm or more, all widths together can be off by 1 to 3 nm. The differences between transits stay right.
- Only one star with a line that really changes was tested, the symbiotic star above. [All tests](../validation.md#one-spectral-line)
