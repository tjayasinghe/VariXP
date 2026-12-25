# When nothing is found

A change of colour that is *not supported* can mean two things. The colour is steady, or Gaia could not have seen the change.
`star.sensitivity()` tells you which. It adds changes of known size to the star's own transits, repeats the test on each, and reports
the size from which 95% of them are found.

```python
import varixp as vx

star = vx.sample("quiet star")
result = star.sensitivity()
print(result)
result.plot()
```

```text
A change of colour of 2.5% with any period from 0.083 to 1948 d would have been found in 95% of cases,
and one of 1.9% in half of them.
```

![Smallest change of colour found in the quiet star, for every period](../gallery/sensitivity.webp)

That is a sentence you can publish. The numbers are `result.limit` and `result.half`, and `result.by_period()` gives them for ranges of
period.

## What the size means

A change of 1% means that blue light (400–500 nm) gains 1% on red light (750–900 nm) between the two extremes of the change. In
between, the change is a straight line in the logarithm of the wavelength, like the one that a small change of temperature or dust makes.

## Choose what to rule out

| You want to rule out | Write | A change counts as found if |
|---|---|---|
| any regular change | `star.sensitivity()` | the colour peak of `star.periodogram()` has a false-alarm probability of at most 1% |
| one with a period in some range, in days | `star.sensitivity(periods=(0.1, 1))` | the same, in a search of that range |
| one with a period that you know | `star.sensitivity(star.periodic(0.7313))` | the [verdict](change.md#read-the-verdict) of a fit with that period is *supported* |
| a slow change without a period | `star.sensitivity(vx.Smooth())` | the same, for that pattern |
| a different colour in the eclipses | `star.sensitivity(star.timebasis())` | the same, for those eclipses |

A period that you know gives a tighter limit, because there is less to search: 1.8% at 0.7313 days in this star.

Each try has a random phase, or a random mixture of the parts of the pattern. A search without a period takes seconds, a known pattern
up to two minutes. `level=0.99` asks for a stricter limit, and `n` sets the number of tries.

## What it does not say

- **It is about colour.** The brightness may change by any amount, as long as it does so equally at all wavelengths.
- **It is about smooth changes.** A [spectral line](lines.md) can change without moving the colour.
- **The pattern matters.** A limit on sine waves is not a limit on a single flare or a short dip that Gaia did not see.
- **If the star does change**, there is no limit. The result says so, and `result.changes` is true.
- **A close neighbour** can hide or fake a change. [More](../limits.md#changes-of-colour-and-brightness)

VariXP was [tested on 60 random stars](../validation.md#limits-on-stars-that-do-not-change) for whether these limits are right.
