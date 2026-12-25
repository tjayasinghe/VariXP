# What makes it change?

A star can change its temperature or its size. Dust can pass in front of it, spots can turn into view, hot gas can add light, or a
single spectral line can change. `result.explain()` compares these causes and says which of them the data allow. Often that is more
than one, and then the answer is "cannot tell".

<!-- needs download -->
```python
import varixp as vx

star = vx.load(2020938380858128896)  # a Cepheid
found = star.fit().explain()
print(found)
found.plot()
```

```text
Most likely cause: temperature.
  temperature explains 100%  possible                temperature by 6.1% and size by a factor of 1.03
  dust        explains  80%  ruled out (6.1 sigma)   extinction A0 by 0.35 mag with Rv = 2.7
  hot light   explains  72%  ruled out (6.5 sigma)   light of 12500 K by 19% of the star's own
  spots       explains  71%  ruled out (5.7 sigma)   cover by 45% of the star, with spots at 0.85 T
  size        explains   0%  ruled out (5.6 sigma)   size by a factor of 1.10
```

![Colour against brightness of a Cepheid, with the track of every cause](../gallery/causes.webp)

Each point is one transit. Each line shows how the colour would follow the brightness if that cause worked alone. The Cepheid turns
bluer as it gets brighter, and a change of temperature predicts that best. Transits beside the red line are no surprise: the star
also changes its size, which moves it to the left or right.

The steady temperature and dust of the star come from [`star.parameters()`](parameters.md), so the first call downloads its models.
If you have them already, or want to choose the dust yourself, pass them on:
`result.explain(star.parameters(extinction=(0.31, 0.05)))`.

## The causes

| Cause | What it assumes |
|---|---|
| `temperature` | the star gets hotter and cooler, alone or together with a change of size |
| `size` | all colours change alike. A grey veil or a change of distance would look the same |
| `dust` | more or less dust in front of the star, with grains of any usual size (Rv from 2 to 6.5) |
| `spots` | cooler spots cover more or less of the star, up to half of it |
| `hot light` | something hotter than the star adds light, like the gas around a white dwarf |
| `line` | Hα or Hβ changes against the light beside it, and the rest of the spectrum does not |

## Read the answer

| It says | It means | `found.answer` |
|---|---|---|
| Most likely cause: … | every other cause on the list predicts the star clearly worse | its name |
| Cannot tell: … or … | these causes fit about equally well, or could not be tried | `None` |
| None of these causes explains the change | a free change of colour fits far better than any of them | `None`, and `found.unexplained` is true |

`found.possible` lists the causes that are left. `found["dust"]` holds the details of one: `possible`, `share` (how much of the change
of colour it explains) and `behind` (how much worse than the best cause it predicts, in errors). A cause is ruled out from 2.5 errors.

**Not tried** means that VariXP has no models for the change that this cause would need. The models end at 3,500 K, so spots cannot be
judged in stars below about 4,700 K, nor a change of temperature in the coolest stars. Such a cause stays on the list, because
nothing speaks against it.

The last column of the text says what each cause would need. Use your own judgement there: a cause that asks for something absurd is
unlikely, even if the colours allow it.

## What it does not say

- **It only compares the causes on this list.** A cause that is not on it, such as a second star, can look like one that is. A
  tight pair that pulls its stars out of shape looks like a change of temperature or size. VariXP warns if Gaia lists the star as
  eclipsing. For eclipses, use [`result.binary_parameters()`](binaries.md) instead.
- **Dust, spots and hot light must do it alone.** Only temperature may be joined by a change of size, as in a pulsating star. Dust
  together with a change of size could imitate many of them.
- **Most of the answer comes from how colour follows brightness.** The shape of the spectrum alone says little, because most
  causes simply make a star bluer or redder.
- **It is not a measurement.** The sizes in the last column belong to the best model of each cause and have no errors. For a
  pulsating star, [`result.parameters()`](parameters.md#through-a-cycle) measures temperature and radius with errors.
- **Cool stars** (below 4,000 K) are poorly described by the models, and VariXP warns. Expect "cannot tell" there.

## How often does it give an answer?

In [tests with 420 changes of known cause](../validation.md#the-cause-of-a-change), VariXP named a single cause 116 times and was right
every time. Otherwise it nearly always said that it cannot tell. A clear answer needs a large change:

| Change of brightness in G | A single, right answer |
|---|---|
| 3 to 10% | 7% |
| 10 to 30% | 36% |
| over 30% | 52% |

Dust, hot light and a change of size are named most often. Spots hardly ever are, because temperature and size together can do the same.
