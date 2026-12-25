# Which stars change colour?

You do not need to know a period, or even which star to look at. `vx.screen` reads thousands of stars and gives each one score.

<!-- needs download -->
```python
import varixp as vx

result = vx.screen("02:38:00 +07:15:00")
print(result)
result.candidates
result.plot()
```

```text
20 of 2431 stars probably change colour (score of 3 or more). Chance alone would give about 2.
83 more pass, but the light of another star in their spectra can explain it.
```

![Score of 2431 stars against their brightness, with the candidates marked](../gallery/screen.webp)

This takes a place in the sky, here in Cetus, and reads the block of ESA's bulk files that covers it, with all its stars brighter than
G = 16: one to three thousand stars, 130 MB to download, and five to twenty minutes of work. Or, without Python:

```
varixp screen "IQ Per"
```

## What the score means

The score says how rare such a star is among constant stars of the same brightness and colour:

| Score | Reached by |
|---|---|
| 1 | 1 in 10 constant stars |
| 2 | 1 in 100 |
| 3 | 1 in 1000. From here on a star counts as a candidate, unless you choose another `limit` |

It is one number, so you can sort by it. It rests on four signs, and `signs` names those that stand out:

| Sign | The colour |
|---|---|
| `scatter` | varies by more than the errors of the spectra |
| `visits` | is alike within a visit and differs between visits |
| `drift` | is alike in visits that follow each other, so it changes slowly |
| `brightness` | follows the brightness, in a star that changes by more than 2% |

A high score says **that** the colour changes. It does not say how, or how sure you can be of a period. Load the star for that:

<!-- needs download -->
```python
best = result.candidates["source_id"].iloc[0]
star = vx.load(best)
star.periodogram().plot()
```

The spectra of all stars with a score of 3 or more were kept, so nothing is downloaded twice.

## Close neighbours come first

Most stars with a high score are not variable. They have another star next to them, and Gaia caught more or less of its light in every
scan. VariXP asks the Gaia Archive about all stars above the limit. Those with such a neighbour stay in the table, with the reason in
the column `neighbour`, but they are not in `result.candidates`.

Gaia does not know every neighbour. So VariXP also compares the brightness of the spectra with that in the catalogue. If they hold clearly
more light than the star has, and its own changes cannot be the reason, the star is no candidate either.

`check=False` skips the question, for example to work offline. The result then says that nobody looked.

## Choose what to screen

| You have | Write |
|---|---|
| a place, by name, position or DR4 number | `vx.screen("IQ Per")` |
| a circle in the sky, in degrees | `vx.screen("IQ Per", radius=1)` |
| a file with many stars, such as one of ESA's bulk files | `vx.screen("XpEpochSpectrumGoldenSample_000_001_010.parquet")` |
| a list of stars | `vx.screen([203551385701760, 288832256435328])` or `vx.screen("stars.csv")` |

A circle can need many blocks. VariXP refuses to download more than 1 GB unless you allow it with `most`. The stars of a list are loaded
one by one, which is slow, so take a list only for stars that are far apart.

Finished blocks are kept. Stop a run whenever you like: the same call continues where it stopped.

## What it does not see

- **Small changes in faint stars.** The table shows how many waves and slow drifts, added to constant stars, got a score of 3 or more.
  The size is the gain of blue light on red light between the two extremes.

  | Size | G = 11 to 13.5 | 13.5 to 14.5 | 14.5 to 15.2 | 15.2 to 16 |
  |---|---|---|---|---|
  | 3% | 85% | 21% | 2% | 0% |
  | 5% | 100% | 88% | 45% | 6% |
  | 10% | 100% | 100% | 99% | 85% |

  Stars brighter than G = 11 do worse than the next ones, because the colour of constant stars scatters more there: 63% at a size of 5%.
- **Changes of brightness alone.** Two equal stars that eclipse each other keep their colour, and get no score for it.
- **One spectral line.** Only the balance of blue against red light counts.
- **Single events.** An outburst or a dip in one visit counts for little, because one strange visit also happens to constant stars.

The rate of false alarms is not the same everywhere. In three large patches of sky, 0.3 to 1.5% of the constant stars had a score of 2,
where 1% is expected. So take the score as a way to choose stars, and test each one that matters with
[`star.fit()`](change.md). [Tests](../validation.md#screens)
