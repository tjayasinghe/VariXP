# Many stars at once

<!-- needs download -->
```python
import varixp as vx

table = vx.batch(["IQ Per", "SS Cyg", 203551385701760], "results")
```

You get a pandas table with one row per star, also saved as `results/summary.csv`, and a folder with the light curve of each star.
Several stars run side by side, in processes of their own.

## From a file

<!-- needs download -->
```python
table = vx.batch("stars.csv", "results", parameters=True, workers=6)
```

or without Python:

```
varixp batch stars.csv --out results --parameters --workers 6
```

The file is a plain list with one star per line, or a table with a column `source_id` or `name`. A column `period` (days) replaces
Gaia's period, and `epoch` is then the time of phase zero. An eclipsing binary in Gaia's catalogue keeps its eclipses.

:::{warning}
A number in the column `source_id` is taken as a DR4 number. For DR3 numbers, use a column `name` with `Gaia DR3 <number>`.
Do not let Excel open the file: it rounds Gaia numbers. VariXP refuses numbers that have lost digits.
:::

## What to compute

| Option | Adds |
|---|---|
| `fit=True` (default) | the pattern in Gaia's catalogue, and the test for a change of colour |
| `parameters=True` | temperature, dust, radius and luminosity |
| `binary=True` | both stars of every eclipsing binary that Gaia lists |
| `without_period="smooth"` | a smooth change in time for stars without a period |
| `figures=True` | a dashboard and a report for each star |

## When something goes wrong

A star that fails does not stop the others. The column `problem` says what happened, and `warnings` holds everything that VariXP
wants you to know about a result. **Read both before you use a row.** For example, a dwarf nova can come with a rotation period in
Gaia's catalogue. The fit then runs, the change of colour is real, and the warning says that the pattern misses the brightness.

Stop a run with Ctrl-C whenever you like. The same call continues where it stopped, and tries again the stars that had a problem.
`refresh=True` does everything again.

## How long it takes

Loading a new star takes from ten seconds to a few minutes, depending on how busy the Gaia Archive is. The analysis itself takes 10 to
30 seconds per star and process. Each process needs up to 1 GB of memory. VariXP never asks the Archive for more than about 12 things
at a time, so it never uses more than 12 workers, or 6 with `parameters` or `binary`.
