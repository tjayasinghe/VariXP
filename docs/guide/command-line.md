# Command line

Everything that most people need works without writing Python.

```
varixp demo                                 # try it on a star that comes with VariXP
varixp info "IQ Per"                        # what Gaia knows about a star
varixp report "IQ Per"                      # a figure and a report
varixp report "IQ Per" --parameters         # with temperatures and radii
varixp report 4285195248971297920 --smooth  # a star without a period
varixp period 6275814115655025024           # look for periods
varixp sensitivity 288832256435328         # how large a change would have been found
varixp explain 2020938380858128896         # what may cause the change
varixp line 4285195248971297920             # H alpha through time
varixp parameters "IQ Per"                  # temperature, dust, radius, luminosity
varixp binary "IQ Per"                      # both stars of an eclipsing binary
varixp batch stars.txt --out results        # many stars, one table
varixp screen "IQ Per"                      # which stars around it change colour
```

A star is a name, a Gaia DR4 number, `"Gaia DR3 <number>"`, or a position in quotes such as `"03:59:44.7 +48:09:04"`. Files go to the current
folder, or to the one you give with `--out`. `varixp batch` makes a folder `results`.

`varixp COMMAND --help` lists all options. These work for most commands:

| Option | Meaning |
|---|---|
| `--period DAYS` | use this period, not the one in Gaia's catalogue. A listed eclipsing binary keeps its eclipses |
| `--epoch DAYS` | time of phase zero, for a binary the middle of an eclipse, BJD(TCB) − 2455197.5. The default is the deepest minimum |
| `--format pdf` | figures as PDF, SVG or PNG |
| `--from FILE` | read the spectra from a file of your own, or choose `archive` or `bulk` |
| `--ignore-dpac-masks` | keep samples that ESA masked as outliers, for [a deep dip](change.md#a-deep-dip) |

## Set up once

```
varixp calibration --download   # ESA's calibration file, 1.9 GB, needed for every star but the demo
varixp dust-map --download      # only to get ready for working offline
```
