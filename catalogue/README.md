# Eclipsing binaries, first catalogue

Temperatures and radii of both stars in 141 eclipsing binaries, from Gaia DR4 epoch spectra, G brightness,
parallax, 2MASS and WISE, with dust from the 3D map of Wang et al. (2025).
[`scripts/catalogue.py`](https://github.com/tjayasinghe/VariXP/blob/main/scripts/catalogue.py) builds
[binaries.csv](https://github.com/tjayasinghe/VariXP/blob/main/catalogue/binaries.csv) from
[stars.csv](https://github.com/tjayasinghe/VariXP/blob/main/catalogue/stars.csv).

**Only four systems pass every check.** Three of them are new measurements. XY Cet was already one of
VariXP's test binaries. In 130 of the 141, a star is too large for its orbit to be treated as a sphere, so
those values are rough. The sample shows that the pipeline runs from start to end. It is not a survey.

| System | G | Period (days) | Temperatures (K) | Radii (Rsun) |
|---|---|---|---|---|
| XY Cet, 2015099871749760 | 8.7 | 2.7807 | 8,270 ± 340 and 7,910 ± 320 | 1.96 ± 0.06 and 1.80 ± 0.06 |
| ASASSN-V J030900.48+153801.1, 31297804643394432 | 13.3 | 4.2147 | 5,930 ± 230 and 5,180 ± 200 | 1.69 ± 0.05 and 0.89 ± 0.03 |
| CSS_J024545.4+042702, 5790582283230848 | 13.9 | 0.8662 | 5,480 ± 210 and 4,370 ± 180 | 0.88 ± 0.03 and 0.73 ± 0.04 |
| ASASSN-V J031143.76+125718.3, 29393179921430912 | 13.9 | 1.2412 | 5,520 ± 230 and 5,320 ± 220 | 1.08 ± 0.05 and 1.21 ± 0.05 |

In the three new systems, only three to eight cycles were seen near the middle of each eclipse.

## Selection

Taken unchanged from the timing screen that started this project. It covers one patch of sky (ESA's bulk
region 000, sector 001) with 506 binaries in `gaiadr4.vari_eclipsing_binary`:

1. median G brighter than 16, and both eclipses deeper than 0.1 mag in Gaia's model: 175 systems;
2. seen in at least three different cycles in the middle half of each eclipse, and in at least ten transits
   outside both: 141 systems. A recount from the downloaded spectra gives the same numbers for all 141.

These cuts favour wide eclipses, so they mostly picked stars that nearly touch: 106 of the 141 have periods below
half a day. The sample is neither complete nor typical.

## Flags and quality

The cuts, flags and qualities were written down before any system was fitted, with two exceptions. The test of
the period was replaced when its first version failed on narrow eclipses, without using any fit. The flag
`mass` was added after the fits, with a limit taken from the test binaries. A flag never removes a system.

| Flag | Raised when | Systems |
|---|---|---|
| `close` | a radius exceeds a quarter of the separation | 130 |
| `misfit` | the model misses the eclipses by more than 2.5% or the spectrum by more than 8% | 45 |
| `mass` | the orbit needs a total mass more than 0.1 dex from what such stars usually weigh | 34 |
| `astrometry` | Gaia's `ruwe` is above 1.4 (11 systems) or missing (21) | 32 |
| `third_star` | both eclipses are much deeper in blue than in red | 13 |
| `cool` | a star is below 4,000 K, where the model atmospheres misfit | 10 |
| `period` | Gaia and VSX disagree about the period, and G cannot settle it | 3 |
| `parallax` | the parallax is below 10 times its error | 3 |
| `one_deep_eclipse`, `few_in_eclipse`, `hot` | see [what to watch out for](https://tjayasinghe.github.io/VariXP/limits.html#two-stars-of-a-binary) | 0 |
| `radius_ratio` | the 68% range of the ratio of the radii spans more than 30%, or a separate solution is nearly as good | 74 |
| `dust` | the dust map was not used, or the spectrum disagrees with it | 9 |

* **A**: no flag. 4 systems.
* **B**: only `radius_ratio` or `dust`. The temperatures hold, the single radii less so. No system.
* **C**: any other flag. Treat the values as rough. 137 systems.

**Why `mass` matters.** VariXP assumes that stars have usual masses for their temperature and radius. In the run
that set this limit, 95 test binaries had no warning. Three needed a total mass more than 0.1 dex (26%) away from that, and all three
fits were wrong by more than 10% in temperature and in radius. Of the other 92, about 9% were that wrong in
temperature. Three is a small number. Stars that have exchanged mass would raise the flag too, even with a good
fit. ASASSN-V J032832.90+124942.1 may be such a pair.

## Checks

* **Periods.** The International Variable Star Index (VSX) lists 139 of the systems, and 126 periods agree. In
  10 of the other 13, Gaia's own G brightness favours Gaia's period, and 3 stay open. One of the 10,
  31297804643394432, was settled by hand: at the same distance from mid-eclipse its two eclipses differ by 0.12
  to 0.15 mag, so VSX's half period is wrong. Gaia's radial velocities then confirmed 4.2147 days.
* **Gaia's own solutions.** Gaia DR4 fitted the G light curves of 59 of the systems (`nss_two_body_orbit`). In 6
  separated systems, the sum of VariXP's relative radii is 1.1% smaller than Gaia's with a scatter of 1.7%, in 53
  close ones 6.8% smaller with a scatter of 5.7%. In 31297804643394432 the sum is 7% smaller and Gaia's temperature
  ratio is 0.77, not 0.87. Gaia assumed a star of 15,000 K there. The measured eclipses lose light in the ratio 0.50, and
  VariXP's temperatures predict 0.51. Its masses, 1.10 and 0.78 suns in `nss_masses`, fit the 1.14 and 0.81
  that VariXP's orbit needs.
* **A fit to distrust.** In 20239676900763008 (C, uncertain parallax) the eclipses that Gaia lists lose light in the
  ratio 0.31, and the fit gives 0.14. It passes through every measurement, but none was taken near the middle of the
  deeper eclipse.
* **Other stars.** Of the 21 systems without a `ruwe`, Gaia lists 20 with a sign of another star: an outer orbit,
  an accelerated or shifting position, or a resolved neighbour. Eleven have an outer orbit, so a third star
  (column `outer_period`). In 3 systems a neighbour within 3.5" adds more
  than 5% to the light: 23924449603080960, where it is 1.9 mag brighter than the binary, 22154545120043648 and
  27597089022605824. All are quality C. The neighbour of 29393179921430912 (A) adds 0.8%.
* **Published values.** Only XY Cet has measured masses and radii in the lists searched. VariXP finds 8,273 and
  7,914 K against 7,870 and 7,620 K, and 1.96 and 1.80 against 1.88 and 1.78 Rsun.
* **How rough is quality C?** Sixteen close systems have published light-curve solutions (Sun et al. 2020 and
  Latković et al. 2021). VariXP's temperatures are 1.5% higher with a scatter of 6.5%, single radii 5% lower
  with a scatter of 15%, and the size of both stars together 7% smaller. That is what treating stretched stars
  as spheres should do. Those solutions take one temperature from a colour, so they are not exact either.
* **A better search.** The comparisons with Gaia's own solutions and with published light curves, and the test
  without the dust map below, used the first version of this table. The search for the best fit improved after that.
  The median temperature and radius changed by less than 0.3%. A temperature or radius changed by more than 5% in
  38 systems, all of quality C. Three of them (6964963781036800, 14994010003806592 and 22581774106859520) got a
  very different and much more likely solution.
* **Windows that missed the star.** Gaia sometimes records a star twice at the same moment, and one of the two windows
  misses it. VariXP now leaves such transits out. Eight systems had one or two of them and were fitted again. All are
  still of quality C. In 6964963781036800, 31320692524570624 and 33020601924851072, which nearly touch, the smaller star
  is now the larger one. In 30397755591513728 the cooler star is now the hotter one. The sum of both radii changed by
  18% in 33020601924851072 and by less than 5% in the other seven.
* **Dust.** Without the dust map, the three new systems come out 2 to 6% hotter and 1 to 4% smaller. That is about
  one error.
* **Cool pairs.** Two well-separated pairs of red dwarfs (7267569996778112 and 10260990403405184) come out with
  0.6 to 1.1 mag more dust than the map has. The models misfit such stars, so neither the dust nor the
  temperatures can be trusted. Better models for cool stars would make them useful.

## Columns

`_low` and `_high` are the 68% limits. They include the errors that a fit cannot know, as tested on 97
published binaries without a warning of a third star or a misfit. There, 67% of the values agree within one error, but
only 90% within two.

| Column | Meaning |
|---|---|
| `source_id`, `name`, `ra`, `dec`, `g`, `bp_rp` | Gaia DR4 number (read it as an integer), name in VSX, position and brightness |
| `period`, `vsx_period`, `vsx_type` | days, from Gaia and from VSX, and the type in VSX |
| `period_check` | `same`, `gaia` (Gaia's period is better), `unclear`, or `not in VSX` |
| `quality`, `flag_*` | see above, 1 = raised |
| `teff1`, `teff2`, `teff_ratio` | temperatures in K. Star 1 is behind in Gaia's primary eclipse |
| `radius1`, `radius2`, `radius_ratio` | in solar radii |
| `relative_radius1`, `relative_radius2` | radius divided by the separation |
| `luminosity1`, `luminosity2` | in solar luminosities |
| `a0`, `map_a0` | extinction in mag at 541.4 nm, fitted and from the dust map |
| `mass_excess` | total mass that the orbit needs, relative to the usual mass of such stars, in dex |
| `distance`, `inclination`, `eccentricity` | pc, degrees, and a number |
| `parallax`, `parallax_error`, `ruwe` | mas. The parallax has ESA's correction. Seven come from DR3 or use a mean correction |
| `outer_period`, `outer_period_error` | days, of the orbit with a third star in Gaia's `nss_two_body_orbit` |
| `cycles1`, `cycles2`, `outside` | cycles in the middle half of each eclipse, transits outside both |

Data: ESA/Gaia/DPAC, 2MASS, WISE, VSX.
