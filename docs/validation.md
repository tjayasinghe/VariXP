# How well does it work?

Every number on this page comes from real Gaia DR4 data. The scripts for the three published stars, the Cepheids and the binaries
are in [`scripts/`](https://github.com/tjayasinghe/VariXP/tree/main/scripts). The other tests were run during development, and their
scripts are not included yet.

In short:

| Question | Answer |
|---|---|
| Does it see colour changes that are not there? | 2 false detections in 240 tries on 60 random stars, as expected at a threshold of 1% |
| Does it find a real change of 1%? | In 83% of tries for bright stars, 30% for faint ones |
| Is the size right? | The median is 99 to 100% of the truth |
| If it finds nothing, is the limit right? | Of new changes at the 95% limit, 95 to 97% were found |
| Are the scores of a screen right? | 1.1% of constant stars got a score of 2 and 0.09% a score of 3, where 1% and 0.1% were promised |
| If it names the cause of a change, is that right? | In all 116 cases, out of 420 changes of known cause. For most of the others it could not tell |
| Do the 68% intervals mean 68%? | They held the truth in 66% of 480 tries |
| Do the calibrated spectra agree with ESA's? | Within 0.9% in shape for the median star |
| Are temperatures and radii right? | For 97 published eclipsing binaries, temperatures differ by +0.8% ± 4.1% and radii by −0.3% ± 5.9% |

## Changes of colour

| Check | Result |
|---|---|
| Archive, bulk and local files | identical for the test star |
| False detections: 60 stars[^random], 3 random periods each | 0 of 180 (threshold 1%) |
| The same stars, one random period, slow change or pair of eclipses each | 2 of 60. With 999 shuffles in place of 99, one of them fails and the other has p = 0.005 |
| 1% colour slope added to the same 60 stars, 600 trials | found in 83% of trials in bright, 82% in middling and 30% in faint stars (brightness thirds) |
| 3% colour slope added to the same stars, 600 trials | found in 88%, 100% and 99% |
| Size of those slopes | median 99 to 100% of the truth |
| Intervals on those slopes, 480 fresh trials | the 68% interval held the truth in 66%, the 95% interval in 93% |
| Colour scatter of quiet stars, 400–500 against 750–900 nm | 6.5 mmag at G ≈ 11.5, 14.8 mmag at G ≈ 14.5 |

[^random]: Picked at random and never used to develop the detection test. Some may be among the 179 stars that
    measured the instrument's noise. Other trials with the same stars set how much intervals are widened (10%)
    when VariXP chooses its own settings.

The 1% and 3% here are the amplitude of the slope. Between its two extremes, blue light gains 2.5 times as much on red light, so in
the measure of the next section they are 2.5% and 7.5%.

## Limits on stars that do not change

[`star.sensitivity()`](guide/sensitivity.md) gives the size of a change that would have been found. To test it on the same 60 stars, new
changes of exactly that size were added to the raw spectra, and the whole analysis was repeated on each. The limit comes from a
faster calculation, so this also tests the shortcut.

| Check | Without a period | With a known pattern |
|---|---|---|
| Changes at the 95% limit that were found | 95% of 354 | 97% of 348 |
| Changes at the 50% size that were found | 49% of 236 | 55% of 232 |
| Median limit in bright, middling and faint stars | 2.2%, 3.3% and 6.3% | 2.8%, 3.0% and 5.9% |
| Stars that seemed to change themselves, at a threshold of 1%, and have no limit | 1 of 60 | 2 of 60 |

The patterns were 30 periods, 15 slow changes and 15 pairs of eclipses, all picked at random. With known periods, all 174 changes at
the limit were found: there the limit is slightly too careful.

Limits for a range of periods, from `result.by_period()`, are a little less exact. At periods of 10 to 100 days, 91% of the
changes were found where 94% were expected, and at longer periods 94% where 89% were expected.

| Check of the periodogram in colour | Result |
|---|---|
| The same 60 stars, highest peak with a false-alarm probability below 1%, 5% and 20% | 1, 2 and 12 stars |

## The cause of a change

[`result.explain()`](guide/causes.md) was tested with changes of known cause: temperature with and without a change of size, size
alone, dust, spots, hot light and Hα. They were added to the raw spectra of the same 60 stars, with random strengths, periods and
slow curves, and the whole analysis was repeated on each.

| Check | Result |
|---|---|
| Changes with a single cause as the answer | 116 of 420, all right |
| Changes of the whole spectrum whose true cause was ruled out | 0 of 360 |
| Changes called "none of these causes", although the cause was on the list | 3 of 420, all over 30% in G. The true cause was named as the closest |
| Stars without any change that got a cause | 1 of 120. The fit itself had found a change by chance |

| Added change | Single, right answer |
|---|---|
| under 3% in G | 2 of 50 |
| 3 to 10% | 10 of 142 |
| 10 to 30% | 42 of 116 |
| over 30% | 27 of 52 |
| Hα by less than 1 nm, 1 to 4 nm, over 4 nm of width | 3 of 19, 13 of 22 and 19 of 19 |

Of the changes over 10%, VariXP named hot light in 18 of 36, dust in 14 of 32, size in 13 of 24, temperature in 22 of 59 and spots in 2
of 17.

These changes were made with the same model atmospheres that VariXP then uses, so this does not test the models. An earlier round
found that two cool stars with spots were given the wrong cause, because there are no models for spots that cool. Such causes are
now listed as "not tried", and the numbers above come from new changes made after that.

Real stars, where the models are tested too:

| Star | Answer |
|---|---|
| Three Cepheids and two RR Lyrae stars | temperature in all five, as expected. It explains 89 to 100% of the change |
| A symbiotic star in outburst | none. Hot light comes closest, with 62% |
| A cataclysmic variable, 20 times brighter in outburst | none. Hα and Hβ change as well |
| A star with deep dips, each seen in one visit | cannot tell |

There is no test yet on a real star that is known to change by dust or by spots.

## Close neighbours

Stars from seven patches of sky, 400–500 against 750–900 nm. One patch set the first two limits of the
[warning](limits.md#changes-of-colour-and-brightness), and two others the limit for brighter neighbours. The table holds only stars
that did not set the limit they are counted under.

| Check | Result |
|---|---|
| Stars with a warning whose colour scatters by more than twice its errors | 78 of 125 |
| The same for stars without a warning, half of them with a fainter or more distant neighbour | 5 of 260 |
| A slow change of colour called *supported* | in 4 of 18 stars with a warning and 0 of 18 without a neighbour |
| Best period in colour close to one year or to 63 days, the rhythms of Gaia's scans | in 11 of 18 stars with a warning and 0 of 18 without a neighbour |

So about four in ten stars with a warning show nothing unusual. ESA's own table of crowded transits is not used. In the first patch,
only 110 of the 941 neighbours that it lists there are in Gaia's catalogue, and only 18% of the transits with a neighbour have an
estimate of its light, so the table cannot tell which ones matter.

If Gaia lists no such neighbour, VariXP compares the light in the spectra with the brightness in the catalogue:

| Stars with over 5% too much light, and more than half of their own range | Result |
|---|---|
| Constant stars without a close neighbour | 2 of 5370 |
| Published eclipsing binaries, RR Lyrae stars and long-period variables | 0 of 139, 0 of 10 and 0 of 36 |

## Windows that missed the star

In some transits, BP and RP hold only about 1% of the star's light, while Gaia's own G photometry of the same transit is normal. The
cause shows in the times: Gaia recorded the star twice at the same moment, and one of the two windows missed it. VariXP leaves a
transit out if a second one within a minute is at least 10 times brighter.

| Check | Result |
|---|---|
| Transits with under 10% of the light, in 2250 stars without a close neighbour | 1785 of 1805 have a normal second one at the same moment |
| How common it is | 1 in 40 transits at G = 10.5 to 12, 1 in 550 at G = 12 to 12.5, and hardly any in fainter stars |
| Transits left out in 289 other stars | 84. G photometry is normal in 77 of them and has no flux for 5. The other two are of one star, which the second windows show 50 times brighter |
| A star with two real dips, to about 7% of its light | both dips stay |

To see what it changes, the same trials were run with and without this rule:

| Trial | Without | With |
|---|---|---|
| False detections in the 60 random stars, 240 tries | 2 | 2 |
| Added slopes of 1% and 3% found in the 60 random stars | 65% and 95% of 120 each | the same |
| False detections in 60 constant stars with this fault, 240 tries | 1 | 2 |
| Added slopes of 1% and 3% found in those stars | all of 120 each | the same |
| Light curves of those stars with a false dip of 99% | 40 of 60 | none |

So the test of colour hardly noticed these transits, but light curves did.

33 of the 113 published binaries [below](#both-stars-of-an-eclipsing-binary) have such transits. They were fitted again:

| 33 binaries against published values | Without | With |
|---|---|---|
| Temperatures | +1.3% ± 4.4%, 89% within 10% | +1.6% ± 4.1%, 91% within 10% |
| Radii | −0.7% ± 4.0%, 89% within 10% | −0.7% ± 4.7%, 91% within 10% |
| With a warning of a third star or a misfit | 7 | 4 |

So the agreement is about as good as before. 24 of them change by less than a third of an error, and six by more than one. In five of
those six, one star grows, the other shrinks and the sum of both radii stays. HP Aur came much closer to its published radii, and IM
Per moved away from them.

The whole comparison below was then repeated with this rule, and so were the affected systems of the [catalogue](catalogue.md). Three
binaries lost their warning, so 97 count there and no longer 94. The scatter grew from 3.9 to 4.1% in temperature and from 5.3 to 5.9%
in radius. Most of that is not due to the rule: in the 68 binaries without such transits the scatter of the radii also grew, from 6.0 to
6.4%, although the typical radius changed by only 0.1%. The other checks with binaries on this page were not repeated.

## Screens

[`vx.screen()`](guide/screen.md) compares each star with constant stars: those that Gaia's variability analysis calls
`NON_VARIABLE`, without a close neighbour. There are 5368 of them, in 13 patches of sky. The script is `scripts/measure_screen.py`.

| Check | Result |
|---|---|
| Constant stars with a score of 1, 2 and 3, judged by a table that was made from the other half of them | 10.2%, 1.06% and 0.09%, where 10%, 1% and 0.1% were promised |
| The same for a score of 2 in each of three large patches | 0.3%, 0.9% and 1.5% |
| Changes of brightness by 10 to 50%, equal at all wavelengths, added to the constant stars | 0.8% got a score of 2, and 0.06% a score of 3 |
| 60 random stars that were not used for the table | 1 star with a score of 3, and it has a close neighbour |
| Spectra too bright for the star by more than 5% and by more than half of its range | 2 of 5370 constant stars, and none of 139 eclipsing binaries, 10 RR Lyrae stars and 36 long-period variables |
| 139 published eclipsing binaries that were not used either | 57% with a score of 3, and 75% with a score of 2 |

Above a score of 3.5 there are too few constant stars to test it: 3 were found where 2 were expected.

The three large patches hold 5611 stars, and 245 of them have a score of 3 or more. A close neighbour explains 183, and four more have
spectra that are 45 to 60% too bright for the star. Of the 58 that are left, Gaia lists 56 as variable, although VariXP did not use that. The other way round, only 7% of the 863 stars that Gaia lists as
variable and that have no close neighbour pass. Most of them change by too little, or at all wavelengths alike.

| Class in Gaia DR4, without a close neighbour | Stars | Score of 3 or more |
|---|---|---|
| RR Lyrae | 10 | 100% |
| Long-period variables | 36 | 58% |
| Eclipsing binaries | 19 | 53% |
| Short-timescale variables | 121 | 40% |
| Rotating stars with spots | 416 | 6% |

Changes of known size were added to each constant star, after the step that removes the instrument. Waves had periods of 0.2 to 30
days, slow drifts 200 to 3000 days. Dips last for 8% of a period, and bursts fade within 30 days.

| Found with a score of 3 | G = 11 to 12.5 | 12.5 to 13.5 | 13.5 to 14.5 | 14.5 to 15.2 | 15.2 to 16 |
|---|---|---|---|---|---|
| Wave of 5% | 100% | 99% | 78% | 24% | 1% |
| Drift of 5% | 100% | 100% | 97% | 65% | 10% |
| Dip of 5% | 52% | 37% | 10% | 1% | 0% |
| Burst of 5% | 58% | 37% | 15% | 11% | 4% |
| Wave of 5% in a star that also changes its brightness by 50% | 100% | 100% | 99% | 96% | 76% |

## Published stars, repeated

`python scripts/benchmarks.py` downloads three stars and compares VariXP with published work.

| Star | Compared with | Result |
|---|---|---|
| Cepheid 2020938380858128896 | Gaia's own photometry | measured change / VariXP: 1.000 ± 0.002 in G, 1.000 ± 0.003 in RP, 1.013 ± 0.004 in BP, 1.04 ± 0.01 in BP − RP; scatter 2 to 4 mmag |
| Symbiotic star 4285195248971297920 | the recipe in [DPAC's XP paper](https://arxiv.org/abs/2612.18888), run on the same spectra | medians agree within 0.2% and the scatter is 1% from 550 to 980 nm (630 to 680 nm not compared); Hα over continuum runs from 2.03 to 4.96, against 2.02 to 5.04; TiO bands span the same range of depth |
| Dip star 420785642573832576 | dust slopes in [Wolk & Guillochon](https://arxiv.org/abs/2612.21476) | 0.25 (0.11 to 0.43) against 0.22 ± 0.19; 0.79 (0.54 to 1.00) against 0.87 ± 0.28 (0.51 ± 0.24 with the red edge); 1.30 (0.95 to 1.68) against 1.33 ± 0.56 |

- The Cepheid's change in BP is 1.3% smaller than the photometry gives, which makes its colour change 4% too
  small. The cause is not known.
- VariXP does not call the dip star's colour change *supported* (p = 0.1). Each state of the dip was seen in one
  visit, so it cannot be tested on visits left out of the fit.

## Calibrated spectra

97 stars with BP − RP from 0 to 3.3 were compared with ESA's own DR4 mean spectra. The shape agrees within 0.9%
for the median star, from 450 to 950 nm without 625 to 690 nm, and the brightness within 0.1%. Of the 97 stars, 54
agree within 1%, and 15 differ by more than 2%, mostly faint or red ones.

## One spectral line

| Check | Result |
|---|---|
| False alarms: 400 quiet stars, 20 wavelengths each | 0.5% of 8,000 tests fall below the 1% level |
| The same in stars where one line does not describe the change, such as other variable stars | 2 to 4% |
| Changes of known size added to 48 quiet stars, 7 lines | median size 99 to 100% of the truth; the 68% interval held it in 65 to 75% of cases, the 95% interval in 92 to 97% |
| Steady width against ESA's mean spectra, 94 stars | rms difference 0.18 nm |
| Hα of the symbiotic star against its spectra near 28 dates | the two agree (correlation 0.93) |

## Temperature, dust, radius and luminosity

| Check | Result |
|---|---|
| Against ESA's own parameters, 79 stars above 4,000 K | median difference and scatter: temperature +0.8% ± 1.8%, A0 +0.01 ± 0.08 mag, radius −1.8% ± 2.5%, luminosity +2% ± 6%; 74 of 79 temperatures within 5% |
| The same, 22 stars below 4,000 K | temperature +3% ± 3%, A0 +0.24 ± 0.21 mag, radius −7% ± 5%; the models miss these spectra by about 11% |
| The same with the dust map, 73 stars above 4,000 K | temperature −1.1% ± 2.1%, radius −0.4% ± 2.4%. The map gives 0.14 mag less dust than the spectra alone |
| Temperatures of 47 of these stars against Gaia's RVS spectra | +3.4% ± 6.5% with the map, +5.3% ± 5.8% without, +4.5% ± 6.4% for ESA |
| Radii of 26 red dwarfs against [their infrared brightness](https://arxiv.org/abs/1501.01635) | +4.8% ± 3.6% with the dust map, +3.2% ± 3.1% without, +11% ± 5% for ESA |

ESA's parameters come from the same Gaia spectra, so the comparison tests the method, not the truth.

### Cepheids

The radii of 65 Cepheids, 62 of them without a warning, were compared with
[13 published period–radius relations](https://arxiv.org/abs/2602.11994). `python scripts/cepheid_radii.py`
repeats the test, with the dust map unless you add `--dust spectrum`.

| Check | Result |
|---|---|
| Radius of a 10-day Cepheid | 71.0 ± 1.0 solar radii with the dust map, 70.5 ± 1.0 without, 61 to 74 in print |
| Period–radius relation | log R = 1.851 + 0.716 (log P − 1). Slopes in print run from 0.65 to 0.77 |
| Scatter around it | 9%, with the dust map and without |
| Temperatures of 54 of them against Gaia's RVS spectra, as calibrated by ESA | +3.2% ± 4.8% with the dust map, +5.0% ± 4.8% without; ESA's own XP temperatures give −13.1% ± 6.6% |

![Radii of 65 Cepheids](gallery/cepheid_radii.png)

The published radii do not come from Gaia spectra, but the rule for overruling the dust map was chosen with these
stars. The largest misses are Cepheids that pulse weakly.

### Through a cycle

Pulsations were added to 55 real stars, with temperature changes of 190 to 690 K and radius changes of 2 to 12%. In
the 51 stars without a warning, the median size was 101% of the truth in temperature and 103% in radius, with a
typical error of 9 K and 0.35%. The 68% intervals held the true curves 83% and 76% of the time. The pulsations were
made with the same model atmospheres as the fit, so they do not test the models. Trials on 24 of the 55 stars set part
of the error bars.

## Both stars of an eclipsing binary

![Temperatures and radii of 113 eclipsing binaries](gallery/binaries.png)

The published values come from velocities and light curves from the ground. The figure leaves out the LAMOST binaries
and six hotter than 20,000 K. `python scripts/binaries.py` repeats the test. `--dust published` and `--dust spectrum`
give the other rows.

| Sample | Temperatures | Ratio of temperatures | Radii | Within 10% |
|---|---|---|---|---|
| **97 published binaries** without a warning of a third star or a misfit | +0.8% ± 4.1% | 0.0% ± 2.6% | −0.3% ± 5.9% | 92% of temperatures, 86% of radii, 97% of the sums of both radii |
| 56 of these, not used to develop the fit | +0.7% ± 4.0% | +0.1% ± 2.8% | −0.4% ± 6.8% | 89% of temperatures, 82% of radii |
| 97 without the dust map | +2.2% ± 3.9% | −0.1% ± 2.4% | −0.8% ± 5.6% | 91% of temperatures, 84% of radii |
| 73 with published dust in place of the map | +0.5% ± 3.3% | +0.2% ± 2.1% | +0.1% ± 6.1% | 96% of temperatures, 86% of radii |
| 23 binaries of the LAMOST survey, with less exact radii | +2.1% ± 4.4% | | −3% ± 15% | |
| Companions added to 46 quiet stars, 92 binaries | +0.8% ± 1.7% | +0.1% ± 0.8% | −2% ± 4% for star 1, +3% ± 10% for star 2 | |

- The 68% intervals of the 92 added companions held the truth 61 to 68% of the time, before published binaries
  widened them. The companions were made with the same model atmospheres as the fit, so they do not test the models.
- The error bars of two-star fits were set in an earlier run, in which 95 binaries had no such warning. When only the
  39 used in development or only the other 56 set them, 63 to 76% of the temperatures and radii of the others agreed within one error.
- The rule for when a spectrum may overrule the dust map was chosen with the Cepheids, the red dwarfs and those 39
  binaries, so they do not test it independently. The other 56 and the LAMOST binaries do. The rule did as well there
  as always or never overruling the map, but only 12 new ones fall where it acts.
- The same test exposed a fault in the search for the best fit. The table was made after that was fixed.
