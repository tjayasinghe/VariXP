# What to watch out for

VariXP prints a warning when it recognises one of these situations in your star. Read this page before you publish a
number.

## Calibration of the spectra

- **Bright stars** (about G < 11): calibrated spectra show a false spike near 640 nm of 10% or more, where BP hands over
  to RP. GaiaXPy's own epoch matrices give 10 to 20%. ESA's mean spectra do not have it.
- **Where BP meets RP** (636 to 680 nm), other stars are 1 to 2% brighter than in ESA's mean spectra.
- **Faint red stars**: single wavelengths can differ from ESA's mean spectrum by 5 to 25% below 520 nm, where these
  stars give little light. The error bars there are 4 to 11%.
- **Changing stars**: the steady spectrum is not ESA's mean, because VariXP gives every transit a free brightness. In
  the showcase binary they differ by 3 to 5%, and averaging explains about half of that. The rest is not explained.
- **Very bright stars**: ESA's mean spectra of two Cepheids at G = 6 to 7 are badly distorted. VariXP warns about both.

## Changes of colour and brightness

- **Close neighbours**: Gaia scans a star in a different direction each time, so more or less light of a close neighbour
  gets into the spectrum. That can look like a change of colour, even one that passes the test. VariXP looks for neighbours in
  Gaia's catalogue and warns about those within 1 arcsecond that have at least 1% of the star's light, within 2 with at least
  5%, or within 3 if they are brighter than the star. Distrust a period near 63 days or one year above all. VariXP does not
  correct the spectra. [Tests](validation.md#close-neighbours)
- **Neighbours that Gaia does not list**: VariXP also warns if the spectra hold over 5% more light than the star has in Gaia's catalogue,
  and more than its own changes could add. Fainter ones stay unnoticed, and a star that changes a lot hides more. This check needs
  the catalogue, so it does not run offline.
- **Lines and bands**: the colour model is smooth in wavelength, so it cannot follow them. Use
  [local spectra](guide/spectra.md#when-lines-or-bands-change).
- **A limit from `star.sensitivity()`** is about smooth changes of colour with the pattern that you chose, not about brightness,
  lines or single events. It holds for 95% of random phases, so one unlucky phase may still hide a larger change.
  [More](guide/sensitivity.md#what-it-does-not-say)
- **The score of `vx.screen()`** says how rare a star is among constant stars, not how large its change is. Most high scores come from
  close neighbours. VariXP marks those that Gaia lists, and stars whose spectra are too bright. In some patches of sky there are more false alarms than in others.
  [More](guide/screen.md#what-it-does-not-see)
- **The cause of a change**: `result.explain()` only compares the causes on its list, and dust, spots and hot light must do it
  alone. It was tested mostly with changes made from the same models that it uses, so those tests cannot show errors of the models.
  Only pulsating stars tested it on real changes of known cause. [More](guide/causes.md#what-it-does-not-say)
- **Total depth** of a change that is equal at all wavelengths relies on the brightness scale. It is tied to G
  photometry when that is available, and the result says so when it is not.
- **Slow trends** (`Smooth`): shuffled visits cannot imitate slow calibration drift. Be careful. The curve can also
  overshoot next to a short, deep dip. VariXP warns when it misses whole visits.
- **One spectral line**: broad molecular bands look like lines. In M dwarfs the steady width of Hα is about 5 nm too high. A change of
  the line is safer than its steady width. Only one star with a real change was tested. [More](guide/lines.md#what-it-cannot-do).
- **States seen in one visit**: 68% intervals are too wide. They held the truth in 78 to 96% of 245 trials.
- **An eclipse depth** is the light lost, not the spectrum of one star.

## Temperature, dust and radius

- **Temperature and dust** look alike in one spectrum. Behind much dust, or without the dust map, a few stars
  allow two very different answers, and VariXP then warns. One of 65 Cepheids, behind about 9 mag of dust, comes out
  at 30,000 K and far too small.
- **The dust map helps samples more than single stars.** It removes most of the common offset in temperature. But the
  typical error for a star in a binary falls only from 3.2 to 2.7% (2.4% with published dust), because the map is wrong by
  different amounts in different places.
- **Without a good parallax** the dust comes from an average over all possible distances. In 109 stars this moved the temperature by
  −0.8% ± 1.1% against a fit that knew the distance. There is then no radius and no luminosity.
- **The dust map misses dense dust.** For Cepheids behind more than 5 mag it finds about half of what the spectra need.
  VariXP then mostly follows the spectrum, and warns when the two disagree.
- **Without ESA's mean spectrum** (offline, or when the Archive fails), VariXP uses its own steady spectrum. In 8 of 10
  test stars, all brighter than G = 11, the models then missed it badly and the temperature moved by up to 6%, and by
  half in one hot star. VariXP warns about the misfit.
- **Cool stars**: below about 4,000 K the model atmospheres misfit, and the parameters are rough.
- **Errors on radii** can be too small. The Cepheids scatter by 9%, but their error bars are about 4%.
- **Cepheids that pulse weakly** are often far too bright for their parallax: 16 of 38, against 25 of 436 others. Light
  from another star, or a wrong class, would explain both. Neither is proven. Cepheid 2020938380858128896 is one of
  them and comes out 1.6 times larger than published relations give (88 ± 3 solar radii).

## Through a cycle

- **Bumps in a radius curve** depend on the number of harmonics. In the RR Lyrae star, one to six harmonics predict new
  visits equally well. The size of its radius change runs from 2.0 to 3.6%.
- **The largest changes in radius** are less certain than their error bars say: 61% of those intervals held the truth,
  not 68%.
- **Eclipsing stars** through their cycle are fitted as one star. Those temperatures and radii are not physical, and
  VariXP says so. Use [`binary_parameters`](guide/binaries.md) for the two stars.

## Two stars of a binary

- **Fits run hot without the dust map.** VariXP then finds about 0.05 mag more dust than published for the test
  binaries, and both stars come out about 2% too hot.
- **Error bars** include 3.6% for both temperatures at once, 2.5% for both radii at once and 1.3% for the ratio of the
  radii, which the fit cannot know. With these, 70% of the published temperatures and 64% of the radii agree within one
  error, but only 93% and 89% within two, so large misses are more common than usual.
- **Only one deep eclipse**: when VariXP warns that it sees only one, do not trust the temperature of the second star.
  In two of six such binaries it was 40 to 60% too low.
- **Half the true period**: Gaia lists it for 7 of 57 known binaries, whose two eclipses look alike. VariXP warns when
  only one deep eclipse is seen.
- **Hot binaries**: above 20,000 K Gaia's spectra say little about the temperature. In five binaries the typical error
  was 8.5%.
- **Close binaries**: the stars are treated as spheres that do not heat each other. VariXP warns when either radius
  exceeds a quarter of the separation, which includes the 0.24-day showcase star.
- **Light from a third star** is not fitted. It makes eclipses shallower and the radii wrong. VariXP warns about
  disturbed astrometry, which the three test binaries with more than 5% of such light all had. It also warns when both
  eclipses are much deeper in blue than in red, which two stars alone cannot do. That needs a cool and bright third
  star. V453 Cep and the showcase star look like this. Neither is proven.
- **Partial eclipses** of similar stars allow a range of radius ratios. Then the sum of the radii is good and the single
  radii are not. The printed range says so. When a separate solution is nearly as good, VariXP names it in a warning.
