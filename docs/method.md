# How it works

## Why the raw spectra are not enough

Gaia looked at every star dozens of times. DR4 releases the BP and RP spectra of each visit, but only partly
calibrated. Each transit crossed the detectors at its own place, so it has its own wavelength sampling and its own
response. If you simply compare the raw samples of a constant star, its blue-to-red colour seems to scatter by about
70 mmag.

VariXP never compares transits directly. It predicts what each of them should look like and compares the prediction with
the data. Constant stars then scatter by only 6.5 mmag at G ≈ 11.5.

## The model

Every transit is predicted from three parts:

1. **one steady spectrum** of the star, in the basis that Gaia uses for its mean spectra;
2. **the response of the instrument** for exactly that transit, from ESA's calibration file through
   [GaiaXPy](https://gaia-dpci.github.io/GaiaXPy-website/);
3. **a smooth change** in time and wavelength, which is what you want to know.

```{math}
y_{ei} = s_e \sum_j A_{e,ij}\, h_0(u_j) \Big[ 1 + \sum_{k,m} H_k(t_e)\, S_m(\lambda_j)\, r_{km} \Big] + \text{noise}
```

| Term | Meaning |
|---|---|
| $A_e$ | instrument response for transit $e$ |
| $h_0$ | steady spectrum |
| $H_k(t)$ | pattern in time: harmonics, eclipses, a template, a smooth curve or separate states |
| $S_m(\lambda)$ | smooth functions of wavelength, shared by BP and RP |
| $r_{km}$ | the answer: the fractional change by wavelength and time |
| $s_e$ | one brightness for each transit, tied to Gaia's G photometry |

BP and RP are fitted together with one brightness for each transit. That is what makes small changes of colour visible.

Some transits cannot be used, and `star.quality()` gives the reason for each. One reason is easy to mistake for an eclipse: a
[window that missed the star](validation.md#windows-that-missed-the-star), so that nearly all of its light is lost. VariXP only
leaves it out if a second window at the same moment shows the star at least 10 times brighter. A star cannot have two
brightnesses at once, so a real eclipse always stays.

## Is the change of colour real?

VariXP calls a colour change *supported* only if it passes two tests.

- **It predicts visits that were left out of the fit**, and does so better than all of 99 repeats in which the times of the
  visits were shuffled. Each repeat chooses its settings again, so the choice of settings cannot fake a detection.
- **The gain survives leaving out any one CCD strip**, so it does not come from one detector.

Results that fail are still drawn, but every figure says so.

## What would have been found

If a star shows no change, VariXP can say [how large a change it would have found](guide/sensitivity.md). It adds changes of
known size to the star's own transits, with their real times, noise and faults, and repeats the test on each. The limit is the size
from which 95% of them are found.

- **With a known pattern**, the test is the one above, with its 99 shuffles and all choices of settings.
- **Without a period**, the test is the highest peak of the periodogram in colour, against 40 shuffles of the visits. The height
  that a peak needs is worked out with the change in place. A real change is shared by all transits of a visit, so
  shuffled visits then show higher peaks than those of a quiet star. A fixed height would make the limits too good.

## One score for many stars

[`vx.screen()`](guide/screen.md) has no period to test, so it asks how unusual a star is.

- **One number per transit**: the balance of blue against red light, with the brightness left free. Transits that are 20 times brighter or
  fainter than usual are left out as well, because they hold another star or an artefact.
- **Four signs** speak for a change: too much scatter, agreement within a visit, agreement between visits that follow each other, and
  a colour that follows the brightness.
- **Constant stars are the measure.** Shuffling a star's own transits would not be fair, because the instrument makes the colour of
  every star follow its brightness a little. So the first three signs are compared with those of 5368 constant stars, at the same
  brightness and colour, and the score says how many of these reach as much. The fourth is a test of its own, for stars
  whose brightness changes by more than 2%.

## What causes a change

[`result.explain()`](guide/causes.md) compares causes: temperature, size, dust, spots, hot light and lines.

- **Each cause becomes a track.** Model atmospheres, the Fitzpatrick (1999) dust law or a black body say how the spectrum changes as the
  cause grows, and ESA's instrument model says what Gaia records of it. Eight kinds of dust, five of spots and up to 14
  temperatures of hot light are tried.
- **The brightness fixes the colour.** A cause that works alone says how much light is lost for every change of colour. So the
  brightness of a transit predicts its colour, and nothing is adjusted from transit to transit. A change of temperature may also come with a
  change of size. It then follows the pattern in time instead.
- **Unseen visits decide.** Every cause predicts the visits left out of its fit, as in the test of the change itself. A cause is
  ruled out if it does worse than the best one by 2.5 times the scatter between visits. If a free change of colour does far better than
  every cause, the answer is that none of them is enough.
- **No verdict without models.** A cause whose models end before the change that it would need is not ruled out, but listed as not
  tried.
- **Hα and Hβ are left out** of this comparison and tested on their own, against the light beside them. If only a line changes, the
  line is the answer.

A change of size is never ruled out if the change of colour itself is not supported.

## Temperature, dust, radius and luminosity

VariXP takes the flux of a [Castelli & Kurucz (2004)](https://archive.stsci.edu/hlsp/reference-atlases) model star, adds
dust with the Fitzpatrick (1999) law, and passes it through ESA's own instrument simulator. It compares the result with
the coefficients of ESA's mean spectrum, using their full covariance, and with 2MASS and WISE. The parallax, with ESA's
own correction, turns the size on the sky into a radius.

**Dust** is hard to tell from temperature in a spectrum, so by default it comes from the 3D map of
[Wang et al. (2025)](https://arxiv.org/abs/2509.07640) at the star's distance. The error adds the scatter of stars around
the map, the error of the distance, and 6% for differences in the dust itself. A spectrum that clearly disagrees may
overrule the map in two cases where the map did harm in tests: where it gives more than 1 mag, and in stars below about
4,300 K.

If the parallax is poor, VariXP averages the map over all distances that the parallax allows, and the error grows to match. Away from
the plane of the Milky Way most stars lie behind all the dust, so this still works well. A star that may have much more dust
behind the last star of the map is fitted without it, and VariXP says so.

**Through a cycle**, dust, metallicity and mass stay fixed. Only the *change* from the mean spectrum is fitted, so constant
errors in the calibration and the models cancel. That is why a change of temperature is known far better than the
temperature itself.

## One spectral line

A smooth change of colour cannot follow a line. For [one line](guide/lines.md), VariXP fits each transit again, but only near the
line and on the samples as measured. The fit has the steady spectrum times a smooth change, a small shift along the detector, and a
line of free strength with the shape that ESA's instrument model gives it in that transit.

## Both stars of an eclipsing binary

The colour of the light lost in the two eclipses shows how the temperatures differ, and the mean spectrum fixes their level
and the dust. The depth and shape of the eclipses in G give the radii relative to the orbit, and the parallax gives them in
solar radii. VariXP fits all of this at once: two model atmospheres at one distance, behind the same dust, on an eccentric
orbit, with limb darkening from Claret & Bloemen (2011).

It needs no velocities. The masses, which set the size of the orbit, come from a relation with temperature and radius, with
15% allowed for its scatter, so they are assumed, not measured. VariXP warns when the orbit needs stars of an unusual mass, because
then something else is wrong, such as the period or light from a third star.
