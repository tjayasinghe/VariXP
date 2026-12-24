# Tune a star

Drag a filter across the changing spectrum of a real star, and watch its light curve follow.

```{button-link} tune/index.html
:color: primary

Open the page
```

It runs in your browser, on a phone too. There is nothing to install.

```{image} gallery/tune_a_star.webp
:alt: The spectrum of IQ Persei with a window from 750 to 900 nm, and the light curve through it
:target: tune/index.html
```

## What it is for

- **See why colour matters.** An eclipse that hides a hot star is deep in blue and shallow in red. A pulsating star changes more in
  blue than in red.
- **Plan an observation.** How much does this star change through Rubin g, or between 700 and
  850 nm? Look before you ask for telescope time.
- **Take the answer with you.** Save the curve with its 68% band, or the measured points, as a table. Copy the line of Python that
  repeats it. The address of the page holds the star and both windows, so you can share what you see.

## How to read it

- **The spectrum** is calibrated and moves through the star's cycle. The grey line is the brightest state. The light band around the
  white line is the 68% interval.
- **The window** lets part of the light through. Drag it, or pull one of its edges. The arrow keys work too. The buttons above it
  hold real filters, whose outlines are drawn slightly smoothed.
- **The light curve** below shows that light. Points are single passages across Gaia's detectors, the line is VariXP's fit and
  the band its 68% interval. Drag across it to move through the cycle.
- **Hold this curve** keeps the present curve as a dashed line, to compare another window with it.
- **Hatched light** is hard to trust. From 636 to 680 nm Gaia's two spectra meet, and [the calibration is
  weakest](limits.md#calibration-of-the-spectra). Red stars have too little light at the blue end.

## The stars

| Star | Gaia DR4 number | Why it is here |
|---|---|---|
| Contact binary | 203551385701760 | the star of `varixp demo` |
| IQ Persei | 246797724301643904 | a hot and a cool star, so the two eclipses differ most in blue |
| RR Lyrae star | 6275814115655025024 | hotter and bluer when it is bright |
| Cepheid | 2020938380858128896 | the best covered of the five, with 177 passages |
| Quiet star | 288832256435328 | what "nothing happens" looks like |

The drawing beside the spectrum is there to help you picture the star. Its colour and brightness follow the spectrum. IQ Persei is
drawn to scale from [VariXP's fit](guide/binaries.md) to its eclipses, except that its glow is not real. The contact binary is a sketch, because its
stars are too close for that fit. The changes in size of the two pulsating stars are drawn eight times too large, and
[their shape is uncertain](limits.md#through-a-cycle).

## Can I trust the numbers?

They are VariXP's own. The page does not simplify the light curve: it repeats
[`lightcurves`](guide/stars.md) for each window, from the same fit and the same samples.
`python scripts/tune.py --check` compares the two for each star, in more than 40 windows and filters:

| Largest difference in any of the five stars | |
|---|---|
| fitted curve and its band | 0.005% of the flux |
| measured points that the fit uses | 0.04% of the flux |
| errors of the points | 0.12% of the error |
| calibrated spectrum and its interval | 0.02% of the peak |

The differences come from rounding, which keeps the page small. Everything that limits VariXP limits this page as well, so read
[what to watch out for](limits.md) before you publish a number.

`python scripts/tune.py` makes the data again. Three of the stars need the [calibration file](install.md).
