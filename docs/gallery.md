# Gallery

Real stars from Gaia DR4, each drawn with the lines of code beside it. `python scripts/gallery.py` draws them all again.

## A contact binary

The brightness drops twice in each 5.8-hour orbit. Both eclipses are deeper in blue. This star comes with the package.

```python
result = vx.sample().fit()
result.dashboard("star.png")
```

![Dashboard of an eclipsing binary](gallery/eclipsing_binary.webp)

## A change of 1%

In this brighter binary each eclipse takes nearly the same share of the light at every wavelength, 27% in one and 14% in the other. The
colour changes by only about 1%. VariXP still predicts it for visits that it has not seen.

<!-- needs download -->
```python
vx.load(544743587681792).fit().dashboard("star.png")
```

![Dashboard of a bright eclipsing binary](gallery/bright_binary.webp)

## No change at all

This star is quiet. The model still finds wiggles, as it would in any noise, so every panel that shows a change of colour gets a red
label.

```python
star = vx.sample("quiet star")
star.fit(star.periodic(0.7313, refine=False)).dashboard("quiet.png")
```

![Dashboard of a quiet star, labelled as not supported](gallery/quiet_star.webp)

What would have been seen? VariXP adds changes of known size to the star's own spectra and counts how many it finds.
[More](guide/sensitivity.md)

```python
star.sensitivity().plot()
```

![Smallest change of colour that would have been found, for every period](gallery/sensitivity.webp)

## A pulsating star

An RR Lyrae star, hotter and bluer when it is bright.

<!-- needs download -->
```python
star = vx.load(6275814115655025024)
result = star.fit()
result.dashboard("star.png")
result.animate("star.gif")
```

![Dashboard of an RR Lyrae star](gallery/rr_lyrae.webp)

![Film of the RR Lyrae star](gallery/rr_lyrae.gif)

The same for a Cepheid with a period of 7.4 days, seen 177 times:

![Dashboard of a Cepheid](gallery/cepheid.webp)

What makes the Cepheid change? VariXP lets possible causes compete and rules out those that predict it badly.
[More](guide/causes.md)

<!-- needs download -->
```python
vx.load(2020938380858128896).fit().explain().plot()
```

![Colour against brightness of the Cepheid, with the track of every cause](gallery/causes.webp)

## An outburst

A symbiotic star: a red giant with a hot companion. It has no period, so the change is a smooth curve in real dates.

<!-- needs download -->
```python
star = vx.load(4285195248971297920)
result = star.fit(vx.Smooth())
result.dashboard("star.png")
vx.save(result.local_spectra(), "spectra.png")
star.line("H alpha").plot()
```

![Dashboard of a symbiotic star](gallery/outburst.webp)

![Its spectra through time](gallery/outburst_spectra.webp)

![Its H alpha line through time](gallery/line.webp)

## A search for a period

Both brightness and colour repeat, at half the orbital period, because the two eclipses look alike.

```python
vx.sample().periodogram().plot()
```

![Periodogram of the eclipsing binary](gallery/periodogram.webp)

## Thousands of stars at once

Which stars in a patch of Cetus change colour? One score for each, without a period. [More](guide/screen.md)

<!-- needs download -->
```python
vx.screen("02:38:00 +07:15:00").plot()
```

![Score of 2431 stars against their brightness, with the candidates marked](gallery/screen.webp)

## Temperatures and radii

One star, from its spectrum and infrared brightness:

<!-- needs download -->
```python
star = vx.sample("quiet star")
star.parameters().plot(esa=star.esa_parameters)
```

![Parameters of a quiet star](gallery/parameters.webp)

A pulsating star through its cycle:

<!-- needs download -->
```python
star = vx.load(6275814115655025024)
pattern = star.timebasis().with_harmonics(2)
star.fit(pattern).parameters().plot()
```

The two harmonics were set by hand. With the four that VariXP chooses, the radius has bumps that
[these data cannot settle](limits.md#through-a-cycle).

![Temperature and radius of an RR Lyrae star](gallery/pulsation_parameters.webp)

Both stars of an eclipsing binary:

<!-- needs download -->
```python
vx.load("IQ Per").fit().binary_parameters().plot()
```

![Both stars of IQ Persei](gallery/two_stars.webp)
