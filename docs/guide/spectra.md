# Spectra through time

All spectra are in W m⁻² nm⁻¹, from 380 to 1000 nm, with a 68% interval in `low` and `high`.

```python
import varixp as vx

star = vx.sample()
result = star.fit()

steady = star.spectrum()  # the steady spectrum
eclipse = result.spectrum(phase=0.0)  # at one phase, or time=... in days
eclipse.wavelength, eclipse.value, eclipse.low, eclipse.high
```

## Light lost in each minimum

```python
for minimum in result.depth_spectrum():
    print(minimum.label, minimum.value[:3])
```

This is the fraction of light lost at each wavelength. It is not the spectrum of the star that is hidden.

(when-lines-or-bands-change)=
## When lines or bands change

The model above changes smoothly with wavelength, so it cannot follow an emission line or a molecular band. VariXP warns when it
sees one. Then ask for local spectra. Each of them is fitted only to the transits near one date or phase:

```python
spectra = result.local_spectra()
vx.save(spectra, "spectra.png")  # or .fits, .csv and more for the numbers
```

![Spectra of a symbiotic star through its outburst](../gallery/outburst_spectra.webp)

*A symbiotic star in outburst. The emission line is Hα at 656 nm, the broad dips are bands of titanium oxide.*

The dashboard and the film of a star without a period use local spectra by themselves when they are needed. To follow a single line
from transit to transit, see [One spectral line](lines.md).

## Compare with ESA

<!-- needs download -->
```python
star = vx.load("IQ Per")
esa = star.esa_mean()  # ESA's own mean spectrum of the star
```

ESA's spectrum averages all transits, so it differs from the steady spectrum of a star that changes a lot.
