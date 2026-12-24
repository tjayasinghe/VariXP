# Data that come with VariXP

The BSD 3-clause licence in `LICENSE` covers the code of VariXP. The files in this folder come from others, or
were measured from their data, and keep the terms of their source.

| File | What it is | Source |
|---|---|---|
| `sample/*.parquet`, `sample/*.json` | Gaia DR4 spectra, photometry and catalogue values of two stars | ESA/Gaia/DPAC |
| `sample/calibration.h5` | the part of ESA's DR4 epoch calibration file that these two stars need | ESA/Gaia/DPAC |
| `instrument.json` | corrections to that calibration, measured with `scripts/measure_instrument.py` | VariXP, from Gaia DR4 spectra |
| `infrared_filters.csv` | filter curves of 2MASS and WISE, resampled | SVO Filter Profile Service |
| `limb_darkening.csv` | quadratic limb darkening of ATLAS models | Claret & Bloemen (2011), VizieR J/A+A/529/A75 |

**Gaia.** ESA publishes Gaia data under the licence
[CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/), with the credit line "ESA/Gaia/DPAC".
So the sample files may be shared with that credit, but not used commercially. See the
[Gaia Archive](https://gea.esac.esa.int/archive/) for the full terms and the text of the acknowledgement.

**Filters.** The curves are those of Cohen et al. (2003, AJ 126, 1090) for 2MASS and Jarrett et al. (2011, ApJ 735,
112) for WISE, taken from the SVO Filter Profile Service, https://svo2.cab.inta-csic.es/theory/fps/ (Rodrigo &
Solano 2020).

**Downloaded on first use, not part of this package:** the ATLAS model atmospheres of Castelli & Kurucz (2004),
the 3D dust map of Wang et al. (2025) and ESA's full calibration file. Each keeps the terms of its source.
