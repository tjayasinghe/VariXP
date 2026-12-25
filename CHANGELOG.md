# Changes

## 0.1.0, not yet released

The first public version.

- Load any star by name, position, DR3 or DR4 number, from the Gaia Archive, ESA's bulk files or a file of your own.
- Light curves in any band, calibrated spectra at any phase or date, eclipse depths and a periodogram in brightness and colour.
- A test of whether a change of colour is real, printed with every result.
- For a star that does not change, the size of the change that would have been found.
- What may cause a change: temperature, size, dust, spots, hot light or a spectral line, with "cannot tell" as a possible answer.
- A warning when a close neighbour could fake a change of colour, also when Gaia does not list it but the spectra hold more light than the star.
- Transits whose window missed the star are left out. They looked like a drop in brightness of 99%.
- Strength of a spectral line through time.
- Temperature, extinction, radius and luminosity of a star, also through its cycle, and of both stars of an eclipsing binary.
- Many stars at once, with one summary table.
- `vx.screen()`: which of thousands of stars change colour, with one calibrated score for each and without a period.
- Dashboards, films, an HTML report that opens offline, and tables in ECSV, CSV, FITS, VOTable or Parquet.
- A sample star, so that `varixp demo` works without any download.
- A first catalogue of 141 eclipsing binaries.
- [Tune a star](https://tjayasinghe.github.io/VariXP/tune-a-star.html): drag a filter across the spectrum of five stars in the browser.
