# Python reference

Most work needs only `vx.load` and the methods of the two objects below.

```{eval-rst}
.. currentmodule:: varixp

Start
-----

.. autofunction:: varixp.load
.. autofunction:: varixp.sample
.. autofunction:: varixp.batch
.. autofunction:: varixp.screen
.. autofunction:: varixp.save

A star
------

.. autoclass:: varixp.Source

A fitted star
-------------

.. autoclass:: varixp.Analysis

Patterns in time
----------------

.. autoclass:: varixp.Eclipses
.. autoclass:: varixp.Periodic
.. autoclass:: varixp.Smooth
.. autoclass:: varixp.States
.. autoclass:: varixp.Template

The fit itself
--------------

.. autofunction:: varixp.model.fit_ratio
.. autofunction:: varixp.products.line_curve
.. autofunction:: varixp.products.sensitivity
.. autofunction:: varixp.sed.explain_change

Results
-------

Every result has ``plot()``, ``save(path)``, ``to_table()`` and ``to_pandas()``.

.. autoclass:: varixp.core.LightCurve
.. autoclass:: varixp.core.Spectrum
.. autoclass:: varixp.core.Periodogram
.. autoclass:: varixp.core.Verdict
.. autoclass:: varixp.products.Sensitivity
.. autoclass:: varixp.core.QualityReport
.. autoclass:: varixp.products.LineCurve
.. autoclass:: varixp.sed.StarParameters
.. autoclass:: varixp.sed.CycleParameters
.. autoclass:: varixp.sed.BinaryParameters
.. autoclass:: varixp.sed.Explanation
.. autoclass:: varixp.sed.Cause
.. autoclass:: varixp.Screen

Figures
-------

.. automodule:: varixp.plot
   :imported-members:

Files and downloads
-------------------

.. autofunction:: varixp.find_calibration
.. autofunction:: varixp.set_calibration
.. autofunction:: varixp.download_calibration
.. autofunction:: varixp.download_dust_map
.. autofunction:: varixp.available_filters
.. autofunction:: varixp.io.resolve
.. autofunction:: varixp.io.load_epochs
.. autofunction:: varixp.io.read_epochs
.. autofunction:: varixp.io.fetch_photometry
.. autofunction:: varixp.io.fetch_mean_spectrum
.. autofunction:: varixp.io.archive.look_up
.. autofunction:: varixp.io.cache_dir

Simulated data
--------------

.. automodule:: varixp.simulate
```
