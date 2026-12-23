import numpy as np

from varixp.core import TimeBasis, visit_labels, wavelength_basis
from varixp.model.timebases import Periodic
from varixp.simulate import make_fit, make_spectra


def test_wavelength_basis_shapes_and_limits():
    w = np.linspace(330, 1050, 50)
    for n in (1, 2, 3, 4, 7):
        assert wavelength_basis(w, n).shape == (50, n)
    np.testing.assert_allclose(wavelength_basis(w, 6).sum(axis=1), 1)
    np.testing.assert_allclose(wavelength_basis([300], 5), wavelength_basis([380], 5))


def test_visits_group_close_transits():
    assert visit_labels([5.0, 1.0, 1.2, 9.0]).tolist() == [1, 0, 0, 2]


def test_periodic_round_trip():
    basis = Periodic(0.3, epoch=10.0, harmonics=3)
    assert isinstance(basis, TimeBasis)
    x = basis.grid(11)[:-1]
    np.testing.assert_allclose(basis.coordinate(basis.time_of(x)), x, atol=1e-9)
    assert basis.design([1.0, 2.0]).shape == (2, basis.n_terms)


def test_simulated_flux_matches_truth_within_noise():
    spectra, truth = make_spectra(np.arange(1700.0, 1720.0), noise=0.005, seed=3)
    z = [
        (s.flux - truth["scales"][s.transit_id] * s.predict(truth["coefficients"][s.band]))
        / s.error
        for s in spectra
    ]
    assert abs(np.std(z) - 1) < 0.05


def test_example_fit_has_deeper_blue_eclipse():
    fit, spectra = make_fit()
    blue, red = fit.ratio([450.0, 850.0], fit.timebasis.time_of(0.0))[0]
    assert blue < red < 1
    assert len(spectra) == 2 * len(fit.time)
