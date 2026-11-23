"""Temperature-separable cross sections: exact and analytic checks (zerog.data.separable)."""

import numpy as np
import pytest
from scipy.special import wofz

from zerog.data.separable import (
    coefficients_at,
    modes_for,
    rate_errors,
    reconstruct,
    temperature_modes,
)
from zerog.data.temperature import BOLTZMANN

ENERGY = np.geomspace(1.0e3, 1.0, 4001)  # eV, descending


def breit_wigner(energy, temperature, e0=6.67, gamma=0.0245, gamma_g=0.0230, peak=2.2e4, awr=236.0):
    """Doppler-broadened single-level capture, by the psi function in closed form:
    psi(x, xi) = (xi sqrt(pi) / 2) Re w((x + i) xi / 2), with x = 2 (E - E0) / Gamma and
    xi = Gamma / Delta, Delta = sqrt(4 E0 kT / A). The defaults are U238's 6.67 eV resonance."""
    x = 2.0 * (energy - e0) / gamma
    delta = np.sqrt(4.0 * e0 * BOLTZMANN * temperature / awr)
    xi = gamma / delta
    psi = 0.5 * xi * np.sqrt(np.pi) * wofz(0.5 * xi * (x + 1j)).real
    return peak * gamma_g / gamma * np.sqrt(e0 / energy) * psi


def _resonance_curves(temperatures):
    """(T, 2, E): a broadened capture resonance, and a total of it plus 9 b of potential."""
    capture = np.array([breit_wigner(ENERGY, t) for t in temperatures])
    return np.stack([capture + 9.0, capture], axis=1)


def test_temperature_independent_curves_need_no_modes():
    t = np.array([300.0, 600.0, 900.0])
    curves = np.repeat(_resonance_curves([600.0]), 3, axis=0)
    modes = temperature_modes(curves, ENERGY, t, reference=1)
    assert modes.n_modes == 0
    np.testing.assert_array_equal(reconstruct(modes, 750.0)[0], curves[1])


def test_all_modes_reproduce_the_training_temperatures():
    t = np.linspace(300.0, 1500.0, 9)
    curves = _resonance_curves(t)
    modes = temperature_modes(curves, ENERGY, t, reference=0)
    np.testing.assert_allclose(reconstruct(modes, t), curves, rtol=1e-10, atol=1e-9)


def test_a_curve_linear_in_sqrt_temperature_is_one_mode_and_interpolates_exactly():
    t = np.linspace(300.0, 1500.0, 7)
    b0 = _resonance_curves([300.0])[0]
    b1 = _resonance_curves([1500.0])[0] - b0
    curves = b0[None] + np.sqrt(t)[:, None, None] * b1[None]
    modes = temperature_modes(curves, ENERGY, t, reference=0)
    assert modes.n_modes == 1
    middle = 0.5 * (t[1:] + t[:-1])
    exact = b0[None] + np.sqrt(middle)[:, None, None] * b1[None]
    np.testing.assert_allclose(reconstruct(modes, middle), exact, rtol=1e-12, atol=1e-9)


def test_coefficients_refuse_to_extrapolate():
    t = np.array([300.0, 600.0, 900.0])
    modes = temperature_modes(_resonance_curves(t), ENERGY, t, reference=1)
    with pytest.raises(ValueError, match="must lie in"):
        coefficients_at(modes, 1000.0)


def test_a_doppler_broadened_resonance_separates_in_few_modes():
    # Train every 50 K from 300 to 1500 K, test at the midpoints, on an infinitely dilute and a
    # shielded flux (narrow resonance at 50 b of dilution, at 900 K).
    t = np.arange(300.0, 1501.0, 50.0)
    middle = t[:-1] + 25.0
    modes = temperature_modes(_resonance_curves(t), ENERGY, t, reference=0)
    capture = breit_wigner(ENERGY, 900.0)
    flux = np.stack([np.ones_like(ENERGY), 50.0 / (capture + 9.0 + 50.0)])
    exact = _resonance_curves(middle)
    needed, worst = modes_for(modes, exact, middle, flux, 1e-3)
    assert needed == 4  # study 11's README quotes this count
    assert worst[0] > 1e-2  # the reference temperature alone is far off
    # The singular values fall fast: Doppler broadening is smooth in temperature.
    assert modes.singular[4] < 1e-3 * modes.singular[0]
    errors = rate_errors(modes, exact, middle, flux, needed)
    assert errors.shape == (2, middle.shape[0], 2)


def test_rate_errors_match_a_direct_reconstruction():
    t = np.arange(300.0, 1501.0, 100.0)
    middle = t[:-1] + 50.0
    modes = temperature_modes(_resonance_curves(t), ENERGY, t, reference=3)
    flux = np.stack([np.ones_like(ENERGY), 1.0 / (breit_wigner(ENERGY, 900.0) + 59.0)])
    exact = _resonance_curves(middle)
    wu = np.zeros_like(ENERGY)
    du = np.log(ENERGY[:-1] / ENERGY[1:])
    wu[:-1] += 0.5 * du
    wu[1:] += 0.5 * du
    phi = flux * wu[None]
    for m in (0, 2, 5):
        direct = np.einsum("se,tre->str", phi, reconstruct(modes, middle, m))
        reference = np.einsum("se,tre->str", phi, exact)
        np.testing.assert_allclose(
            rate_errors(modes, exact, middle, flux, m), direct / reference - 1.0, atol=1e-13
        )
