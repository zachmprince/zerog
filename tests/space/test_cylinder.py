"""Annular MOC (zerog.space.cylinder) against analytic one-group cylinder results."""

import numpy as np
import pytest
from scipy.integrate import dblquad

from zerog.space.cylinder import VACUUM, WHITE, node_solve, tracks


def solve(radii, sigma, own, s0, boundary, per_ring=4, polar=4):
    layout = tracks(radii, per_ring, polar)
    seg_ring, seg_len, start, weight, mu, wmu, area = layout
    psi = np.zeros((mu.shape[0], seg_ring.shape[0]))
    phi = np.zeros(len(radii))
    iterations = node_solve(
        sigma,
        own,
        s0,
        seg_ring,
        seg_len,
        start,
        weight,
        mu,
        wmu,
        area,
        boundary,
        np.zeros(len(radii)),
        psi,
        phi,
    )
    return phi, area, iterations


def test_tracked_areas_need_almost_no_rescaling():
    radii = np.array([0.1, 0.25, 0.41, 0.475, 0.63])
    *_, area = tracks(radii, per_ring=8)
    np.testing.assert_allclose(area, np.pi * np.diff(np.concatenate([[0.0], radii**2])))
    # The rescaled lengths' chords match the raw ones: rebuild the raw tracked area.
    raw = np.zeros(radii.shape[0])
    s, ws = np.polynomial.legendre.leggauss(8)
    s, ws = 0.5 * (s + 1.0), 0.5 * ws
    inner = np.concatenate([[0.0], radii[:-1]])
    for i in range(radii.shape[0]):
        for sq, wq in zip(s, ws, strict=True):
            y = radii[i] - (radii[i] - inner[i]) * sq**2
            dy = 2.0 * (radii[i] - inner[i]) * sq * wq
            half = np.sqrt(np.clip(radii**2 - y**2, 0.0, None))
            for j in range(i, radii.shape[0]):
                piece = half[j] - (half[j - 1] if j > i else 0.0)
                raw[j] += 2.0 * dy * 2.0 * piece
    np.testing.assert_allclose(raw, area, rtol=1e-9)  # 1e-5 at 4 points, 4e-8 at 6


def test_white_uniform_cell_is_the_infinite_medium():
    radii = np.array([0.2, 0.41, 0.63])
    sigma = np.full(3, 0.7)
    own = np.full(3, 0.4)
    s0 = np.full(3, 1.5)
    phi, _, iterations = solve(radii, sigma, own, s0, WHITE)
    np.testing.assert_allclose(phi, 1.5 / 0.3, rtol=1e-12)
    assert iterations <= 2


def escape(sigma, radius):
    """First-flight escape probability of a uniformly sourced infinite cylinder, from its
    cosine-weighted chords: y uniform, theta with weight sin^2, chord 2 sqrt(R^2 - y^2) / sin."""

    def f(theta, y):
        chord = 2.0 * np.sqrt(radius**2 - y**2) / np.sin(theta)
        return np.sin(theta) ** 2 * -np.expm1(-sigma * chord)

    value, _ = dblquad(f, 0.0, radius, 0.0, np.pi / 2, epsabs=0.0, epsrel=1e-11)
    norm = radius * np.pi / 4.0
    return value / norm / (sigma * 2.0 * radius)


@pytest.mark.parametrize("sigma", [0.2, 1.0, 5.0])
def test_bare_absorbing_cylinder_is_its_escape_probability(sigma):
    radii = np.array([0.3, 0.6, 1.0])
    phi, area, _ = solve(radii, np.full(3, sigma), np.zeros(3), np.ones(3), VACUUM, 8, 16)
    average = (phi * area).sum() / area.sum()
    assert average == pytest.approx((1.0 - escape(sigma, 1.0)) / sigma, rel=1e-6)


def test_white_heterogeneous_cell_with_a_void_gap_balances():
    # A white boundary returns every leaving neutron: absorption equals the source.
    radii = np.array([0.2, 0.41, 0.418, 0.475, 0.63])
    sigma = np.array([0.9, 1.4, 0.0, 0.3, 1.1])
    own = np.array([0.2, 0.5, 0.0, 0.1, 0.8])
    s0 = np.array([1.0, 2.0, 0.0, 0.0, 0.0])
    phi, area, _ = solve(radii, sigma, own, s0, WHITE, 6, 8)
    assert np.all(np.isfinite(phi))
    assert ((sigma - own) * phi * area).sum() == pytest.approx((s0 * area).sum(), rel=1e-11)
