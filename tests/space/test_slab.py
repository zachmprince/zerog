"""The slab node solve (zerog.space.slab) against analytic one-group results."""

import numpy as np
import pytest
from scipy.special import expn

from zerog.space.slab import REFLECTIVE, VACUUM, legendre_table, node_solve, quadrature


def solve(sigma, own, s0, dx, sn, left, right, s=None, orders=0):
    mu, w = quadrature(sn)
    n = sigma.shape[0]
    s = np.zeros((0, n)) if s is None else s
    table = legendre_table(mu, max(orders, s.shape[0]))
    psi = np.zeros((2 * mu.shape[0], n))
    moments = np.zeros((orders + 1, n))
    guess = np.zeros(n)
    iterations = node_solve(sigma, own, s0, s, dx, mu, w, table, left, right, guess, psi, moments)
    return moments, psi, iterations


def test_quadrature_integrates_polynomials_on_each_half_range():
    mu, w = quadrature(16)
    assert w.sum() == pytest.approx(1.0, abs=1e-15)
    assert np.all(np.diff(mu) < 0.0)
    for power in range(16):
        assert (w * mu**power).sum() == pytest.approx(1.0 / (power + 1), rel=1e-13)
    for power in range(0, 16, 2):
        assert 2.0 * (w * mu**power).sum() == pytest.approx(2.0 / (power + 1), rel=1e-13)


def test_legendre_table_matches_numpy():
    mu = np.linspace(-1.0, 1.0, 7)
    table = legendre_table(mu, 6)
    for ell in range(7):
        np.testing.assert_allclose(
            table[ell], np.polynomial.legendre.legval(mu, np.eye(7)[ell]), atol=1e-14
        )


def test_reflected_uniform_slab_is_the_infinite_medium():
    n = 7
    sigma = np.full(n, 0.8)
    own = np.full(n, 0.3)
    s0 = np.full(n, 2.0)
    dx = np.linspace(0.1, 0.7, n)
    moments, psi, iterations = solve(sigma, own, s0, dx, 8, REFLECTIVE, REFLECTIVE)
    np.testing.assert_allclose(moments[0], 2.0 / 0.5, rtol=1e-13)
    np.testing.assert_allclose(psi, 2.0 / 0.5 / 2.0, rtol=1e-13)
    assert iterations <= 2


@pytest.mark.parametrize("tau", [0.1, 1.0, 5.0])
def test_bare_absorbing_slab_average_flux_is_the_e3_result(tau):
    # A uniform source q in a purely absorbing slab of optical thickness tau with vacuum on both
    # sides: the slab-average flux is (q / sigma) [1 - (1/2 - E3(tau)) / tau].
    sigma = 2.0
    dx = np.full(5, tau / sigma / 5)
    moments, _, _ = solve(np.full(5, sigma), np.zeros(5), np.ones(5), dx, 64, VACUUM, VACUUM)
    average = (moments[0] * dx).sum() / dx.sum()
    exact = (1.0 / sigma) * (1.0 - (0.5 - expn(3, tau)) / tau)
    assert average == pytest.approx(exact, rel=1e-7)


def test_half_reflected_slab_is_half_of_a_symmetric_bare_one():
    sigma = np.array([1.0, 2.0, 0.5, 1.5])
    own = np.array([0.4, 0.2, 0.1, 0.9])
    s0 = np.array([1.0, 0.0, 3.0, 2.0])
    dx = np.array([0.3, 0.2, 0.5, 0.4])
    half, _, _ = solve(sigma, own, s0, dx, 16, REFLECTIVE, VACUUM)
    mirror = np.concatenate([dx[::-1], dx])
    whole, _, _ = solve(
        np.concatenate([sigma[::-1], sigma]),
        np.concatenate([own[::-1], own]),
        np.concatenate([s0[::-1], s0]),
        mirror,
        16,
        VACUUM,
        VACUUM,
    )
    np.testing.assert_allclose(half[0], whole[0][4:], rtol=1e-12)


def test_cell_balance_closes_with_self_scattering():
    # Absorption sigma - own, plus leakage through the vacuum ends, is the source.
    sigma = np.array([1.0, 2.0, 0.5, 1.5])
    own = np.array([0.4, 0.2, 0.1, 0.9])
    s0 = np.array([1.0, 0.0, 3.0, 2.0])
    dx = np.array([0.3, 0.2, 0.5, 0.4])
    mu, w = quadrature(16)
    moments, _, _ = solve(sigma, own, s0, dx, 16, VACUUM, REFLECTIVE)
    absorbed = ((sigma - own) * moments[0] * dx).sum()
    # Outgoing at the left end: the -mu pass's exit, from the cell averages' characteristic.
    n_dir = mu.shape[0]
    leak = 0.0
    for m in range(n_dir):
        t = sigma * dx / mu[m]
        omt = -np.expm1(-t)
        q = 0.5 * (own * moments[0] + s0)
        s = q / sigma
        # Invert the left-going pass from the right end (reflected inflow = the +mu exit).
        out_plus = 0.0
        for i in range(4):
            out_plus = out_plus * (1.0 - omt[i]) + s[i] * omt[i]
        back = out_plus
        for i in range(3, -1, -1):
            back = back * (1.0 - omt[i]) + s[i] * omt[i]
        leak += w[m] * mu[m] * back
    assert absorbed + leak == pytest.approx((s0 * dx).sum(), rel=1e-12)


def test_odd_source_moment_drives_the_current():
    # A uniform order-1 source in a thick bare medium: 20 mean free paths from the ends,
    # phi_1 = s_1 / sigma, as in an infinite medium where psi = q / sigma.
    n = 400
    sigma = np.full(n, 1.0)
    dx = np.full(n, 0.1)
    s = np.full((1, n), 0.6)
    moments, _, _ = solve(sigma, np.zeros(n), np.ones(n), dx, 16, VACUUM, VACUUM, s=s, orders=1)
    assert moments[1, n // 2] == pytest.approx(0.6, rel=1e-8)
    assert moments[0, n // 2] == pytest.approx(1.0, rel=1e-8)


def test_a_void_cell_passes_flux_and_balance_still_closes():
    # Reflected at both ends, nothing leaks: absorption equals the source, with a void gap.
    sigma = np.array([1.0, 0.0, 2.0, 0.5])
    own = np.array([0.3, 0.0, 0.5, 0.1])
    s0 = np.array([1.0, 0.0, 0.5, 2.0])
    dx = np.array([0.3, 0.1, 0.4, 0.2])
    moments, psi, _ = solve(sigma, own, s0, dx, 16, REFLECTIVE, REFLECTIVE)
    assert np.all(np.isfinite(psi))
    assert ((sigma - own) * moments[0] * dx).sum() == pytest.approx((s0 * dx).sum(), rel=1e-11)
