"""The energy march in space (zerog.space.reference) against the 0D subproblem and 1/E."""

import os

import numpy as np
import pytest

from zerog.energy.grid import kinematic_alpha, limit_panels
from zerog.energy.subproblem import build_operators, solve_energy
from zerog.space.reference import slab_space, solve_fixed
from zerog.space.slab import REFLECTIVE, VACUUM

TOP = 1.0e4
BOTTOM = 1.0


def grid(seed=3, n=400, max_du=0.01):
    rng = np.random.default_rng(seed)
    inner = np.exp(rng.uniform(np.log(BOTTOM), np.log(TOP), n))
    return limit_panels(np.unique(np.concatenate([inner, [BOTTOM, TOP]]))[::-1], max_du)


def inflow(energy, sigma, alpha):
    """Scattering in from an asymptotic F = 1 above the grid, per unit lethargy."""
    return sigma * np.clip((energy / energy[0] - alpha) / (1.0 - alpha), 0.0, None)


def two_terms(energy):
    """A light scatterer and a heavy one with a resonance-like absorption, in barns."""
    alpha = np.array([kinematic_alpha(1.0), kinematic_alpha(16.0)])
    scatter = np.vstack([np.full(energy.shape, 20.0), 3.8 + 2.0 * np.sin(np.log(energy)) ** 2])
    absorb = np.vstack([0.3 * np.sqrt(1.0 / energy), 50.0 / (1.0 + ((energy - 30.0) / 2.0) ** 2)])
    return alpha, scatter + absorb, scatter


def test_identical_reflected_cells_are_the_0d_subproblem():
    energy = grid()
    alpha, removal, scatter = two_terms(energy)
    ops = build_operators(energy, removal, scatter, alpha)
    density = np.array([0.05, 0.02])
    source = inflow(energy, 20.0 * density[0], alpha[0])
    point = solve_energy(ops, density, density[:, None], 0.0, source)
    composition = np.tile(density, (4, 1))
    space, d_removal, d_scatter = slab_space(composition, np.array([0.1, 0.3, 0.2, 0.4]), sn=8)
    solution = solve_fixed(ops, space, d_removal, d_scatter, np.tile(source, (4, 1)))
    for x in range(4):
        np.testing.assert_allclose(solution.flux[x, 0], point.flux, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(solution.diagonal[0], point.diagonal, rtol=1e-13)


@pytest.mark.parametrize("left", [REFLECTIVE, VACUUM])
def test_mixed_pure_scatterers_with_their_inflow_hold_f_at_one(left):
    # Every cell's own 0D problem has F = 1, so the isotropic psi = 1/2 solves transport in a
    # reflected slab whatever the cells hold. A vacuum end would leak, so that case must not.
    energy = grid(seed=5)
    alpha = np.array([kinematic_alpha(1.0), kinematic_alpha(16.0)])
    sigma = np.array([20.0, 3.8])
    scatter = np.vstack([np.full(energy.shape, s) for s in sigma])
    ops = build_operators(energy, scatter, scatter, alpha)
    composition = np.array([[0.05, 0.0], [0.0, 0.03], [0.02, 0.01]])
    source = np.array(
        [
            sum(n * inflow(energy, s, a) for n, s, a in zip(row, sigma, alpha, strict=True))
            for row in composition
        ]
    )
    space, d_removal, d_scatter = slab_space(
        composition, np.array([0.4, 0.2, 0.6]), sn=8, left=left
    )
    assert space.pair_term.shape[0] == 4  # zero densities take no pair
    solution = solve_fixed(ops, space, d_removal, d_scatter, source)
    if left == REFLECTIVE:
        np.testing.assert_allclose(solution.flux[:, 0], 1.0, rtol=1e-11)
        assert solution.flux.shape == (3, 1, energy.shape[0])
    else:
        assert np.all(solution.flux[:, 0, -1] < 0.99)
        assert solution.flux[0, 0, -1] < solution.flux[2, 0, -1]


def test_cells_differ_and_couple_in_a_heterogeneous_slab():
    # A strong absorber in cell 0 only: in space the moderator next to it is depressed too,
    # between the infinite media of its own composition and the absorber's.
    energy = grid(seed=7)
    alpha, removal, scatter = two_terms(energy)
    ops = build_operators(energy, removal, scatter, alpha)
    composition = np.array([[0.0, 0.04], [0.05, 0.0], [0.05, 0.0]])
    source = np.zeros((3, energy.shape[0]))
    source[2] = inflow(energy, 20.0 * 0.05, alpha[0])
    space, d_removal, d_scatter = slab_space(composition, np.array([0.5, 0.5, 0.5]), sn=8)
    solution = solve_fixed(ops, space, d_removal, d_scatter, source)
    alone = solve_energy(ops, composition[2], composition[2][:, None], 0.0, source[2])
    below = energy < 30.0
    assert np.all(solution.flux[2, 0, below] < alone.flux[below])
    assert np.all(solution.flux[0, 0, below] < solution.flux[2, 0, below])


needs_library = pytest.mark.skipif(
    "OPENMC_CROSS_SECTIONS" not in os.environ, reason="OPENMC_CROSS_SECTIONS is not set"
)


@needs_library
def test_identical_reflected_cells_have_the_0d_k_with_real_data():
    # Fission, inelastic rows and anisotropic elastic tables, above 10 keV on a coarse grid.
    from zerog.energy.eigen import solve_k
    from zerog.energy.mix import build_problem
    from zerog.space.reference import solve_k_space

    problem = build_problem(
        {"fuel": ("900K", {"U235": 0.002, "Na23": 0.02, "Fe56": 0.01})},
        energy_min=1.0e4,
        rtol=1.0e-2,
    )
    ops, density = problem.ops, problem.composition[0]
    point = solve_k(ops, problem.fission, density, density[:, None], 0.0, density)
    composition = np.tile(density, (3, 1))
    dx = np.array([0.2, 0.5, 0.3])
    space, d_removal, d_scatter = slab_space(composition, dx, sn=4)
    eigen = solve_k_space(ops, problem.fission, space, d_removal, d_scatter, composition, dx)
    assert eigen.k == pytest.approx(point.k, rel=1e-8)
    for x in range(3):
        # Normalized over the slab's width, each cell holds point.flux / width.
        np.testing.assert_allclose(eigen.flux[x, 0] * dx.sum(), point.flux, rtol=1e-7)


def test_identical_white_rings_are_the_0d_subproblem():
    from zerog.space.reference import cylinder_space

    energy = grid(seed=11)
    alpha, removal, scatter = two_terms(energy)
    ops = build_operators(energy, removal, scatter, alpha)
    density = np.array([0.05, 0.02])
    source = inflow(energy, 20.0 * density[0], alpha[0])
    point = solve_energy(ops, density, density[:, None], 0.0, source)
    composition = np.tile(density, (3, 1))
    space, d_removal, d_scatter, _ = cylinder_space(composition, np.array([0.2, 0.41, 0.63]))
    solution = solve_fixed(ops, space, d_removal, d_scatter, np.tile(source, (3, 1)))
    for x in range(3):
        np.testing.assert_allclose(solution.flux[x, 0], point.flux, rtol=1e-12, atol=0.0)


def test_mixed_pure_scatterer_rings_hold_f_at_one():
    from zerog.space.reference import cylinder_space

    energy = grid(seed=13)
    alpha = np.array([kinematic_alpha(1.0), kinematic_alpha(16.0)])
    sigma = np.array([20.0, 3.8])
    scatter = np.vstack([np.full(energy.shape, s) for s in sigma])
    ops = build_operators(energy, scatter, scatter, alpha)
    composition = np.array([[0.0, 0.04], [0.01, 0.02], [0.05, 0.0]])
    source = np.array(
        [
            sum(n * inflow(energy, s, a) for n, s, a in zip(row, sigma, alpha, strict=True))
            for row in composition
        ]
    )
    space, d_removal, d_scatter, _ = cylinder_space(composition, np.array([0.41, 0.475, 0.63]))
    psi = np.zeros((energy.shape[0], space.mu.shape[0], space.c_ring.shape[0]))
    solution = solve_fixed(ops, space, d_removal, d_scatter, source, psi=psi)
    np.testing.assert_allclose(solution.flux[:, 0], 1.0, rtol=1e-11)
    np.testing.assert_allclose(psi, 1.0, rtol=1e-11)  # psi~ = 4 pi psi is the isotropic phi


def test_orders_without_extended_operators_are_refused():
    energy = grid(seed=17)
    alpha, removal, scatter = two_terms(energy)
    ops = build_operators(energy, removal, scatter, alpha)
    space, d_removal, d_scatter = slab_space(np.array([[0.05, 0.02]]), np.array([0.5]), orders=1)
    with pytest.raises(ValueError, match="extended"):
        solve_fixed(ops, space, d_removal, d_scatter, np.ones((1, energy.shape[0])))
