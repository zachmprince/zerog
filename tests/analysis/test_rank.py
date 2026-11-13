"""Rank tools (zerog.analysis.rank) against a direct SVD of the same weighted matrix."""

import numpy as np
import pytest

from zerog.analysis.rank import (
    angular_path,
    band_indices,
    converged_rank,
    lethargy_weights,
    scalar_path,
)


def entries(w_row, volume):
    weight = (w_row[:, None] * volume[None, :]).ravel()
    cell = np.tile(np.arange(volume.shape[0]), w_row.shape[0])
    return weight, cell


def separable(seed, n_e=300, n_rows=6, n_cells=5, rank=8):
    rng = np.random.default_rng(seed)
    energy = np.geomspace(1e6, 1.0, n_e)
    spectra = rng.uniform(0.5, 2.0, (rank, n_e)) * (0.5 ** np.arange(rank))[:, None]
    shapes = rng.uniform(0.2, 1.0, (rank, n_rows, n_cells))
    psi = np.einsum("me,mrx->erx", spectra, shapes)
    xs = [rng.uniform(0.1, 1.0, (n_e, n_cells)) for _ in range(2)]
    w_row = rng.uniform(0.1, 0.5, n_rows)
    volume = rng.uniform(0.1, 1.0, n_cells)
    return energy, psi, xs, w_row, volume


def direct(psi, wu, w_row, volume, xs, m):
    """Rank-m rates from numpy's SVD of the weighted (E, (row, x)) matrix."""
    n_e, n_rows, n_cells = psi.shape
    sp = np.sqrt((w_row[:, None] * volume[None, :]).ravel())
    b = psi.reshape(n_e, -1) * np.sqrt(wu)[:, None] * sp[None, :]
    u, s, vt = np.linalg.svd(b, full_matrices=False)
    truncated = (u[:, :m] * s[:m]) @ vt[:m] / np.sqrt(wu)[:, None] / sp[None, :]
    phi = np.einsum("r,erx->ex", w_row, truncated.reshape(n_e, n_rows, n_cells))
    return s, [(wu[:, None] * sigma * phi).sum(axis=0) for sigma in xs]


def test_angular_path_matches_a_direct_svd():
    energy, psi, xs, w_row, volume = separable(1)
    wu = lethargy_weights(energy)
    mask = [np.ones(5, dtype=bool)] * 2
    path = angular_path(psi, wu, *entries(w_row, volume), volume, xs, mask, chunk=64)
    s, _ = direct(psi, wu, w_row, volume, xs, 1)
    np.testing.assert_allclose(path["S"][:8], s[:8], rtol=1e-9)
    phi = np.einsum("r,erx->ex", w_row, psi)
    reference = [(wu[:, None] * sigma * phi).sum(axis=0) for sigma in xs]
    for m in (1, 3, 5):
        _, rates = direct(psi, wu, w_row, volume, xs, m)
        worst = max((np.abs(r - ref) / ref).max() for r, ref in zip(rates, reference, strict=True))
        assert path["cell"][m - 1] == pytest.approx(worst, rel=1e-6, abs=1e-12)
    # Rank 8 is exact.
    assert path["cell"][7] < 1e-10
    assert converged_rank(path["cell"], 1e-8) <= 8


def test_scalar_path_of_the_scalar_flux_matches_its_angular_one_with_one_row():
    energy, psi, xs, _, volume = separable(2, n_rows=1)
    wu = lethargy_weights(energy)
    mask = [np.ones(5, dtype=bool)] * 2
    one = np.array([1.0])
    angular = angular_path(psi, wu, *entries(one, volume), volume, xs, mask)
    scalar = scalar_path(psi[:, 0], wu, volume, xs, mask)
    np.testing.assert_allclose(angular["S"][:5], scalar["S"][:5], rtol=1e-9)
    np.testing.assert_allclose(angular["cell"][:5], scalar["cell"][:5], rtol=1e-6, atol=1e-12)


def test_bands_cover_the_grid_once_and_pool_their_modes():
    energy, psi, xs, w_row, volume = separable(3)
    bands = band_indices(energy, [1e6, 1e4, 1e2, 1.0])
    assert sorted(np.concatenate(bands).tolist()) == list(range(energy.shape[0]))
    wu = lethargy_weights(energy)
    mask = [np.ones(5, dtype=bool)] * 2
    banded = angular_path(psi, wu, *entries(w_row, volume), volume, xs, mask, bands=bands)
    assert np.all(np.diff(banded["S"]) <= 0.0)
    # Three bands of a rank-8 flux: 24 modes reproduce it exactly.
    assert banded["cell"][23] < 1e-10
    assert banded["l2"][0] < 1.0


def test_slab_entries_match_the_row_layout():
    from zerog.analysis.rank import slab_entries

    w = np.array([0.3, 0.7])
    dx = np.array([0.1, 0.2, 0.4])
    weight, cell = slab_entries(w, dx)
    expected_w, expected_c = entries(np.concatenate([w, w]), dx)
    np.testing.assert_array_equal(weight, expected_w)
    np.testing.assert_array_equal(cell, expected_c)


def test_cylinder_entries_integrate_each_ring_to_its_area():
    from zerog.analysis.rank import cylinder_entries
    from zerog.space.reference import cylinder_space

    radii = np.array([0.2, 0.41, 0.63])
    space, _, _, area = cylinder_space(np.ones((3, 1)), radii)
    weight, cell = cylinder_entries(space)
    np.testing.assert_allclose(np.bincount(cell, weight), area, rtol=1e-12)
