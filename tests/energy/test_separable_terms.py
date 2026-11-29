"""Temperature-separable terms in build_problem (zerog.energy.separable).

With every mode kept, the splines pass through the training labels, so at a training label the
separable problem's macroscopic operators, fission production and solutions must be the full
path's to round-off: an exact check of the plumbing (curves, elastic, fission, thermal rows).
"""

import os

import numpy as np
import pytest

from zerog.energy.eigen import solve_k
from zerog.energy.mix import build_problem
from zerog.energy.separable import SeparableNuclide, fixed_top_spec
from zerog.energy.subproblem import solve_energy
from zerog.energy.terms import library_kT

needs_library = pytest.mark.skipif(
    "OPENMC_CROSS_SECTIONS" not in os.environ, reason="OPENMC_CROSS_SECTIONS is not set"
)

LABELS = ("294K", "600K", "900K", "1200K")


def _pair(materials, separable, **settings):
    full = build_problem(materials, **settings)
    split = build_problem(
        materials, separable=separable, grid=(full.energy, full.coarse), **settings
    )
    return full, split


def _macroscopic(problem, rows):
    d = problem.composition[0]
    return getattr(problem.ops, rows).T @ d if rows else None


@needs_library
def test_all_curve_modes_reproduce_a_training_label_with_fission():
    # Above every free gas top, so only the curves and fission are separated.
    materials = {"fuel": ("600K", {"U238": 0.022, "O16": 0.046})}
    separable = {"U238": SeparableNuclide(LABELS, "900K", modes=3)}
    full, split = _pair(materials, separable, energy_min=1.0e3, rtol=1.0e-2)
    assert split.keys[:2] == [("U238", "900K"), ("O16", "600K")]
    assert [k[2] for k in split.keys[2:]] == ["m1", "m2", "m3"]
    d_full, d_split = full.composition[0], split.composition[0]
    np.testing.assert_allclose(
        d_split @ split.ops.removal, d_full @ full.ops.removal, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        d_split @ split.ops.scatter, d_full @ full.ops.scatter, rtol=1e-10, atol=1e-12
    )
    k_full = solve_k(full.ops, full.fission, d_full, d_full[:, None], 0.0, d_full).k
    k_split = solve_k(split.ops, split.fission, d_split, d_split[:, None], 0.0, d_split).k
    assert abs(k_split - k_full) < 1e-9 * k_full
    # Fewer modes leave an error, but a small one.
    fewer = build_problem(
        materials,
        separable={"U238": SeparableNuclide(LABELS, "900K", modes=1)},
        grid=(full.energy, full.coarse),
        energy_min=1.0e3,
        rtol=1.0e-2,
    )
    d = fewer.composition[0]
    k_fewer = solve_k(fewer.ops, fewer.fission, d, d[:, None], 0.0, d).k
    assert 0.0 < abs(k_fewer - k_full) < 1e-2 * k_full


@needs_library
def test_all_thermal_modes_reproduce_free_gas_at_a_training_label():
    top = 400.0 * library_kT("O16", "1200K")
    materials = {"oxide": ("600K", {"O16": 0.046})}
    settings = {"energy_min": 1.0, "rtol": 1.0e-2, "thermal_top": {"O16": top}}
    separable = {"O16": SeparableNuclide(LABELS, "900K", modes=3, thermal_modes=3)}
    full, split = _pair(materials, separable, **settings)
    assert full.thermal[0].free_top == top
    tags = ["m1", "m2", "m3", "e1", "e2", "e3", "t1", "t2", "t3"]
    assert [k[2] for k in split.keys[1:]] == tags
    # Neutrons are conserved by construction: "e" rows sum to one per neutron with what lands
    # off the grid, as the base term's do, and every kernel mode's row to zero.
    kernels = split.ops.inelastic
    for t, key in enumerate(split.keys):
        if len(key) < 3 or key[2][0] == "m":
            continue
        pieces = [
            kernels.values[kernels.starts[t, j] : kernels.starts[t, j] + b - a]
            for j, (a, b) in enumerate(zip(kernels.first[t], kernels.last[t], strict=True))
        ]
        sums = np.array([p.sum() for p in pieces]) + kernels.lost[t]
        size = np.array([np.abs(p).sum() for p in pieces]) + np.abs(kernels.lost[t])
        emitting = kernels.last[t] > kernels.first[t]
        expected = 1.0 if key[2][0] == "e" else 0.0
        # Round-off relative to each row's own size. The SVD's round-off is relative to the
        # largest weighted entry, and dividing by a small H_ref (the hat straddling the top)
        # lifts it to about 1e-12 of that row.
        assert np.all(np.abs(sums - expected)[emitting] <= 1e-10 * np.maximum(size, 1.0)[emitting])
    # A curve mode's total is its elastic, capture and fission: the other reactions stay with
    # the base term, which emits them.
    modes = split.separable["O16"][0]
    for r in range(modes.n_modes):
        d = modes.delta[r]
        term = split.terms[split.keys.index(("O16", "900K", f"m{r + 1}"))]
        np.testing.assert_array_equal(term.total, d[1] + d[2] + d[3])
    source = np.where(full.energy > 1.0e5, 1.0, 0.0)
    d_full, d_split = full.composition[0], split.composition[0]
    f_full = solve_energy(full.ops, d_full, d_full[:, None], 0.0, source).flux
    f_split = solve_energy(split.ops, d_split, d_split[:, None], 0.0, source).flux
    np.testing.assert_allclose(f_split, f_full, rtol=1e-8, atol=1e-12 * f_full.max())
    # Without thermal modes the kernel stays at 900 K: close, but not exact.
    at_ref = build_problem(
        materials,
        separable={"O16": SeparableNuclide(LABELS, "900K", modes=3)},
        grid=(full.energy, full.coarse),
        **settings,
    )
    d = at_ref.composition[0]
    f_ref = solve_energy(at_ref.ops, d, d[:, None], 0.0, source).flux
    thermal = full.energy < top
    assert np.abs(f_ref[thermal] / f_full[thermal] - 1.0).max() > 1e-6


@needs_library
def test_a_fixed_free_gas_top_is_exact_at_every_label():
    # (top / kT) * kT can miss top by a rounding step, which would move a node's scattering
    # between at rest and free gas from one label to the next.
    top = 400.0 * library_kT("U238", "2500K")
    for label in ("250K", "294K", "600K", "900K", "1200K", "2500K"):
        assert fixed_top_spec("U238", label, top).free_top == top


@needs_library
def test_free_gas_without_a_fixed_top_is_refused():
    with pytest.raises(ValueError, match="thermal_top"):
        build_problem(
            {"oxide": ("600K", {"O16": 0.046})},
            separable={"O16": SeparableNuclide(LABELS, "900K", modes=1)},
            energy_min=1.0,
            rtol=1.0e-2,
        )


@needs_library
def test_legendre_orders_are_refused():
    # A curve mode's elastic change is signed; order rows per neutron need a positive one.
    with pytest.raises(NotImplementedError, match="Legendre orders"):
        build_problem(
            {"fuel": ("600K", {"U238": 0.022})},
            separable={"U238": SeparableNuclide(LABELS, "900K", modes=1)},
            energy_min=1.0e3,
            rtol=1.0e-2,
            orders=1,
        )


def test_a_label_outside_the_training_range_is_refused():
    if "OPENMC_CROSS_SECTIONS" not in os.environ:
        pytest.skip("OPENMC_CROSS_SECTIONS is not set")
    with pytest.raises(ValueError, match="must lie in"):
        build_problem(
            {"fuel": ("2500K", {"U238": 0.022})},
            separable={"U238": SeparableNuclide(LABELS, "900K", modes=1)},
            energy_min=1.0e3,
            rtol=1.0e-2,
        )
