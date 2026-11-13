"""Problems of several materials and temperatures on one union grid (energy.mix.build_problem)."""

import os

import numpy as np
import pytest

from zerog.energy.mix import build_mix, build_problem
from zerog.energy.terms import load_term

needs_library = pytest.mark.skipif(
    "OPENMC_CROSS_SECTIONS" not in os.environ, reason="OPENMC_CROSS_SECTIONS is not set"
)

# Above every free gas top, on a coarse grid, so the build takes seconds. Fe56 has inelastic rows.
SETTINGS = {"energy_min": 1.0e3, "rtol": 1.0e-2}


@needs_library
def test_materials_at_one_label_share_the_union_mix_grid_and_operators():
    problem = build_problem(
        {"steel": ("600K", {"Fe56": 0.08}), "water": ("600K", {"H1": 0.05, "O16": 0.025})},
        **SETTINGS,
    )
    mix = build_mix({"Fe56": 0.08, "H1": 0.05, "O16": 0.025}, "600K", **SETTINGS)
    assert problem.keys == [("Fe56", "600K"), ("H1", "600K"), ("O16", "600K")]
    np.testing.assert_array_equal(problem.composition, [[0.08, 0.0, 0.0], [0.0, 0.05, 0.025]])
    np.testing.assert_array_equal(problem.composition.sum(axis=0), mix.densities)
    np.testing.assert_array_equal(problem.energy, mix.energy)
    np.testing.assert_array_equal(problem.coarse, mix.coarse)
    np.testing.assert_array_equal(problem.ops.removal, mix.ops.removal)
    np.testing.assert_array_equal(problem.ops.inelastic.values, mix.ops.inelastic.values)
    np.testing.assert_array_equal(problem.material("water"), [0.0, 0.05, 0.025])


@needs_library
def test_a_nuclide_at_two_labels_is_two_terms_with_their_own_curves():
    problem = build_problem(
        {"cold": ("294K", {"H1": 0.05}), "hot": ("600K", {"H1": 0.02, "Fe56": 0.01})},
        **SETTINGS,
    )
    assert problem.keys == [("H1", "294K"), ("H1", "600K"), ("Fe56", "600K")]
    np.testing.assert_array_equal(problem.composition, [[0.05, 0.0, 0.0], [0.0, 0.02, 0.01]])
    for t, (name, label) in enumerate(problem.keys):
        term = load_term(name, label, problem.energy)
        assert problem.terms[t].temperature == label
        np.testing.assert_array_equal(problem.terms[t].total, term.total)
    assert problem.fission.term.shape[0] == 0  # no fissile terms


def test_a_macroscopic_grid_refuses_two_materials():
    with pytest.raises(ValueError, match="one material"):
        build_problem(
            {"a": ("600K", {"H1": 0.05}), "b": ("600K", {"O16": 0.02})}, curves="macroscopic"
        )
