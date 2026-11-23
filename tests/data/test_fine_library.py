"""Study 11's NJOY fine-temperature library against the official one (decision 016).

ZEROG_FINE_CROSS_SECTIONS names the fine library's cross_sections.xml; the tests skip without it.
"""

import os

import numpy as np
import pytest

from zerog.data.grid import major_curves
from zerog.data.neutron import read_reactions
from zerog.data.temperature import library_temperatures

FINE = os.environ.get("ZEROG_FINE_CROSS_SECTIONS")
needs_both = pytest.mark.skipif(
    FINE is None or "OPENMC_CROSS_SECTIONS" not in os.environ,
    reason="ZEROG_FINE_CROSS_SECTIONS or OPENMC_CROSS_SECTIONS is not set",
)
SHARED = ("294K", "600K", "1200K")


def _curves(monkeypatch, library, name, label):
    monkeypatch.setenv("OPENMC_CROSS_SECTIONS", library)
    data = read_reactions(name, label)
    return data.energy, major_curves(data)


@needs_both
@pytest.mark.parametrize("name", ["U238", "U235", "Gd157", "Fe56"])
def test_shared_temperatures_match_the_official_library(monkeypatch, name):
    official = os.environ["OPENMC_CROSS_SECTIONS"]
    for label in SHARED:
        e_off, c_off = _curves(monkeypatch, official, name, label)
        e_new, c_new = _curves(monkeypatch, FINE, name, label)
        energy = np.union1d(e_off, e_new)
        for c in range(4):
            a = np.interp(energy, e_off[::-1], c_off[c, ::-1])
            b = np.interp(energy, e_new[::-1], c_new[c, ::-1])
            scale = max(a.max(), 1e-300)
            # NJOY's reconstruction tolerance is 1e-3; the same settings should agree far better.
            np.testing.assert_allclose(b, a, rtol=1e-3, atol=1e-6 * scale)


@needs_both
def test_fuel_grid_runs_from_250_to_2000_kelvin(monkeypatch):
    monkeypatch.setenv("OPENMC_CROSS_SECTIONS", FINE)
    _, values = library_temperatures("U238")
    assert values[0] == pytest.approx(250.0, abs=0.5)
    assert values[-1] == pytest.approx(2000.0, abs=0.5)
    steps = np.diff(values)
    assert steps.max() <= 25.0 + 0.5
