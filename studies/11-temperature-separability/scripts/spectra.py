"""M2's weighting spectra: 0D k-infinity fluxes of homogenized mixes, on the fine library.

    pixi run python -u spectra.py

The PWR mixes are study 03's volume fractions, 30% fuel, 60% water and 10% Zr90 at 600 K, with
study 10's fuels: UO2 3.1%, MOX, gadolinia and burned. The SFR mix is study 03's, at 900 K and cut
off at 50 eV. Each flux, per unit lethargy on its mix's grid, goes to results/spectra.npz; the
rank study interpolates it onto each nuclide's grid.
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "10-rank-ladder" / "scripts"))
from cases import BURNED as BURNED_FUEL  # noqa: E402
from cases import GADOLINIA, PWR_MOX, UO2, WATER, ZR  # noqa: E402

# Study 03's cases module has the same name as study 10's, so it is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "study03_cases", HERE.parents[1] / "03-k-infinity" / "scripts" / "cases.py"
)
_study03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_study03)

from make_library import OUT  # noqa: E402

from zerog.energy.eigen import solve_k  # noqa: E402
from zerog.energy.mix import build_mix  # noqa: E402

RESULTS = HERE / "results"


def _pwr(fuel):
    out = {}
    for material, fraction in ((fuel, 0.3), (WATER, 0.6), (ZR, 0.1)):
        for name, density in material.items():
            out[name] = out.get(name, 0.0) + fraction * density
    return out


MIXES = {
    "pwr-uo2": (_pwr(UO2), "600K", None, {"H1": "c_H_in_H2O"}),
    "pwr-mox": (_pwr(PWR_MOX), "600K", None, {"H1": "c_H_in_H2O"}),
    "pwr-gd": (_pwr(GADOLINIA), "600K", None, {"H1": "c_H_in_H2O"}),
    "pwr-burned": (_pwr(BURNED_FUEL), "600K", None, {"H1": "c_H_in_H2O"}),
    "sfr": (_study03.SFR, "900K", 50.0, {}),
}


def main():
    os.environ["OPENMC_CROSS_SECTIONS"] = str(OUT / "cross_sections.xml")
    RESULTS.mkdir(exist_ok=True)
    out = {}
    for name, (densities, label, energy_min, sab) in MIXES.items():
        start = time.perf_counter()
        mix = build_mix(
            densities, label, energy_min=energy_min, sab=sab, rtol=1e-2, legendre=(8, 1.0)
        )
        d = mix.densities
        solution = solve_k(mix.ops, mix.fission, d, d[:, None], 0.0, d)
        out[f"{name}/energy"] = mix.energy
        out[f"{name}/flux"] = solution.flux
        print(
            f"{name}: k = {solution.k:.5f}, {mix.energy.shape[0]} nodes, "
            f"{time.perf_counter() - start:.0f} s",
            flush=True,
        )
    np.savez(RESULTS / "spectra.npz", **out)


if __name__ == "__main__":
    main()
