"""M3: operator terms per composition, with modes allotted by each material's own rates.

    pixi run python -u terms.py [--workers 6]

M2 gave each nuclide the modes for its own rates to 0.1%. A material needs less: a minor
nuclide's whole Doppler change can be far below 0.1% of the material's rate. Here each material
(study 10's fuels, water, Zr and the SFR core) gets the fewest modes per nuclide such that its
macroscopic total, elastic, capture and fission rates stay within the tolerance at every held-out
temperature, in every decade band that carries at least BAND_SHARE of the material's rate.

- Each nuclide is separated as in ranks.py (same ranges, training and held-out temperatures), on
  the union of its own grids and the material's reference grid.
- The weighting fluxes are the material's 0D spectrum (spectra.py) and, for PWR fuel, that
  spectrum times a narrow-resonance factor Sigma_e / (Sigma_t + Sigma_e) on the fuel's own
  macroscopic total at the reference temperature, with Sigma_e = 1 / (2 r) for a 0.41 cm pellet.
- A material's error is bounded by the sum over nuclides of N_k max_T |rate error_k|, so errors of
  opposite signs are not allowed to cancel. Modes go greedily: while the worst rate is out of
  tolerance, the nuclide carrying the largest share of that rate's error gains a mode.

The count for several materials is over distinct (nuclide, range) pairs, with the most modes any
of them needs. Writes results/terms.json and prints a table.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "10-rank-ladder" / "scripts"))
from cases import BURNED, GADOLINIA, PWR_MOX, SFR_CORE, UO2, WATER, ZR  # noqa: E402
from make_library import OUT  # noqa: E402
from ranks import BAND_EDGES, BAND_SHARE, RANGES, RESULTS, labels_in  # noqa: E402

from zerog.data.grid import major_curves  # noqa: E402
from zerog.data.neutron import read_reactions  # noqa: E402
from zerog.data.separable import rate_error_path, rates, temperature_modes  # noqa: E402

TOLERANCES = (1e-2, 1e-3)
MAX_MODES = 12  # per nuclide; M2's largest band-gated 0.1% count is 5
PELLET = 0.41  # cm
SFR_COOLANT = {"Na23", "Fe56", "Cr52", "Ni58"}
# material: (densities, spectrum, range of each nuclide, narrow-resonance escape in 1/cm or None)
MATERIALS = {
    "uo2": (UO2, "pwr-uo2", lambda n: "pwr-fuel", 1.0 / (2.0 * PELLET)),
    "mox": (PWR_MOX, "pwr-mox", lambda n: "pwr-fuel", 1.0 / (2.0 * PELLET)),
    "gd": (GADOLINIA, "pwr-gd", lambda n: "pwr-fuel", 1.0 / (2.0 * PELLET)),
    "burned": (BURNED, "pwr-burned", lambda n: "pwr-fuel", 1.0 / (2.0 * PELLET)),
    "water": (WATER, "pwr-uo2", lambda n: "moderator", None),
    "zr": (ZR, "pwr-uo2", lambda n: "clad", None),
    "sfr-core": (
        SFR_CORE,
        "sfr",
        lambda n: "sfr-coolant" if n in SFR_COOLANT else "sfr-fuel",
        None,
    ),
}
# Assemblies counted as sets of materials.
GROUPS = {
    "UO2 pin": ["uo2", "zr", "water"],
    "MOX pin": ["mox", "zr", "water"],
    "Gadolinia pin": ["gd", "zr", "water"],
    "Burned pin": ["burned", "zr", "water"],
    "PWR lattice, all four fuels": ["uo2", "mox", "gd", "burned", "zr", "water"],
    "SFR core": ["sfr-core"],
}


def reference_label(name, range_name):
    _, lowest, highest, reference, _, _ = RANGES[range_name]
    labels, values = labels_in(name, lowest, highest)
    return labels[int(np.abs(values - reference).argmin())]


def material_grid(material):
    """The union of a material's reference-temperature grids and its total there, in 1/cm."""
    densities, _, range_of, _ = MATERIALS[material]
    data = {n: read_reactions(n, reference_label(n, range_of(n))) for n in densities}
    energy = np.unique(np.concatenate([d.energy for d in data.values()]))[::-1]
    total = np.zeros_like(energy)
    for n, d in data.items():
        total += (
            densities[n] * np.interp(energy[::-1], d.energy[::-1], d.xs.sum(axis=0)[::-1])[::-1]
        )
    return energy, total


def load(name, labels, grid, floor):
    data = [read_reactions(name, label) for label in labels]
    energy = np.unique(np.concatenate([grid, *[d.energy for d in data]]))[::-1]
    energy = energy[energy >= floor]
    curves = np.empty((len(labels), 4, energy.shape[0]))
    for t, d in enumerate(data):
        major = major_curves(d)
        for c in range(4):
            curves[t, c] = np.interp(energy[::-1], d.energy[::-1], major[c, ::-1])[::-1]
    return energy, curves


def fluxes(material, energy, grid, total):
    """The material's weighting fluxes on a nuclide's grid, (fluxes, E)."""
    _, spectrum, _, escape = MATERIALS[material]
    stored = np.load(RESULTS / "spectra.npz")
    e, f = stored[f"{spectrum}/energy"], stored[f"{spectrum}/flux"]
    phi = np.interp(energy[::-1], e[::-1], f[::-1] / f.max(), left=0.0, right=0.0)[::-1]
    if escape is None:
        return phi[None]
    sigma_t = np.interp(energy[::-1], grid[::-1], total[::-1])[::-1]
    return np.stack([phi, phi * escape / (sigma_t + escape)])


def bands(energy, flux):
    masks = [m for hi, lo in pairwise(BAND_EDGES) if (m := (energy <= hi) & (energy > lo)).any()]
    return np.array([f * m for f in flux for m in masks]), [len(masks)] * len(flux)


def one(job):
    """N_k max_T |rate error| per mode count, (modes + 1, fluxes * bands, 4), and N_k's
    reference rates, (fluxes * bands, 4) and whole-range (fluxes, 4)."""
    material, name, grid, total = job
    densities, _, range_of, _ = MATERIALS[material]
    range_name = range_of(name)
    _, lowest, highest, reference, _, floor = RANGES[range_name]
    labels, values = labels_in(name, lowest, highest)
    energy, curves = load(name, labels, grid, floor)
    train = np.unique(np.append(np.arange(0, len(labels), 2), len(labels) - 1))
    test = np.setdiff1d(np.arange(len(labels)), train)
    ref = int(np.abs(values[train] - reference).argmin())
    modes = temperature_modes(curves[train], energy, values[train], ref, max_modes=MAX_MODES)
    flux = fluxes(material, energy, grid, total)
    pieces, per = bands(energy, flux)
    held = curves[test]
    exact = rates(modes, held, pieces)  # (pieces, T, 4)
    relative = rate_error_path(modes, held, values[test], pieces)  # (modes + 1, pieces, T, 4)
    n = densities[name]
    error = n * np.abs(relative * exact[None]).max(axis=2)
    base = n * rates(modes, modes.base[None], pieces)[:, 0]
    whole = n * rates(modes, modes.base[None], flux)[:, 0]
    return {
        "material": material,
        "nuclide": name,
        "range": range_name,
        "error": error,
        "base": base,
        "whole": whole,
        "per": per,
    }


def allot(rows, tolerance):
    """Modes per nuclide for the material's rates within tolerance, by the greedy rule; None
    for a nuclide if the material cannot reach it."""
    base = sum(r["base"] for r in rows)  # (pieces, 4)
    whole = sum(r["whole"] for r in rows)  # (fluxes, 4)
    whole_per_piece = np.repeat(whole, rows[0]["per"], axis=0)
    significant = (np.abs(base) >= BAND_SHARE * np.abs(whole_per_piece)) & (base != 0.0)
    count = [0] * len(rows)
    while True:
        error = sum(r["error"][c] for r, c in zip(rows, count, strict=True))
        ratio = np.where(significant, error / np.where(base != 0.0, np.abs(base), 1.0), 0.0)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        if ratio[worst] <= tolerance:
            return count, float(ratio.max())
        share = [
            r["error"][c][worst] if c + 1 < r["error"].shape[0] else -1.0
            for r, c in zip(rows, count, strict=True)
        ]
        k = int(np.argmax(share))
        if share[k] <= 0.0:
            return [None] * len(rows), float(ratio.max())
        count[k] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.environ["OPENMC_CROSS_SECTIONS"] = str(OUT / "cross_sections.xml")
    start = time.perf_counter()
    jobs = []
    for material, (densities, *_) in MATERIALS.items():
        grid, total = material_grid(material)
        jobs += [(material, name, grid, total) for name in densities]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs))
    ranks = {
        (r["range"], r["nuclide"]): r for r in json.loads((RESULTS / "ranks.json").read_text())
    }
    out = {"materials": {}, "groups": {}}
    for material in MATERIALS:
        mine = [r for r in rows if r["material"] == material]
        entry = {"nuclides": [r["nuclide"] for r in mine], "ranges": [r["range"] for r in mine]}
        entry["own_0.001"] = [ranks[(r["range"], r["nuclide"])]["modes_0.001"] for r in mine]
        for tol in TOLERANCES:
            count, worst = allot(mine, tol)
            entry[f"modes_{tol:g}"] = count
            entry[f"worst_{tol:g}"] = worst
        out["materials"][material] = entry
    for group, members in GROUPS.items():
        g = {}
        for key in ("own_0.001", "modes_0.01", "modes_0.001"):
            pairs = {}
            for m in members:
                e = out["materials"][m]
                for name, rng, c in zip(e["nuclides"], e["ranges"], e[key], strict=True):
                    c = MAX_MODES if c is None else c  # unreachable: counted at the cap
                    pairs[(name, rng)] = max(pairs.get((name, rng), 0), c)
            g[key] = {"bases": len(pairs), "modes": sum(pairs.values())}
        out["groups"][group] = g
    (RESULTS / "terms.json").write_text(json.dumps(out, indent=1))
    print(f"{time.perf_counter() - start:.0f} s")
    print("material   nuclide  range        own 0.1%  material 1%  material 0.1%")
    for material, e in out["materials"].items():
        for i, name in enumerate(e["nuclides"]):
            print(
                f"{material:10s} {name:7s}  {e['ranges'][i]:12s} {e['own_0.001'][i]!s:>8}"
                f"  {e['modes_0.01'][i]!s:>11}  {e['modes_0.001'][i]!s:>13}"
            )
        print(f"{'':10s} worst {e['worst_0.01']:.2e} / {e['worst_0.001']:.2e}")
    print("group                          bases  own 0.1%  material 1%  material 0.1%")
    for group, g in out["groups"].items():
        print(
            f"{group:30s} {g['own_0.001']['bases']:5d}  {g['own_0.001']['modes']:8d}"
            f"  {g['modes_0.01']['modes']:11d}  {g['modes_0.001']['modes']:13d}"
        )


if __name__ == "__main__":
    main()
