"""M2: modes per nuclide for 1% and 0.1% rates over temperature ranges, on the fine library.

    pixi run python -u ranks.py [--workers 4] [--only U238]

For each range and nuclide, every library temperature in the range is read, and the curves
(total, elastic, capture, fission) are put on the union of their grids. Ranges for the SFR are
cut at its 50 eV floor.
- Training temperatures are every other one, starting at the range's bottom, plus its top.
- The ones between are held out, and the splines in sqrt(T) must reproduce them.
- The SVD (zerog.data.separable) is weighted by lethargy alone. The rate errors are weighted by:
  - the range's spectra from spectra.py;
  - a flat flux per unit lethargy (infinite dilution: nearly a null test in the resolved range,
    since broadening keeps a resonance's area);
  - narrow-resonance fluxes at DILUTIONS on the nuclide's own total.
- The gated count is the fewest modes whose worst rate error stays within the tolerance, over
  held-out temperatures, spectra, reactions and decade bands in energy (bands carrying at least
  BAND_SHARE of the whole-range rate). Bands stop errors in separate resonances from cancelling.
  The whole-range count is reported beside it.
- At the gated 0.1% count, the error is also reported as a share of the Doppler change
  |R(T) - R(T_ref)|, which is what a temperature coefficient depends on.
- The per-reaction comparison separates elastic, capture and fission each on its own, gated the
  same way, and sums their counts. The total is left out, as a sum of the others.

Writes results/ranks.json and prints a table.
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
from make_library import OUT  # noqa: E402

from zerog.data.grid import major_curves  # noqa: E402
from zerog.data.neutron import read_reactions  # noqa: E402
from zerog.data.separable import modes_for, rate_errors, rates, temperature_modes  # noqa: E402
from zerog.data.temperature import library_temperatures  # noqa: E402

RESULTS = HERE / "results"
TOLERANCES = (1e-2, 1e-3)
DILUTIONS = (20.0, 100.0, 1000.0)  # barns per atom of the nuclide
BAND_EDGES = np.array([2.0e7, *10.0 ** np.arange(7.0, -5.5, -1.0)])  # eV, descending to 1e-5
BAND_SHARE = 1e-2
CHANGE_FLOOR = 1e-3  # a Doppler change is reported where it is at least this share of the rate
ACTINIDES = ["U235", "U236", "U238", "Pu239", "Pu240", "Pu241", "Pu242", "Am241"]
GADOLINIUM = ["Gd152", "Gd154", "Gd155", "Gd156", "Gd157", "Gd158", "Gd160"]
PRODUCTS = ["Xe135", "Sm149", "Rh103", "Tc99", "Cs133", "Nd143"]
PWR_SPECTRA = ("pwr-uo2", "pwr-mox", "pwr-gd", "pwr-burned")
SFR_FLOOR = 50.0  # eV, the SFR cases' cutoff (study 03)
SFR_FUEL = ["U235", "U238", "Pu239", "Pu240", "Pu241", "Pu242", "Am241", "O16"]
# name: (nuclides, lowest K, highest K, reference K, spectra, lowest energy in eV)
RANGES = {
    "pwr-fuel": (ACTINIDES + GADOLINIUM + PRODUCTS + ["O16"], 300.0, 1500.0, 900.0, PWR_SPECTRA, 0),
    "sfr-fuel": (SFR_FUEL, 600.0, 2000.0, 1200.0, ("sfr",), SFR_FLOOR),
    "moderator": (["H1", "O16"], 550.0, 650.0, 600.0, PWR_SPECTRA, 0.0),
    "clad": (["Zr90"], 550.0, 750.0, 650.0, PWR_SPECTRA, 0.0),
    "sfr-coolant": (["Na23", "Fe56", "Cr52", "Ni58"], 600.0, 900.0, 740.0, ("sfr",), SFR_FLOOR),
}


def labels_in(name, lowest, highest):
    labels, values = library_temperatures(name)
    keep = (values >= lowest - 0.5) & (values <= highest + 0.5)
    return [label for label, k in zip(labels, keep, strict=True) if k], values[keep]


def load(name, labels, floor):
    """Curves (T, 4, E) for each label on the union of their grids above floor, and that grid."""
    data = [read_reactions(name, label) for label in labels]
    energy = np.unique(np.concatenate([d.energy for d in data]))[::-1]
    energy = energy[energy >= floor]
    curves = np.empty((len(labels), 4, energy.shape[0]))
    for t, d in enumerate(data):
        major = major_curves(d)
        for c in range(4):
            curves[t, c] = np.interp(energy[::-1], d.energy[::-1], major[c, ::-1])[::-1]
    return energy, curves


def spectra_on(energy, names):
    """The named spectra on a grid, each normalized to a peak of one, plus a flat flux."""
    stored = np.load(RESULTS / "spectra.npz")
    out = [np.ones_like(energy)]
    for name in names:
        e, f = stored[f"{name}/energy"], stored[f"{name}/flux"]
        on = np.interp(energy[::-1], e[::-1], f[::-1], left=0.0, right=0.0)[::-1]
        out.append(on / on.max())
    return np.array(out)


def banded(modes, curves, flux):
    """Fluxes masked to each decade band, as (spectra * bands, E), and which band rates carry
    BAND_SHARE of their whole-range rate, as (spectra * bands, T, reactions)."""
    energy = modes.energy
    masks = [m for hi, lo in pairwise(BAND_EDGES) if (m := (energy <= hi) & (energy > lo)).any()]
    pieces = np.array([f * m for f in flux for m in masks])
    whole = np.repeat(rates(modes, curves, flux), len(masks), axis=0)
    part = rates(modes, curves, pieces)
    return pieces, np.abs(part) >= BAND_SHARE * np.abs(whole)


def doppler_share(modes, curves, temperatures, flux, n_modes):
    """Worst and median |rate error| / |R(T) - R(T_ref)| at n_modes, over whole-range rates whose
    Doppler change is at least CHANGE_FLOOR of the rate; (None, None) if none is."""
    exact = rates(modes, curves, flux)
    change = exact - rates(modes, modes.base[None], flux)
    error = rate_errors(modes, curves, temperatures, flux, n_modes) * exact
    keep = np.abs(change) >= CHANGE_FLOOR * np.abs(exact)
    if not keep.any():
        return None, None
    ratio = np.abs(error[keep]) / np.abs(change[keep])
    return float(ratio.max()), float(np.median(ratio))


def one(job):
    range_name, name = job
    _, lowest, highest, reference, spectra, floor = RANGES[range_name]
    start = time.perf_counter()
    labels, values = labels_in(name, lowest, highest)
    energy, curves = load(name, labels, floor)
    # Every other temperature trains, and so do both ends, so held-out ones are interior.
    train = np.unique(np.append(np.arange(0, len(labels), 2), len(labels) - 1))
    test = np.setdiff1d(np.arange(len(labels)), train)
    ref = int(np.abs(values[train] - reference).argmin())
    # Narrow-resonance fluxes sigma_0 / (sigma_t + sigma_0) on the nuclide's own total at the
    # reference temperature span self-shielding from a pin's centre to dilute.
    total = curves[train][ref, 0]
    dilute = [d / (total + d) for d in DILUTIONS]
    flux = np.vstack([spectra_on(energy, spectra), dilute])
    # Reactions absent from the nuclide (fission of a non-fissile one) are dropped.
    present = [c for c in range(4) if np.abs(curves[:, c]).max() > 0.0]
    held = curves[test][:, present]
    stacked = temperature_modes(curves[train][:, present], energy, values[train], ref)
    pieces, include = banded(stacked, held, flux)
    row = {
        "range": range_name,
        "nuclide": name,
        "nodes": int(energy.shape[0]),
        "train": values[train].round(1).tolist(),
        "reference": float(values[train][ref]),
        "singular": (stacked.singular / stacked.singular[0]).tolist() if stacked.n_modes else [],
    }
    for tol in TOLERANCES:
        whole, worst_whole = modes_for(stacked, held, values[test], flux, tol)
        bands, worst = modes_for(stacked, held, values[test], pieces, tol, include)
        row[f"whole_{tol:g}"] = whole
        row[f"modes_{tol:g}"] = bands
        row[f"worst_whole_{tol:g}"] = worst_whole.tolist()
        row[f"worst_{tol:g}"] = worst.tolist()
        split = []
        for c in present[1:]:  # present[0] is the total
            single = temperature_modes(curves[train][:, [c]], energy, values[train], ref)
            one_held = curves[test][:, [c]]
            one_pieces, one_include = banded(single, one_held, flux)
            n, _ = modes_for(single, one_held, values[test], one_pieces, tol, one_include)
            split.append(n)
        row[f"split_{tol:g}"] = split
    n = row["modes_0.001"]
    row["doppler_share"] = (
        doppler_share(stacked, held, values[test], flux, n) if n is not None else (None, None)
    )
    row["seconds"] = time.perf_counter() - start
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    os.environ["OPENMC_CROSS_SECTIONS"] = str(OUT / "cross_sections.xml")
    jobs = [
        (r, n)
        for r, (names, *_) in RANGES.items()
        for n in names
        if not args.only or n in args.only
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs))
    path = RESULTS / ("ranks.json" if not args.only else "ranks-only.json")
    path.write_text(json.dumps(rows, indent=1))
    print(
        "range        nuclide  nodes   T  whole 0.1%  bands 1%  0.1%  split  Doppler worst/median"
    )
    for r in rows:
        split = r["split_0.001"]
        total = "n/a" if None in split else str(sum(split))
        worst, median = r["doppler_share"]
        share = "-" if worst is None else f"{worst:.3f}/{median:.4f}"
        print(
            f"{r['range']:12s} {r['nuclide']:7s} {r['nodes']:7d} {len(r['train']):3d}  "
            f"{r['whole_0.001']!s:>10}  {r['modes_0.01']!s:>8}  {r['modes_0.001']!s:>4}  "
            f"{total:>5}  {share:>20}"
        )


if __name__ == "__main__":
    main()
