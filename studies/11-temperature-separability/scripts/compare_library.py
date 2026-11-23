"""M1's check: the NJOY fine-temperature library against the official one at shared temperatures.

    pixi run python -u compare_library.py curves        # every nuclide, the shared labels
    pixi run python -u compare_library.py k [--rtol R]  # Phase 1's PWR and SFR k-infinity

curves: total, elastic, capture and fission (zerog.data.grid.major_curves) from both libraries,
on the union of their grids, at 250, 294, 600, 900 and 1200 K. It reports the largest relative
difference where a curve is above 1e-3 of its maximum, and the difference of its resonance
integral (lethargy-weighted, 0.5 eV to 1 MeV), a 1/E-flux rate.

k: build_mix and solve_k for study 03's PWR (600 K) and SFR (900 K) mixes with each library on
the same grid settings. The libraries are switched by OPENMC_CROSS_SECTIONS before each build.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "03-k-infinity" / "scripts"))
from cases import CASES as K_CASES
from make_library import COOLANT, FUEL, OUT

from zerog.data.grid import major_curves
from zerog.data.neutron import read_reactions
from zerog.energy.eigen import solve_k
from zerog.energy.mix import build_mix

OFFICIAL = Path.home() / "data/endfb80/endfb-viii.0-hdf5/cross_sections.xml"
FINE = OUT / "cross_sections.xml"
LABELS = ("250K", "294K", "600K", "900K", "1200K")
CURVES = ("total", "elastic", "capture", "fission")
RI_RANGE = (1.0e6, 0.5)  # eV, high to low


def use(library):
    os.environ["OPENMC_CROSS_SECTIONS"] = str(library)


def curves_at(name, label, library):
    use(library)
    data = read_reactions(name, label)
    return data.energy, major_curves(data)


def on(energy, own_energy, curve):
    return np.interp(energy, own_energy[::-1], curve[::-1])


def resonance_integral(energy, curve):
    """Integral of sigma dE / E over RI_RANGE, trapezoidal in lethargy on a descending grid."""
    keep = (energy <= RI_RANGE[0]) & (energy >= RI_RANGE[1])
    e, s = energy[keep], curve[keep]
    du = np.log(e[:-1] / e[1:])
    return float(np.sum(0.5 * (s[:-1] + s[1:]) * du))


def compare_curves(names):
    print("nuclide label  curve     max rel diff  at eV       RI rel diff")
    worst = {}
    for name in names:
        for label in LABELS:
            try:
                e_off, c_off = curves_at(name, label, OFFICIAL)
                e_new, c_new = curves_at(name, label, FINE)
            except KeyError as missing:
                print(f"{name:7s} {label:6s} missing: {missing}")
                continue
            energy = np.union1d(e_off, e_new)[::-1]
            for c, curve in enumerate(CURVES):
                a = on(energy, e_off, c_off[c])
                b = on(energy, e_new, c_new[c])
                if a.max() <= 0.0:
                    continue
                mask = a > 1e-3 * a.max()
                rel = np.zeros_like(a)
                rel[mask] = np.abs(b[mask] - a[mask]) / a[mask]
                i = int(rel.argmax())
                ri_a = resonance_integral(energy, a)
                ri = (resonance_integral(energy, b) - ri_a) / ri_a if ri_a > 0 else 0.0
                head = f"{name:7s} {label:6s} {curve:8s}"
                print(f"{head}  {rel[i]:11.2e}  {energy[i]:10.4g}  {ri:+11.2e}")
                worst[(name, curve)] = max(worst.get((name, curve), 0.0), abs(ri))
    print("\nlargest |RI difference| per nuclide and curve, over the labels:")
    for (name, curve), value in sorted(worst.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {name:7s} {curve:8s} {value:.2e}")


def compare_k(rtol, subdivide):
    for case_name in ("pwr", "sfr"):
        case = K_CASES[case_name]
        ks = {}
        for tag, library in (("official", OFFICIAL), ("fine", FINE)):
            use(library)
            start = time.perf_counter()
            mix = build_mix(
                case["densities"],
                case["label"],
                energy_min=case["energy_min"],
                sab=case["sab"],
                rtol=rtol,
                subdivide=subdivide,
                legendre=(8, 1.0),
            )
            d = mix.densities
            solution = solve_k(mix.ops, mix.fission, d, d[:, None], 0.0, d)
            ks[tag] = solution.k
            print(
                f"{case_name} {tag:8s}: k = {solution.k:.6f}, {mix.energy.shape[0]} nodes, "
                f"{time.perf_counter() - start:.0f} s",
                flush=True,
            )
        print(f"{case_name}: fine - official = {(ks['fine'] - ks['official']) * 1e5:+.1f} pcm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("curves", "k"))
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--subdivide", type=int, default=1)
    args = parser.parse_args()
    if args.what == "curves":
        compare_curves(args.only or FUEL + COOLANT)
    else:
        compare_k(args.rtol, args.subdivide)


if __name__ == "__main__":
    main()
