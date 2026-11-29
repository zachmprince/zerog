"""M6: the separable path against the full path, in pins and an SFR traverse with temperature
profiles, on the fine library.

    ZEROG_BUILD_WORKERS=8 pixi run python -u solver.py <case> [--variants full separable ...]

The full path makes one term per (nuclide, label), so each fuel temperature carries its own
curves and kernels. The separable path (zerog.energy.separable) makes each fuel nuclide one base
term plus M3's curve modes and M5's free gas kernel modes, with densities N a_r(T). Both share
one grid (the full path's) and fixed free gas tops at 400 kT of the fuel range's top, and solve k
with study 10's settings (1% grid, Legendre form, isotropic cylinder with 4 tracks per ring and 4
polar angles, or S16 slab).

Cases:
- uo2-profile: study 10's pin, fuel at 1200, 900 and 600 K, which are training labels;
- profile-10: ten equal-area fuel rings from 1375 to 675 K, a parabola in radius, at held-out
  labels only;
- sfr-gradient: study 10's SFR core and blanket traverse with the core in five zones from 1825
  to 825 K (held out), the blanket's fuel at 875 K, and sodium and steel at 900 K.

Memory: each (nuclide, label) term carries its own inelastic rows, about 1.7 GB per fuel label
on the PWR grid, so profile-10's and sfr-gradient's full paths do not fit in 31 GB. Their full
paths take every fuel nuclide's inelastic rows (the emission curve and the rows) from the
separable reference label, as the separable path does, and share them (build_inelastic). They
then check the curves and thermal kernels at held-out temperatures; uo2-profile's full path keeps
per-label inelastic rows, so it also measures what fixing them at the reference costs.

Variants: full; separable; more (about twice the modes, for the truncation's share); at-reference
(the separable curves, with every free gas kernel at its reference label). Reported: k against
the full path in pcm, and the worst per-cell capture and
fission rate error over nuclide-cell pairs carrying at least GATE_SHARE of the cell's absorption
(decision 014's gate), with build and solve times and term counts. Writes
results/solver-<case>.json.
"""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
STUDY10 = HERE.parents[1] / "10-rank-ladder" / "scripts"
sys.path.insert(0, str(HERE.parents[1] / "09-reference-twins" / "scripts"))
sys.path.insert(0, str(STUDY10))
sys.path.insert(0, str(HERE))
import cases as study10  # noqa: E402
from make_library import OUT  # noqa: E402
from ranks import RESULTS  # noqa: E402
from run import space_of  # noqa: E402

import zerog.energy.mix as mix_module  # noqa: E402
from zerog.energy.grid import panel_rate  # noqa: E402
from zerog.energy.mix import build_problem  # noqa: E402
from zerog.energy.separable import SeparableNuclide  # noqa: E402
from zerog.energy.terms import library_kT  # noqa: E402
from zerog.space.reference import solve_k_space  # noqa: E402

GATE_SHARE = 1e-3
CASES = study10.CASES
PWR_LABELS = tuple(f"{t}K" for t in range(300, 1501, 50))
SFR_LABELS = tuple(f"{t}K" for t in range(600, 2001, 50))
# M3's material counts (0.1%) and M5's free gas counts (0.1%).
PWR_MODES = {"U235": (1, 4), "U238": (5, 4), "O16": (2, 5)}
SFR_MODES = {
    "U235": 0,
    "U238": 3,
    "Pu239": 1,
    "Pu240": 1,
    "Pu241": 0,
    "Pu242": 0,
    "Am241": 0,
    "O16": 0,
}

# Ten equal-area rings, T = 1400 - 75 (i - 1/2) K at ring i, snapped to held-out labels.
RINGS = [1375, 1275, 1225, 1125, 1075, 975, 925, 825, 775, 675]
CASES["profile-10"] = {
    **CASES["uo2-profile"],
    "materials": {
        **{f"fuel-{i}": (f"{t}K", study10.UO2) for i, t in enumerate(RINGS)},
        "clad": study10.ZR,
        "water": study10.WATER,
    },
    "regions": [
        *[(f"fuel-{i}", 0.41 * ((i + 1) / 10) ** 0.5, 1) for i in range(10)],
        ("clad", 0.475, 1),
        ("water", study10._base.PWR_RADIUS, 3),
    ],
}
ZONES = [1825, 1575, 1325, 1075, 825]
COOLANT = {"Na23", "Fe56", "Cr52", "Ni58"}


def _at(material, label):
    """Fuel nuclides at label, sodium and steel at 900 K."""
    return {n: (("900K" if n in COOLANT else label), d) for n, d in material.items()}


CASES["sfr-gradient"] = {
    **CASES["sfr-blanket"],
    "materials": {
        **{f"core-{i}": ("900K", _at(study10.SFR_CORE, f"{t}K")) for i, t in enumerate(ZONES)},
        "outer": ("900K", _at(study10.SFR_BLANKET, "875K")),
    },
    "regions": [*[(f"core-{i}", 6.0 * (i + 1), 6) for i in range(5)], ("outer", 50.0, 20)],
}


def settings(case):
    spec = CASES[case]
    sfr = spec["energy_min"] is not None
    labels = SFR_LABELS if sfr else PWR_LABELS
    fuel = list(SFR_MODES if sfr else PWR_MODES)
    top_label = labels[-1]
    thermal_top = {} if sfr else {n: 400.0 * library_kT(n, top_label) for n in fuel}
    materials = {
        name: value if isinstance(value, tuple) else (spec["label"], value)
        for name, value in spec["materials"].items()
    }
    common = {
        "energy_min": spec["energy_min"],
        "sab": spec["sab"],
        "rtol": 1e-2,
        "subdivide": 1,
        "legendre": (8, 1.0),
        "thermal_top": thermal_top,
        "workers": int(os.environ.get("ZEROG_BUILD_WORKERS", "8")),
    }
    return materials, common, labels, sfr


def separable_for(case, variant):
    """separable: M3's and M5's counts; more: about twice those, for the truncation's share;
    at-reference: M3's curve modes with every free gas kernel at its reference label."""
    _, _, labels, sfr = settings(case)
    if sfr:
        extra = 2 if variant == "more" else 0
        return {n: SeparableNuclide(labels, "1200K", m + extra) for n, m in SFR_MODES.items()}
    out = {}
    for n, (m, t) in PWR_MODES.items():
        if variant == "more":
            m, t = 2 * m + 1, 2 * t
        out[n] = SeparableNuclide(labels, "900K", m, 0 if variant == "at-reference" else t)
    return out


def rates(problem, composition, volume, flux):
    """Per cell and nuclide: volume-integrated capture and fission, summed over its terms."""
    w = problem.ops.rate_weights
    names = sorted({k[0] for k in problem.keys})
    fission = [problem.fission_xs(t) for t in range(len(problem.keys))]
    out = {
        "capture": np.zeros((len(volume), len(names))),
        "fission": np.zeros((len(volume), len(names))),
    }
    for x, v in enumerate(volume):
        f = flux[x, 0]
        for t, key in enumerate(problem.keys):
            d = composition[x, t]
            if d == 0.0:
                continue
            i = names.index(key[0])
            out["capture"][x, i] += v * d * panel_rate(problem.terms[t].capture, f, w)
            if fission[t].any():
                out["fission"][x, i] += v * d * panel_rate(fission[t], f, w)
    return names, out


SHARED_INELASTIC = {"profile-10", "sfr-gradient"}


@contextlib.contextmanager
def inelastic_at(nuclides, label):
    """build_problem with these nuclides' inelastic rows taken at label, whatever their term's."""
    build = mix_module.build_inelastic

    def at_label(terms, *args, **kwargs):
        moved = [(t[0], label, t[2]) if t is not None and t[0] in nuclides else t for t in terms]
        return build(moved, *args, **kwargs)

    mix_module.build_inelastic = at_label
    try:
        yield
    finally:
        mix_module.build_inelastic = build


def run(case, variant, grid=None):
    materials, common, _, sfr = settings(case)
    start = time.perf_counter()
    separable = None if variant == "full" else separable_for(case, variant)
    shared = variant == "full" and case in SHARED_INELASTIC
    fuel = set(SFR_MODES if sfr else PWR_MODES)
    reference = "1200K" if sfr else "900K"
    with inelastic_at(fuel, reference) if shared else contextlib.nullcontext():
        problem = build_problem(materials, separable=separable, grid=grid, **common)
    built = time.perf_counter() - start
    space, d_r, d_s, composition, volume = space_of(case, problem, 0, 16, 4, 4)
    start = time.perf_counter()
    eigen = solve_k_space(problem.ops, problem.fission, space, d_r, d_s, composition, volume)
    solved = time.perf_counter() - start
    names, r = rates(problem, composition, volume, eigen.flux)
    pairs = int((composition != 0.0).sum())
    print(
        f"{case} {variant}: k {eigen.k:.6f}, {len(problem.keys)} terms, {pairs} (cell, term) "
        f"pairs, {problem.energy.shape[0]} nodes, build {built:.0f} s, solve {solved:.0f} s",
        flush=True,
    )
    return problem, {
        "k": eigen.k,
        "terms": len(problem.keys),
        "pairs": pairs,
        "build": built,
        "solve": solved,
        "sweeps": eigen.sweeps,
        "names": names,
        "rates": {k: v.tolist() for k, v in r.items()},
    }


def compare(full, other):
    names = full["names"]
    cap = np.array(full["rates"]["capture"])
    fis = np.array(full["rates"]["fission"])
    absorption = cap.sum(axis=1) + fis.sum(axis=1)
    worst, where = 0.0, None
    for kind in ("capture", "fission"):
        ref = np.array(full["rates"][kind])
        idx = [other["names"].index(n) for n in names]
        mine = np.array(other["rates"][kind])[:, idx]
        gated = ref >= GATE_SHARE * absorption[:, None]
        err = np.where(gated, np.abs(mine / np.where(ref != 0, ref, 1) - 1.0), 0.0)
        x, i = np.unravel_index(err.argmax(), err.shape)
        if err[x, i] > worst:
            worst, where = float(err[x, i]), f"{names[i]} {kind}, cell {x}"
    return {"dk_pcm": 1e5 * (other["k"] - full["k"]) / full["k"], "worst": worst, "where": where}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["uo2-profile", "profile-10", "sfr-gradient"])
    parser.add_argument(
        "--variants", nargs="*", default=["full", "separable", "more", "at-reference"]
    )
    args = parser.parse_args()
    os.environ["OPENMC_CROSS_SECTIONS"] = str(OUT / "cross_sections.xml")
    full_problem, full = run(args.case, "full")
    grid = (full_problem.energy, full_problem.coarse)
    del full_problem
    out = {"full": full}
    for variant in args.variants:
        if variant == "full" or (variant == "at-reference" and args.case == "sfr-gradient"):
            continue
        _, out[variant] = run(args.case, variant, grid)
        out[variant]["vs_full"] = compare(full, out[variant])
        c = out[variant]["vs_full"]
        print(
            f"  {variant} vs full: {c['dk_pcm']:+.1f} pcm, worst gated rate {c['worst']:.2e} "
            f"({c['where']})",
            flush=True,
        )
    (RESULTS / f"solver-{args.case}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
