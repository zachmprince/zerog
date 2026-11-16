"""Study 09: the 1D reference solver's k and per-cell rates against its OpenMC twins.

Usage:
    run.py <case> [--rtol R] [--subdivide S] [--exact] [--orders L] [--sn N] [--rings N]
           [--polar N] [--save]

Builds the case's problem on one union grid (zerog.energy.mix.build_problem), solves k in space
(zerog.space.reference.solve_k_space) and, if benchmarks/06-pin-cells/<case>.json exists,
compares k, per-cell rates and per-region flux bins with it. The grid defaults to decision 010's
(rtol 1e-3, subdivide 2): at 1% and no subdivision the SFR cell was 232 pcm off, all of it a
softer spectrum, as study 04 found for 1% grids in 0D. --exact keeps the exact anisotropic
windows; by default the Legendre form (8, 1.0) runs, within 1 pcm of them (decision 013).
--orders adds elastic Legendre orders to a slab. --save writes k, the flux and timings to
results/<case>-<tag>.npz (gitignored).

Set ZEROG_KERNEL_CACHE to keep kernels between runs; delete it when the study is done.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from cases import CASES, cells  # noqa: E402

from zerog.energy.fission import production_rates  # noqa: E402
from zerog.energy.grid import panel_rate  # noqa: E402
from zerog.energy.mix import build_problem  # noqa: E402
from zerog.space.reference import cylinder_space, slab_space, solve_k_space  # noqa: E402
from zerog.space.slab import REFLECTIVE, VACUUM  # noqa: E402

TWINS = HERE.parents[2] / "benchmarks" / "06-pin-cells"
RESULTS = HERE.parent / "results"
CACHE = os.environ.get("ZEROG_KERNEL_CACHE")


def build(case, rtol, legendre, orders, subdivide=2):
    spec = CASES[case]
    # A material is {nuclide: density} at the case's label, or (label, {nuclide: density}).
    materials = {
        name: value if isinstance(value, tuple) else (spec["label"], value)
        for name, value in spec["materials"].items()
    }
    return build_problem(
        materials,
        energy_min=spec["energy_min"],
        sab=spec["sab"],
        rtol=rtol,
        subdivide=subdivide,
        cache=CACHE,
        legendre=legendre,
        orders=orders,
        workers=int(os.environ["ZEROG_BUILD_WORKERS"])
        if "ZEROG_BUILD_WORKERS" in os.environ
        else None,
    )


def space_of(case, problem, orders, sn, rings, polar):
    """The case's Space, pair densities, per-cell composition and volumes."""
    spec = CASES[case]
    names, edges = cells(case)
    composition = np.array([problem.material(n) for n in names])
    edges = np.array(edges)
    if spec["geometry"] == "slab":
        dx = np.diff(np.concatenate([[0.0], edges]))
        right = VACUUM if spec["boundary"] == "vacuum" else REFLECTIVE
        space, d_r, d_s = slab_space(
            composition, dx, sn=sn, left=REFLECTIVE, right=right, orders=orders
        )
        return space, d_r, d_s, composition, dx
    if orders:
        raise ValueError("the cylinder scatters isotropically: no orders")
    space, d_r, d_s, area = cylinder_space(composition, edges, rings, polar)
    return space, d_r, d_s, composition, area


def cell_rates(problem, composition, volume, flux):
    """Per cell and term: volume-integrated (n,gamma), fission and nu-fission of flux."""
    ops = problem.ops
    w = ops.rate_weights
    fission_xs = [problem.fission_xs(t) for t in range(len(problem.keys))]
    out = {"(n,gamma)": [], "fission": [], "nu-fission": []}
    for x, v in enumerate(volume):
        f = flux[x, 0]
        n = composition[x]
        out["(n,gamma)"].append(
            [v * n[t] * panel_rate(term.capture, f, w) for t, term in enumerate(problem.terms)]
        )
        out["fission"].append([v * n[t] * panel_rate(fission_xs[t], f, w) for t in range(len(n))])
        out["nu-fission"].append(v * production_rates(problem.fission, n, problem.energy, f, w))
    return {k: np.array(v) for k, v in out.items()}


def bin_integrals(energy, flux, low, high):
    """The lethargy integral of F, linear in lethargy between nodes, over each bin [low, high]:
    exact for the interpolant, with F interpolated at bin edges that fall between nodes."""
    u = np.log(energy[0] / energy)
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (flux[1:] + flux[:-1]) * np.diff(u))])

    def at(e):
        x = np.log(energy[0] / e)
        j = np.clip(np.searchsorted(u, x, side="right") - 1, 0, u.shape[0] - 2)
        t = (x - u[j]) / (u[j + 1] - u[j])
        f = flux[j] + t * (flux[j + 1] - flux[j])
        return cumulative[j] + 0.5 * (flux[j] + f) * (x - u[j])

    return at(low) - at(high)


def region_bins(problem, names, volume, flux, low, high):
    """Each region's volume-integrated flux in the twin's bins."""
    out = {}
    for region in dict.fromkeys(names):
        total = sum(v * flux[x, 0] for x, v in enumerate(volume) if names[x] == region)
        out[region] = bin_integrals(problem.energy, total, low, high)
    return out


def compare(case, problem, eigen, composition, volume):
    path = TWINS / f"{case}.json"
    if not path.exists():
        print(f"  no twin at {path}")
        return None
    twin = json.loads(path.read_text())
    names, _ = cells(case)
    scaled = eigen.k * eigen.flux  # one fission neutron produced, emitted as 1 / k (twin.py)
    rates = cell_rates(problem, composition, volume, scaled)
    nuclides = [n for n, _ in problem.keys]
    pcm = (eigen.k - twin["k"]) * 1e5
    print(f"  k {eigen.k:.6f} vs {twin['k']:.6f} +- {twin['k_std']:.6f}: {pcm:+.1f} pcm")
    rows = []
    for record in twin["cells"]:
        x = record["cell"]
        for row in record["rates"]:
            score, nuclide = row["score"], row["nuclide"]
            if score not in rates or nuclide not in nuclides or row["mean"] <= 0.0:
                continue
            ours = rates[score][x, nuclides.index(nuclide)]
            rel = ours / row["mean"] - 1.0
            rows.append((score, nuclide, x, ours, row["mean"], row["std. dev."], rel))
    worst = {}
    for score, nuclide, x, _, mean, std, rel in rows:
        gated = std / mean <= 0.001
        key = (score, gated)
        if key not in worst or abs(rel) > abs(worst[key][-1]):
            worst[key] = (nuclide, x, std / mean, rel)
    for (score, gated), (nuclide, x, sd, rel) in sorted(worst.items()):
        tag = "gated" if gated else "reported"
        print(
            f"  {score:10s} {tag:8s} worst {nuclide:6s} cell {x:2d}: {rel * 100:+.3f}% "
            f"(twin sd {sd * 100:.3f}%, {rel / sd:+.1f} sd)"
        )
    low = np.array(twin["edges_low"])
    high = np.array(twin["edges_high"])
    bins = region_bins(problem, names, volume, scaled, low, high)
    for region, tallied in twin["regions"].items():
        ours = bins[region]
        mean = np.array(tallied["flux"])
        std = np.array(tallied["flux_std"])
        t = (std > 0) & (std < 0.3 * mean)  # a bin of one or two twin events is noise
        z = (ours[t] - mean[t]) / std[t]
        print(
            f"  flux {region:7s} {t.sum()} bins: rms z {np.sqrt(np.mean(z**2)):.2f}, "
            f"max |z| {np.abs(z).max():.1f}, "
            f"total {ours[t].sum() / mean[t].sum() * 100 - 100:+.3f}%"
        )
    return pcm, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=list(CASES))
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--subdivide", type=int, default=2)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--orders", type=int, default=0)
    parser.add_argument("--sn", type=int, default=16)
    parser.add_argument("--rings", type=int, default=4)
    parser.add_argument("--polar", type=int, default=4)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    legendre = None if args.exact else (8, 1.0)
    start = time.perf_counter()
    problem = build(args.case, args.rtol, legendre, args.orders, args.subdivide)
    built = time.perf_counter() - start
    space, d_r, d_s, composition, volume = space_of(
        args.case, problem, args.orders, args.sn, args.rings, args.polar
    )
    print(
        f"{args.case}: {problem.energy.shape[0]} nodes, {space.n_cells} cells, "
        f"{space.pair_term.shape[0]} pairs, build {built:.0f} s",
        flush=True,
    )
    start = time.perf_counter()
    eigen = solve_k_space(problem.ops, problem.fission, space, d_r, d_s, composition, volume)
    solved = time.perf_counter() - start
    print(
        f"  k {eigen.k:.6f} in {solved:.0f} s: {eigen.iterations} iterations, "
        f"{eigen.sweeps} sweeps, {eigen.block_marches} block marches",
        flush=True,
    )
    compare(args.case, problem, eigen, composition, volume)
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        tag = f"r{args.rtol:g}s{args.subdivide}-{'exact' if args.exact else 'leg'}-L{args.orders}"
        np.savez(
            RESULTS / f"{args.case}-{tag}.npz",
            energy=problem.energy,
            flux=eigen.flux[:, 0],
            k=eigen.k,
            history=eigen.history,
            build_s=built,
            solve_s=solved,
        )


if __name__ == "__main__":
    main()
