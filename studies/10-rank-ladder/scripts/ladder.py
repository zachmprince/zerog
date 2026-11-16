"""Study 10: the space-energy rank of real-data pin cells (decision 014's rank metric).

Usage:
    ladder.py <case> [--rtol R] [--subdivide S] [--rings N] [--polar N] [--max-modes M]

Solves k for the case with zerog.space.reference.solve_k_space, keeping the last sweep's angular
flux, and measures the best rank-M truncations of psi(x, Omega, E) and of phi(x, E)
(zerog.analysis.rank). The error is the worst per-cell capture or fission rate error over the
nuclide-cell pairs that carry at least GATE_SHARE of their cell's absorption. A summary goes to
results/<case>-<grid>.npz (gitignored): singular values, error paths and modes for 1% and 0.1%.

Set ZEROG_KERNEL_CACHE to keep kernels between runs; delete it when the study is done.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
# This study's cases module must come first: it stands in for study 09's (cases.py).
sys.path.insert(0, str(HERE.parents[1] / "09-reference-twins" / "scripts"))
sys.path.insert(0, str(HERE))
from cases import CASES  # noqa: E402
from run import build, space_of  # noqa: E402

from zerog.analysis.rank import (  # noqa: E402
    angular_path,
    band_indices,
    converged_rank,
    cylinder_entries,
    lethargy_weights,
    scalar_path,
    slab_entries,
)
from zerog.space.reference import solve_k_space  # noqa: E402

RESULTS = HERE.parent / "results"
GATE_SHARE = 1e-3
TOLERANCES = (1e-2, 1e-3)


def reactions(problem, composition):
    """Macroscopic capture and fission of each term, (energies, cells), and where each is gated."""
    xs, mask, labels = [], [], []
    fission = [problem.fission_xs(t) for t in range(len(problem.keys))]
    for t, term in enumerate(problem.terms):
        for label, micro in (("capture", term.capture), ("fission", fission[t])):
            if not micro.any() or not composition[:, t].any():
                continue
            xs.append(micro[:, None] * composition[None, :, t])
            labels.append(f"{problem.keys[t][0]} {label}")
    return xs, mask, labels


def gate(problem, composition, flux, xs):
    """Cells where each reaction carries at least GATE_SHARE of the cell's absorption."""
    w = lethargy_weights(problem.energy)
    phi = flux[:, 0].T  # (energies, cells)
    rates = np.array([(w[:, None] * sigma * phi).sum(axis=0) for sigma in xs])
    absorption = rates.sum(axis=0)
    return [r >= GATE_SHARE * absorption for r in rates]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=list(CASES))
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--subdivide", type=int, default=1)
    parser.add_argument("--rings", type=int, default=4)
    parser.add_argument("--polar", type=int, default=4)
    parser.add_argument("--sn", type=int, default=16)
    parser.add_argument("--max-modes", type=int, default=300)
    parser.add_argument(
        "--bands",
        type=float,
        nargs="*",
        help="inner band edges in eV, descending: also separate psi in these energy bands (M9)",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    problem = build(args.case, args.rtol, (8, 1.0), 0, args.subdivide)
    space, d_r, d_s, composition, volume = space_of(
        args.case, problem, 0, args.sn, args.rings, args.polar
    )
    n = problem.energy.shape[0]
    if space.geometry == 2:
        psi = np.zeros((n, space.mu.shape[0], space.c_ring.shape[0]))
        weight, cell = cylinder_entries(space)
    else:
        psi = np.zeros((n, 2 * space.mu.shape[0], space.n_cells))
        weight, cell = slab_entries(space.w, space.dx)
    print(
        f"{args.case}: {n} nodes, {space.n_cells} cells, {weight.shape[0]} (x, Omega) entries, "
        f"psi {psi.nbytes / 1e9:.1f} GB, build {time.perf_counter() - start:.0f} s",
        flush=True,
    )
    start = time.perf_counter()
    eigen = solve_k_space(
        problem.ops, problem.fission, space, d_r, d_s, composition, volume, psi=psi
    )
    print(f"  k {eigen.k:.6f} in {time.perf_counter() - start:.0f} s", flush=True)
    xs, _, labels = reactions(problem, composition)
    mask = gate(problem, composition, eigen.flux, xs)
    wu = lethargy_weights(problem.energy)
    start = time.perf_counter()
    paths = {
        "angular": angular_path(psi, wu, weight, cell, volume, xs, mask, max_modes=args.max_modes),
        "scalar": scalar_path(eigen.flux[:, 0].T, wu, volume, xs, mask),
    }
    if args.bands:
        edges = [problem.energy[0], *args.bands, problem.energy[-1]]
        bands = band_indices(problem.energy, edges)
        paths["banded"] = angular_path(
            psi, wu, weight, cell, volume, xs, mask, bands=bands, max_modes=args.max_modes
        )
        # Unknowns: each band's modes times its energy points, against one global expansion.
        for name in ("angular", "banded"):
            print(f"  {name}: {len(bands) if name == 'banded' else 1} band(s)", flush=True)
        print(f"  band sizes {[len(b) for b in bands]}", flush=True)
    print(f"  SVD {time.perf_counter() - start:.0f} s", flush=True)
    summary = {"k": eigen.k, "nodes": n, "entries": weight.shape[0]}
    for name, path in paths.items():
        ranks = [converged_rank(path["cell"], tol) for tol in TOLERANCES]
        print(
            f"  {name:8s} modes for 1%: {ranks[0]}, for 0.1%: {ranks[1]} "
            f"(of {path['S'].shape[0]}); cell error at 10/30/100 modes: "
            + ", ".join(
                f"{path['cell'][m - 1]:.2e}" for m in (10, 30, 100) if m <= path["S"].shape[0]
            ),
            flush=True,
        )
        for key, value in path.items():
            summary[f"{name}_{key}"] = value
        summary[f"{name}_ranks"] = np.array(ranks)
    gated = [labels[r] for r in range(len(labels)) if mask[r].any()]
    print(f"  gated reactions: {', '.join(gated)}")
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / f"{args.case}-r{args.rtol:g}s{args.subdivide}.npz", **summary)


if __name__ == "__main__":
    main()
