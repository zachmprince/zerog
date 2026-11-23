"""M3's cost model: the separable collapse against one-group node solves, timed.

    pixi run python -u cost.py

A PGD enrichment adds one energy mode eps_m. The spatial subproblem then needs, for each term t
(a nuclide's base or one of its temperature modes) and reaction, the collapse
c[t, x, n] = sum_E w(E) b_t,x(E) eps_m(E) eps_n(E) against every earlier mode n, once: O(N_E x
terms x reactions x M). Each element's cross section is then sum_t N_k(r) a_t(T(r)) c[t], a dot
over terms. Without separability, each distinct temperature is its own set of curves, and the
collapse grows with the number of temperature zones; with a continuous field, with the elements.

Timed here, at study 10's grid sizes and M3's term counts:
- the collapse, as one matrix product (terms * 4, N_E) @ (N_E, M);
- the per-element sum, with the splines a_t(T) evaluated at each element's temperature;
- a one-group node solve, the cylinder's (study 10's pin: 9 rings, 4 tracks per ring, 4 polar)
  and the slab's (study 10's lattice: 72 cells, S16).

Writes results/cost.json and prints a table.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from ranks import RESULTS  # noqa: E402

from zerog.space import cylinder, slab  # noqa: E402

GRIDS = {"pin": 173_295, "lattice, 6 types": 352_773}  # study 10's nodes
PGD_MODES = (1, 30, 70)  # earlier energy modes M; study 10's pins need 28-68
ELEMENTS = (100, 10_000, 1_000_000)


def best(f, repeat=5, number=1):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(number):
            f()
        times.append((time.perf_counter() - start) / number)
    return min(times)


def collapse_time(n_e, terms, m, rng):
    b = rng.standard_normal((terms * 4, n_e))
    eps = rng.standard_normal((n_e, m))
    w = rng.random(n_e)
    weighted = eps * w[:, None]
    return best(lambda: b @ weighted)


def element_time(elements, terms, m, rng):
    """Splines a_t(T) at each element's temperature and the sum over terms, (elements, 4 M)."""
    t = np.sqrt(np.linspace(300.0, 1500.0, 25))
    spline = CubicSpline(t, rng.standard_normal((25, terms)), axis=0)
    temps = np.sqrt(rng.uniform(300.0, 1500.0, elements))
    density = rng.random((elements, terms))
    c = rng.standard_normal((terms, 4 * m))
    return best(lambda: (density * spline(temps)) @ c, repeat=3)


def cylinder_time():
    radii = 0.41 * np.sqrt(np.arange(1, 6) / 5.0)
    radii = np.concatenate([radii, [0.475], 0.475 + (0.71088 - 0.475) * np.arange(1, 4) / 3.0])
    seg_ring, seg_len, start, weight, mu, wmu, area = cylinder.tracks(radii, 4, 4)
    n = radii.shape[0]
    sigma = np.array([0.6] * 5 + [0.3] + [1.2] * 3)
    own = 0.9 * sigma
    s0 = np.ones(n)
    psi = np.zeros((mu.shape[0], seg_ring.shape[0]))
    phi = np.zeros(n)

    def run():
        cylinder.node_solve(
            sigma, own, s0, seg_ring, seg_len, start, weight, mu, wmu, area,
            cylinder.WHITE, np.zeros(n), psi, phi,
        )  # fmt: skip

    run()  # compile
    return best(run, number=200)


def slab_time():
    n = 72
    rng = np.random.default_rng(1)
    sigma = rng.uniform(0.3, 1.2, n)
    own = 0.9 * sigma
    s0 = np.ones(n)
    dx = np.full(n, 1.26 / 12)
    mu, w = slab.quadrature(16)
    p_table = slab.legendre_table(mu, 0)
    psi = np.zeros((2 * mu.shape[0], n))
    moments = np.zeros((1, n))
    empty = np.zeros((0, n))

    def run():
        slab.node_solve(
            sigma, own, s0, empty, dx, mu, w, p_table, slab.REFLECTIVE, slab.REFLECTIVE,
            np.zeros(n), psi, moments,
        )  # fmt: skip

    run()
    return best(run, number=200)


def main():
    rng = np.random.default_rng(0)
    groups = json.loads((RESULTS / "terms.json").read_text())["groups"]
    counts = {
        "UO2 pin": groups["UO2 pin"]["modes_0.001"],
        "PWR lattice": groups["PWR lattice, all four fuels"]["modes_0.001"],
        "SFR core": groups["SFR core"]["modes_0.001"],
    }
    out = {
        "node": {"cylinder": cylinder_time(), "slab": slab_time()},
        "collapse": [],
        "element": [],
    }
    print(f"node solves: cylinder {out['node']['cylinder'] * 1e6:.1f} us, ")
    print(f"             slab {out['node']['slab'] * 1e6:.1f} us")
    for grid, n_e in GRIDS.items():
        for case, c in counts.items():
            terms = c["bases"] + c["modes"]
            for m in PGD_MODES:
                s = collapse_time(n_e, terms, m, rng)
                out["collapse"].append(
                    {"grid": grid, "nodes": n_e, "case": case, "terms": terms, "M": m, "s": s}
                )
                print(
                    f"collapse {grid:17s} {case:12s} terms {terms:3d} M {m:3d}: {s * 1e3:8.2f} ms"
                )
    terms = counts["PWR lattice"]["bases"] + counts["PWR lattice"]["modes"]
    for elements in ELEMENTS:
        for m in (1, 30):
            s = element_time(elements, terms, m, rng)
            out["element"].append({"elements": elements, "terms": terms, "M": m, "s": s})
            print(f"elements {elements:9d} terms {terms:3d} M {m:3d}: {s * 1e3:9.2f} ms")
    (RESULTS / "cost.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
