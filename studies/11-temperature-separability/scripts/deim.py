"""M4: POD and DEIM of macroscopic cross sections over temperature, against M3's per-nuclide terms.

    pixi run python -u deim.py

For each composition (study 10's four PWR fuels, 300-1500 K; the homogenized SFR core with its
fuel nuclides at 600-2000 K and its sodium and steel at their reference temperature, above 50
eV), the macroscopic total, elastic, capture and fission are built on the union of every
nuclide's grids, at every library temperature. Training and held-out temperatures are M2's;
held-out ones stand for any ring of a temperature profile, such as a 10-ring pin from 1400 to
650 K.

The macroscopic curves are separated about the reference temperature as in M2 (weighted SVD,
lethargy weights, each reaction scaled by its own norm), and the held-out curves are rebuilt
from r modes with coefficients from:
- splines in sqrt(T) of the training coefficients (M2's form, applied to the material);
- weighted projection of the exact held-out curves (the best r modes can do: a lower bound);
- DEIM: r interpolation points in (reaction, energy), chosen greedily from the modes, at which
  the exact curves are evaluated.
The joint basis does the same over the four PWR fuels' training snapshots together.

Counts are gated as in M3: the fewest modes (staying so for every larger count) with every
held-out macroscopic rate within the tolerance, for the material's spectrum and narrow-resonance
flux, in every decade band carrying at least BAND_SHARE of the rate. Writes results/deim.json.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "10-rank-ladder" / "scripts"))
from make_library import OUT  # noqa: E402
from ranks import BAND_SHARE, RANGES, RESULTS, labels_in, load  # noqa: E402
from terms import MATERIALS, bands, reference_label  # noqa: E402

from zerog.analysis.rank import lethargy_weights  # noqa: E402
from zerog.data.neutron import read_reactions  # noqa: E402
from zerog.data.separable import rate_error_path, temperature_modes  # noqa: E402

TOLERANCES = (1e-2, 1e-3)
MAX_MODES = 30
PWR = ["uo2", "mox", "gd", "burned"]


def own_curves(job):
    name, range_name = job
    _, lowest, highest, _, _, floor = RANGES[range_name]
    labels, values = labels_in(name, lowest, highest)
    energy, curves = load(name, labels, floor)
    return name, energy, curves, values


def fixed_curve(job):
    """A nuclide held at its reference temperature: (name, energy, (4, E))."""
    from zerog.data.grid import major_curves

    name, range_name, floor = job
    d = read_reactions(name, reference_label(name, range_name))
    keep = d.energy >= floor
    return name, d.energy[keep], major_curves(d)[:, keep]


def on(grid, energy, curves):
    """curves (..., E_own) on grid, descending."""
    flat = curves.reshape(-1, energy.shape[0])
    out = np.empty((flat.shape[0], grid.shape[0]))
    for i, c in enumerate(flat):
        out[i] = np.interp(grid[::-1], energy[::-1], c[::-1])[::-1]
    return out.reshape(*curves.shape[:-1], grid.shape[0])


def macroscopic(materials, workers):
    """{material: (T, 4, E)} on one union grid, the grid, and the temperatures."""
    varying, fixed = {}, {}
    for m in materials:
        densities, _, range_of, _ = MATERIALS[m]
        for n in densities:
            r = range_of(n)
            if r in ("pwr-fuel", "sfr-fuel"):
                varying[n] = r
            else:
                fixed[n] = r
    with ProcessPoolExecutor(workers) as pool:
        own = list(pool.map(own_curves, varying.items()))
        held = list(pool.map(fixed_curve, [(n, r, RANGES[r][5]) for n, r in fixed.items()]))
    values = own[0][3]
    if any(not np.allclose(o[3], values) for o in own):
        raise ValueError("the varying nuclides must share their library temperatures")
    floor = max(RANGES[r][5] for r in varying.values())
    grid = np.unique(np.concatenate([o[1] for o in own] + [h[1] for h in held]))[::-1]
    grid = grid[grid >= floor]
    out = {m: np.zeros((values.shape[0], 4, grid.shape[0])) for m in materials}
    for name, energy, curves, _ in own:
        c = on(grid, energy, curves)
        for m in materials:
            n = MATERIALS[m][0].get(name, 0.0)
            if n:
                out[m] += n * c
        del c
    for name, energy, curve in held:
        c = on(grid, energy, curve)
        for m in materials:
            n = MATERIALS[m][0].get(name, 0.0)
            if n:
                out[m] += n * c[None]
    return out, grid, values


def material_fluxes(material, grid, curves, ref):
    _, spectrum, _, escape = MATERIALS[material]
    stored = np.load(RESULTS / "spectra.npz")
    e, f = stored[f"{spectrum}/energy"], stored[f"{spectrum}/flux"]
    phi = np.interp(grid[::-1], e[::-1], f[::-1] / f.max(), left=0.0, right=0.0)[::-1]
    if escape is None:
        return phi[None]
    return np.stack([phi, phi * escape / (curves[ref, 0] + escape)])


def scaling(base, energy):
    """M2's root weights, (4, E): sqrt(lethargy weight) / each reaction's norm at T_ref."""
    w = lethargy_weights(energy)
    norms = np.sqrt((base**2 * w).sum(axis=1))
    norms[norms == 0.0] = 1.0
    return np.sqrt(w)[None] / norms[:, None]


def deim_points(vt):
    """DEIM's greedy interpolation indices for the rows of vt (modes, N)."""
    points = [int(np.abs(vt[0]).argmax())]
    for r in range(1, vt.shape[0]):
        u = vt[:r][:, points]  # (r, r): u[i, j] = vt[i, p_j]
        c = np.linalg.solve(u.T, vt[r, points])
        residual = vt[r] - c @ vt[:r]
        points.append(int(np.abs(residual).argmax()))
    return np.array(points)


def gated(path, include, tolerance):
    """Fewest modes with the worst |error| within tolerance for every larger count, from a
    path (modes + 1, pieces, T, 4) of relative errors; None if none."""
    worst = (np.abs(path) * include[None]).reshape(path.shape[0], -1).max(axis=1)
    bad = np.nonzero(worst > tolerance)[0]
    if bad.size == 0:
        return 0, worst
    if bad[-1] == worst.shape[0] - 1:
        return None, worst
    return int(bad[-1]) + 1, worst


class Case:
    """One composition's held-out problem: exact rates, bands and the per-mode rate pieces."""

    def __init__(self, material, grid, curves, values):
        reference = RANGES["sfr-fuel" if material == "sfr-core" else "pwr-fuel"][3]
        n = len(values)
        self.train = np.unique(np.append(np.arange(0, n, 2), n - 1))
        self.test = np.setdiff1d(np.arange(n), self.train)
        self.ref = int(self.train[np.abs(values[self.train] - reference).argmin()])
        self.values = values
        self.base = curves[self.ref]
        self.root = scaling(self.base, grid)
        self.wu = lethargy_weights(grid)
        flux = material_fluxes(material, grid, curves, self.ref)
        self.pieces, per = bands(grid, flux)
        self.phi = self.pieces * self.wu[None]
        held = curves[self.test]
        self.exact = np.einsum("pe,tre->ptr", self.phi, held)
        whole = np.repeat(np.einsum("se,re->sr", flux * self.wu[None], self.base), per, axis=0)
        piece_base = np.einsum("pe,re->pr", self.phi, self.base)
        self.include = np.broadcast_to(
            ((np.abs(piece_base) >= BAND_SHARE * np.abs(whole)) & (whole != 0.0))[:, None, :],
            self.exact.shape,
        )
        self.base_rate = piece_base
        self.held_scaled = ((held - self.base[None]) * self.root[None]).reshape(len(self.test), -1)

    def path(self, vt, coefficients):
        """Relative rate errors for 0 .. r modes, coefficients(r) -> (r, T)."""
        modes = vt.reshape(vt.shape[0], 4, -1) / self.root[None]
        modes[~np.isfinite(modes)] = 0.0
        per_mode = np.einsum("pe,mre->mpr", self.phi, modes)
        out = []
        for r in range(vt.shape[0] + 1):
            a = coefficients(r)
            approx = self.base_rate[:, None, :] + np.einsum("mpr,mt->ptr", per_mode[:r], a)
            with np.errstate(divide="ignore", invalid="ignore"):
                out.append(np.where(self.exact != 0.0, approx / self.exact - 1.0, 0.0))
        return np.array(out)

    def projection(self, vt):
        a = vt @ self.held_scaled.T  # (modes, T), rows of vt orthonormal
        return self.path(vt, lambda r: a[:r])

    def deim(self, vt):
        points = deim_points(vt)
        values = self.held_scaled[:, points]  # (T, modes)

        def coefficients(r):
            if r == 0:
                return np.zeros((0, values.shape[0]))
            return np.linalg.solve(vt[:r][:, points[:r]].T, values[:, :r].T)

        return self.path(vt, coefficients)


def counts(case, path, out, key):
    for tol in TOLERANCES:
        n, _ = gated(path, case.include, tol)
        out[f"{key}_{tol:g}"] = n
    out[f"{key}_worst"] = gated(path, case.include, 0.0)[1].tolist()


def run(materials, joint):
    start = time.perf_counter()
    curves, grid, values = macroscopic(materials, workers=8)
    print(f"{'+'.join(materials)}: {grid.shape[0]} nodes, {len(values)} temperatures, "
          f"{time.perf_counter() - start:.0f} s", flush=True)  # fmt: skip
    cases = {m: Case(m, grid, curves[m], values) for m in materials}
    results = {}
    blocks = []
    for m, case in cases.items():
        c = curves[m]
        modes = temperature_modes(
            c[case.train], grid, values[case.train], int(np.nonzero(case.train == case.ref)[0][0]),
            max_modes=MAX_MODES,
        )  # fmt: skip
        out = {
            "nodes": int(grid.shape[0]),
            "singular": (modes.singular / modes.singular[0]).tolist(),
        }
        spline = rate_error_path(modes, c[case.test], values[case.test], case.pieces)
        counts(case, spline, out, "spline")
        vt = (modes.delta * case.root[None]).reshape(modes.n_modes, -1)
        counts(case, case.projection(vt), out, "projection")
        counts(case, case.deim(vt), out, "deim")
        results[m] = out
        if joint:
            blocks.append(((c[case.train] - case.base[None]) * case.root[None]).reshape(
                len(case.train), -1))  # fmt: skip
        print(f"  {m}: spline {out['spline_0.001']}, projection {out['projection_0.001']}, "
              f"deim {out['deim_0.001']} (0.1%)", flush=True)  # fmt: skip
    del curves
    if joint:
        d = np.vstack(blocks)
        del blocks
        gram = d @ d.T
        s2, v = np.linalg.eigh(gram)
        order = np.argsort(s2)[::-1][:MAX_MODES]
        s = np.sqrt(np.clip(s2[order], 0.0, None))
        vt = (v[:, order].T @ d) / s[:, None]
        del d
        joint_out = {"singular": (s / s[0]).tolist()}
        for m, case in cases.items():
            out = {}
            counts(case, case.projection(vt), out, "projection")
            counts(case, case.deim(vt), out, "deim")
            joint_out[m] = out
            print(f"  joint, {m}: projection {out['projection_0.001']}, "
                  f"deim {out['deim_0.001']} (0.1%)", flush=True)  # fmt: skip
        results["joint"] = joint_out
    return results


def main():
    os.environ["OPENMC_CROSS_SECTIONS"] = str(OUT / "cross_sections.xml")
    out = {}
    out.update(run(PWR, joint=True))
    out.update(run(["sfr-core"], joint=False))
    terms = json.loads((RESULTS / "terms.json").read_text())["materials"]
    out["m3"] = {
        m: {
            "bases": len(terms[m]["nuclides"]),
            "modes_0.01": sum(terms[m]["modes_0.01"]),
            "modes_0.001": sum(terms[m]["modes_0.001"]),
        }
        for m in [*PWR, "sfr-core"]
    }
    (RESULTS / "deim.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["m3"]))


if __name__ == "__main__":
    main()
