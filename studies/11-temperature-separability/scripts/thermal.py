"""M5: the thermal kernels' modes over temperature.

    pixi run python -u thermal.py [--workers 8] [--only u238-fuel]

Below its thermal top a term's emission is sigma_s(E, T) P(E -> E', T), and the kernel P itself
depends on T: free gas through kT, S(alpha, beta) through its tables. M2 separated sigma_s; here
the emission matrix M[j, i] = sigma_j R[j, i] is separated, where R is the term's thermal rows
on the coarse hats (zerog.energy.thermal.thermal_transfer, per neutron) and sigma_j the hat's
average emission cross section.

- Cases: H in H2O (S(alpha, beta) below 10 eV and free gas above) at the table's 500-650 K, O16
  in water at 500-650 K, Zr90 at 550-750 K, and O16, U235 and U238 in fuel at 300-1500 K, free
  gas. The SFR's 50 eV floor is above every thermal top.
- Each case's free gas top is fixed at its threshold times kT at the range's top, so the matrix
  has one shape over the range. OpenMC moves the top with T. Below it the change is target at
  rest against free gas at 400 kT, which is small.
- H in H2O's 524, 574 and 624 K tables have no H1 library temperature. H1's elastic cross section
  there, which only enters above 10 eV, is interpolated linearly between its 10 K neighbours.
- The hats are thermal_coarse's for the range's lowest temperature, the narrowest kernel, with
  du at least DU_MIN.
- Training and held-out temperatures are M2's: every other one plus the top.
- The differences from the reference are weighted by the incoming rate phi_j du_j, with phi the
  0D UO2 PWR spectrum (spectra.py). The SVD and the coefficients' splines in sqrt(T) are as in
  zerog.data.separable.
- The gate is the fewest modes (staying so for every larger count) with every held-out transfer
  rate within the tolerance. The rates are summed over incoming and outgoing decade bands:
  sum_j in a, i in b of phi_j du_j M[j, i], for blocks carrying at least BAND_SHARE of the total.
  The whole emission rate and the upscatter share (outgoing hat above incoming) are checked too.

Writes results/thermal.json.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from make_library import OUT  # noqa: E402
from ranks import BAND_EDGES, BAND_SHARE, RESULTS, labels_in  # noqa: E402

from zerog.data.neutron import MT_ELASTIC, read_reactions  # noqa: E402
from zerog.data.thermal import read_thermal  # noqa: E402
from zerog.energy.mix import LIBRARY_BOTTOM  # noqa: E402
from zerog.energy.terms import _awr  # noqa: E402
from zerog.energy.thermal import (  # noqa: E402
    FREE_GAS_THRESHOLD,
    LIGHT_FREE_GAS_THRESHOLD,
    ThermalTerm,
    emission_curve,
    sab_table,
    thermal_coarse,
    thermal_transfer,
)

TOLERANCES = (1e-2, 1e-3)
DU_MIN = 2.0e-3
SAB = "c_H_in_H2O"
SAB_LABELS = ["500K", "524K", "550K", "574K", "600K", "624K", "650K"]
# name: (nuclide, S(alpha, beta) or None, lowest K, highest K, reference K)
CASES = {
    "h-in-h2o": ("H1", SAB, 500.0, 650.0, 600.0),
    "o16-water": ("O16", None, 500.0, 650.0, 600.0),
    "zr90-clad": ("Zr90", None, 550.0, 750.0, 650.0),
    "o16-fuel": ("O16", None, 300.0, 1500.0, 900.0),
    "u235-fuel": ("U235", None, 300.0, 1500.0, 900.0),
    "u238-fuel": ("U238", None, 300.0, 1500.0, 900.0),
}


def elastic_at(name, kelvin):
    """name's elastic cross section at kelvin, linear in T between its two nearest library
    temperatures (exact at a library temperature): (energy, xs), descending."""
    labels, values = labels_in(name, kelvin - 30.0, kelvin + 30.0)
    order = np.argsort(np.abs(values - kelvin))
    if abs(values[order[0]] - kelvin) < 0.5:
        d = read_reactions(name, labels[order[0]])
        return d.energy, d.xs[list(d.mt).index(MT_ELASTIC)]
    lo, hi = sorted(order[:2], key=lambda i: values[i])
    a, b = read_reactions(name, labels[lo]), read_reactions(name, labels[hi])
    energy = np.unique(np.concatenate([a.energy, b.energy]))[::-1]
    xa = np.interp(energy[::-1], a.energy[::-1], a.xs[list(a.mt).index(MT_ELASTIC)][::-1])[::-1]
    xb = np.interp(energy[::-1], b.energy[::-1], b.xs[list(b.mt).index(MT_ELASTIC)][::-1])[::-1]
    f = (kelvin - values[lo]) / (values[hi] - values[lo])
    return energy, (1.0 - f) * xa + f * xb


def temperatures(case):
    name, sab, lowest, highest, _ = CASES[case]
    if sab is not None:
        kts = [read_thermal(sab, label).kT for label in SAB_LABELS]
        return SAB_LABELS, np.array(kts) / 8.617333262e-5
    return labels_in(name, lowest, highest)


def term_at(case, label, kelvin, top):
    name, sab, *_ = CASES[case]
    a = _awr(name)
    if sab is None:
        d = read_reactions(name, label)
        kT = 8.617333262e-5 * kelvin
        return ThermalTerm(a, kT, top, d.energy, d.xs[list(d.mt).index(MT_ELASTIC)])
    table = read_thermal(sab, label)
    energy, elastic = elastic_at(name, kelvin)
    return ThermalTerm(
        awr=a,
        kT=table.kT,
        free_top=top,
        curve_energy=energy,
        elastic=elastic,
        sab_top=table.energy_max,
        sab=sab_table(table),
        sab_energy=table.energy,
        sab_xs=table.xs,
    )


def hat_sigma(term, coarse, points=8):
    """Each hat's average emission cross section, weighted by the hat in lethargy."""
    s, w = np.polynomial.legendre.leggauss(points)
    s, w = 0.5 * (s + 1.0), 0.5 * w
    u = np.log(coarse[0] / coarse)
    out = np.zeros(coarse.shape[0])
    norm = np.zeros(coarse.shape[0])
    for k in range(coarse.shape[0] - 1):
        x = u[k] + (u[k + 1] - u[k]) * s
        sigma = emission_curve(term, coarse[0] * np.exp(-x))
        width = (u[k + 1] - u[k]) * w
        rise = s  # hat k + 1 rises over interval k, hat k falls
        out[k] += (width * (1.0 - rise) * sigma).sum()
        norm[k] += (width * (1.0 - rise)).sum()
        out[k + 1] += (width * rise * sigma).sum()
        norm[k + 1] += (width * rise).sum()
    return np.divide(out, norm, out=np.zeros_like(out), where=norm > 0.0)


def matrix(job):
    case, label, kelvin, coarse, top = job
    term = term_at(case, label, kelvin, top)
    rows, _ = thermal_transfer(term, coarse, workers=1)
    return label, hat_sigma(term, coarse)[:, None] * rows.dense()


def spectrum_on(coarse):
    stored = np.load(RESULTS / "spectra.npz")
    e, f = stored["pwr-uo2/energy"], stored["pwr-uo2/flux"]
    phi = np.interp(coarse[::-1], e[::-1], f[::-1] / f.max(), left=0.0, right=0.0)[::-1]
    u = np.log(coarse[0] / coarse)
    du = np.zeros_like(u)
    du[:-1] += 0.5 * np.diff(u)
    du[1:] += 0.5 * np.diff(u)
    return phi * du


def rates(weight, coarse, matrices):
    """Transfer rates over band blocks, the whole emission and the upscatter, (T, blocks + 2)."""
    band = np.searchsorted(-BAND_EDGES, -coarse, side="right") - 1
    used = np.unique(band)
    y = weight[None, :, None] * matrices  # (T, j, i)
    blocks = [y[:, band == a][:, :, band == b].sum(axis=(1, 2)) for a in used for b in used]
    whole = y.sum(axis=(1, 2))
    # Hats descend in energy, so column i < row j is an outgoing hat above the incoming one.
    up = np.tril(np.ones(matrices.shape[1:], dtype=bool), -1)
    upscatter = (y * up[None]).sum(axis=(1, 2))
    return np.column_stack([*blocks, whole, upscatter])


def one(case, workers):
    name, _, _, _, reference = CASES[case]
    start = time.perf_counter()
    labels, values = temperatures(case)
    a = _awr(name)
    threshold = LIGHT_FREE_GAS_THRESHOLD if a <= 1.0 else FREE_GAS_THRESHOLD
    top = threshold * 8.617333262e-5 * values.max()
    coarse = thermal_coarse(
        np.array([top, LIBRARY_BOTTOM]), top, 8.617333262e-5 * values.min(), a, DU_MIN
    )
    jobs = [(case, lab, v, coarse, top) for lab, v in zip(labels, values, strict=True)]
    with ProcessPoolExecutor(workers) as pool:
        done = dict(pool.map(matrix, jobs))
    m = np.array([done[lab] for lab in labels])  # (T, j, i)
    n = len(labels)
    train = np.unique(np.append(np.arange(0, n, 2), n - 1))
    test = np.setdiff1d(np.arange(n), train)
    ref = int(train[np.abs(values[train] - reference).argmin()])
    weight = spectrum_on(coarse)
    d = (m[train] - m[ref][None]) * weight[None, :, None]
    u, s, vt = np.linalg.svd(d.reshape(len(train), -1), full_matrices=False)
    keep = s > s[0] * 1e-14 if s[0] > 0.0 else np.zeros_like(s, dtype=bool)
    u, s, vt = u[:, keep], s[keep], vt[keep]
    spline = CubicSpline(np.sqrt(values[train]), u * s, axis=0)
    a_test = spline(np.sqrt(values[test]))  # (test, modes)
    exact = rates(weight, coarse, m[test])
    base = rates(weight, coarse, m[ref][None])[0]
    # Each mode's rates, unweighted back to M: vt rows are weight * dM.
    with np.errstate(divide="ignore", invalid="ignore"):
        modes = vt.reshape(-1, *m.shape[1:]) / weight[None, :, None]
    modes[~np.isfinite(modes)] = 0.0
    per_mode = rates(weight, coarse, modes)  # (modes, blocks + 2)
    total = base[-2]
    significant = np.abs(base) >= BAND_SHARE * abs(total)
    significant[-2:] = np.abs(base[-2:]) > 0.0
    path = []
    for r in range(s.shape[0] + 1):
        approx = base[None] + a_test[:, :r] @ per_mode[:r]
        err = np.where(significant[None], np.abs(approx / np.where(exact != 0, exact, 1) - 1), 0)
        path.append(float(err.max()))
    path = np.array(path)
    row = {
        "case": case,
        "hats": int(coarse.shape[0]),
        "top": float(top),
        "temperatures": values.round(1).tolist(),
        "train": train.tolist(),
        "reference": float(values[ref]),
        "singular": (s / s[0]).tolist(),
        "worst": path.tolist(),
        "doppler": float(
            np.max(np.where(significant[None], np.abs(exact / base[None] - 1.0), 0.0))
        ),
        "upscatter_share": float(base[-1] / base[-2]),
        "seconds": time.perf_counter() - start,
    }
    for tol in TOLERANCES:
        bad = np.nonzero(path > tol)[0]
        row[f"modes_{tol:g}"] = (
            0 if bad.size == 0 else (None if bad[-1] == path.shape[0] - 1 else int(bad[-1]) + 1)
        )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    os.environ["OPENMC_CROSS_SECTIONS"] = str(OUT / "cross_sections.xml")
    rows = []
    for case in CASES:
        if args.only and case not in args.only:
            continue
        r = one(case, args.workers)
        rows.append(r)
        print(
            f"{case:10s} hats {r['hats']:5d} top {r['top']:8.1f} eV  T {len(r['temperatures'])}"
            f"  change {r['doppler']:.2e}  up {r['upscatter_share']:.3f}"
            f"  modes 1% {r['modes_0.01']}  0.1% {r['modes_0.001']}"
            f"  worst {[f'{x:.1e}' for x in r['worst'][:6]]}  {r['seconds']:.0f} s",
            flush=True,
        )
    path = RESULTS / ("thermal.json" if not args.only else "thermal-only.json")
    path.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
