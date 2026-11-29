"""Temperature-separable terms for build_problem (Phase 3, study 11's M6).

A separable nuclide enters a problem as one base term at its reference label plus pseudo-terms,
built so that every truncation conserves neutrons:

- curve modes r = 1 .. modes ("m"): the elastic and capture of zerog.data.separable's mode r on
  the problem's grid, with the nuclide's alpha and angle tables and no inelastic rows. The total
  is their sum with the fission mode's: the other reactions (inelastic, (n, 2n)) do not depend on
  temperature and stay with the base term, which emits them. Elastic is kept above the free gas
  top only, as apply_thermal keeps the base term's at-rest part. Fission production is the base
  term's times d sigma_f,r / sigma_f,ref, so nu and the spectra are the nuclide's own.
- below the free gas top, each curve mode's elastic change is emitted ("e") through the base
  term's own thermal rows per neutron R_ref, with the curve mode's density: removal and emission
  share one coefficient, as the full path's do.
- kernel modes r = 1 .. thermal_modes ("t") carry what the per-neutron rows themselves change:
  hat j's free gas emission is H_j(T) R_j(T), with H_j the hat-integrated emission cross section
  and R_j the rows per neutron (what lands off the grid is one more column), so
      H(T) R(T) - H_ref R_ref = [H(T) - H_ref] R_ref + H(T) [R(T) - R_ref].
  The first part is the curve modes' ("e"). The second is emitted from the base term's thermal
  emission curve through rows D(T) = (H(T) / H_ref) [R(T) - R_ref], separated over the training
  labels with each hat weighted by H_ref. Every row of R sums to one with its lost column, so
  every row of D, and of each mode, sums to zero: truncating moves neutrons, never makes them.
  Restricting sigma_ref F rather than sigma_T F onto a hat for this part assumes the two have one
  shape across the hat, which only touches the change in the rows.

In a material at T, the base term's density is N and a mode's N a_r(T), with a_r a cubic spline
in sqrt(T) over the training labels; mode densities can be negative. The free gas top must be
fixed (build_problem's thermal_top), since the modes have one shape over the range. S(alpha,
beta) and probability tables are not separated here.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline

from zerog.data.grid import major_curves
from zerog.data.neutron import read_reactions
from zerog.data.separable import coefficients_at, temperature_modes
from zerog.data.temperature import library_temperatures
from zerog.energy.grid import interpolate
from zerog.energy.inelastic import InelasticKernels, point_spacing
from zerog.energy.terms import TermData, library_kT, thermal_spec
from zerog.energy.thermal import _hat_integrals, emission_curve, thermal_transfer

THERMAL_WORKERS = 4  # forked after the kernels are built, so kept few (mix.build_problem)
FISSION_TOLERANCE = 1e-9  # a fission mode where sigma_f,ref = 0, relative to its largest
SINGULAR_FLOOR = 1e-14


@dataclass(frozen=True)
class SeparableNuclide:
    """How a nuclide separates in temperature: its training labels (ascending in T), the one
    its base term takes, and how many curve and free gas kernel modes to keep."""

    labels: tuple
    reference: str
    modes: int
    thermal_modes: int = 0


def kelvin(name, label):
    """A library label's temperature, in kelvin."""
    labels, values = library_temperatures(name)
    if label not in labels:
        raise ValueError(
            f"{name} has no library label {label}: a separable nuclide is placed at library labels"
        )
    return float(values[list(labels).index(label)])


def temperatures(name, spec):
    """The training labels' temperatures, checked to ascend and to hold the reference."""
    t = np.array([kelvin(name, label) for label in spec.labels])
    if np.any(np.diff(t) <= 0.0):
        raise ValueError(f"{name}'s training labels must ascend in temperature")
    if spec.reference not in spec.labels:
        raise ValueError(f"{name}'s reference {spec.reference} is not a training label")
    return t


def fixed_top_spec(name, label, top, sab=None):
    """thermal_spec with its free gas top at exactly top eV. Passing top / kT as the threshold
    gives (top / kT) * kT, which can miss top by a rounding step."""
    return replace(
        thermal_spec(name, label, sab, threshold=top / library_kT(name, label)), free_top=top
    )


def curve_modes(name, spec, energy):
    """zerog.data.separable.TemperatureModes of the nuclide's total, elastic, capture and fission
    on energy, from its training labels' curves interpolated onto it."""
    t = temperatures(name, spec)
    curves = np.empty((len(spec.labels), 4, energy.shape[0]))
    for i, label in enumerate(spec.labels):
        data = read_reactions(name, label)
        major = major_curves(data)
        for c in range(4):
            curves[i, c] = interpolate(energy, data.energy, major[c])
    return temperature_modes(
        curves, energy, t, spec.labels.index(spec.reference), max_modes=spec.modes
    )


def mode_terms(modes, base, free_top):
    """TermData for each curve mode, beside the base term, and the largest change of the other
    reactions (total less elastic, capture and fission) relative to the base total, which these
    terms leave out. free_top is the base term's free gas top (0 without thermal scattering)."""
    at_rest = np.ones(modes.energy.shape[0]) if free_top <= 0.0 else modes.energy >= free_top
    out = []
    scale = np.abs(modes.base[0]).max()
    other = 0.0
    for r in range(modes.n_modes):
        d = modes.delta[r]
        other = max(other, float(np.abs(d[0] - d[1] - d[2] - d[3]).max() / scale))
        out.append(
            TermData(
                name=base.name,
                temperature=f"{base.temperature}~m{r + 1}",
                alpha=base.alpha,
                total=d[1] + d[2] + d[3],
                elastic=d[1] * at_rest,
                capture=d[2].copy(),
                angle=base.angle,
            )
        )
    return out, other


def thermal_emission(modes, free_top):
    """Each curve mode's elastic change below the free gas top, on the grid."""
    below = modes.energy < free_top
    return [modes.delta[r, 1] * below for r in range(modes.n_modes)]


def fission_factors(modes):
    """Each curve mode's fission production relative to the base term's, on the grid."""
    sigma = modes.base[3]
    out = []
    for r in range(modes.n_modes):
        d = modes.delta[r, 3]
        stray = np.abs(d[sigma <= 0.0]).max(initial=0.0)
        if stray > FISSION_TOLERANCE * max(np.abs(d).max(), np.abs(sigma).max()):
            raise ValueError("a fission mode is nonzero where the reference has no fission")
        out.append(np.divide(d, sigma, out=np.zeros_like(sigma), where=sigma > 0.0))
    return out


def thermal_rows(job):
    """Free gas rows per neutron at one label, as CSR (hats, hats + 1) with the part landing off
    the grid last, and each hat's integral H_j of the emission cross section."""
    name, label, top, energy, coarse = job
    spec = fixed_top_spec(name, label, top)
    rows, lost = thermal_transfer(spec, coarse, point_spacing(coarse), workers=1)
    h = _hat_integrals(SimpleNamespace(coarse=coarse), energy, emission_curve(spec, energy))
    n = coarse.shape[0]
    indptr, indices, data = [0], [], []
    for j in range(n):
        a, b = rows.first[j], rows.last[j]
        cols = np.arange(a, b)
        values = rows.values[rows.starts[j] : rows.starts[j] + b - a]
        if lost[j] != 0.0:
            cols = np.append(cols, n)
            values = np.append(values, lost[j])
        indices.append(cols)
        data.append(values)
        indptr.append(indptr[-1] + cols.shape[0])
    matrix = sp.csr_matrix(
        (np.concatenate(data), np.concatenate(indices), np.array(indptr)), shape=(n, n + 1)
    )
    return matrix, h


@dataclass(frozen=True)
class ThermalModes:
    """Free gas kernel modes: rows D_r (CSR, hats x hats + 1) per mode, emitted from the base
    term's thermal emission curve, and the coefficients at the training temperatures."""

    temperatures: np.ndarray
    coefficients: np.ndarray  # (training T, modes)
    singular: np.ndarray
    rows: list
    curve: np.ndarray

    def at(self, temperature):
        lo, hi = self.temperatures[0], self.temperatures[-1]
        if not lo - 1e-9 <= temperature <= hi + 1e-9:
            raise ValueError(f"temperatures must lie in [{lo}, {hi}] K")
        if not self.rows:
            return np.zeros(0)
        spline = CubicSpline(np.sqrt(self.temperatures), self.coefficients, axis=0)
        return spline(np.sqrt(temperature))


def thermal_modes(name, spec, top, energy, coarse, reference, workers=None):
    """ThermalModes of a free gas nuclide over its training labels, with top its fixed free gas
    top in eV and reference thermal_rows at its reference label."""
    t = temperatures(name, spec)
    ref = spec.labels.index(spec.reference)
    others = [label for label in spec.labels if label != spec.reference]
    jobs = [(name, label, top, energy, coarse) for label in others]
    count = min(len(jobs), workers or THERMAL_WORKERS)
    if count <= 1:
        found = [thermal_rows(j) for j in jobs]
    else:
        with ProcessPoolExecutor(count) as pool:
            found = list(pool.map(thermal_rows, jobs))
    found.insert(ref, reference)
    r_ref, h_ref = reference
    ratio = np.divide(1.0, h_ref, out=np.zeros_like(h_ref), where=h_ref > 0.0)
    diffs = [sp.diags(h * ratio) @ (r - r_ref) for r, h in found]
    # The thin SVD of the weighted differences, on their nonzero columns, without the reference.
    n = coarse.shape[0]
    weight = sp.diags(h_ref)
    pieces = []
    for d in diffs:
        c = (weight @ d).tocoo()
        pieces.append((c.row.astype(np.int64) * (n + 1) + c.col, c.data))
    used = np.unique(np.concatenate([p[0] for p in pieces]))
    dense = np.zeros((len(diffs), used.shape[0]))
    for a, (index, data) in enumerate(pieces):
        np.add.at(dense[a], np.searchsorted(used, index), data)
    train = [a for a in range(len(diffs)) if a != ref]
    u, s, vt = np.linalg.svd(dense[train], full_matrices=False)
    keep = s > s[0] * SINGULAR_FLOOR if s.size and s[0] > 0.0 else np.zeros(s.shape, dtype=bool)
    keep[spec.thermal_modes :] = False
    m = int(keep.sum())
    coefficients = np.zeros((len(diffs), m))
    coefficients[train] = u[:, :m] * s[:m]
    inverse = sp.diags(ratio)
    row_of, col_of = used // (n + 1), used % (n + 1)
    rows = []
    for r in range(m):
        mode = sp.csr_matrix((vt[r], (row_of, col_of)), shape=(n, n + 1))
        rows.append((inverse @ mode).tocsr())
    return ThermalModes(
        temperatures=t,
        coefficients=coefficients,
        singular=s[:m],
        rows=rows,
        curve=emission_curve(fixed_top_spec(name, spec.reference, top), energy),
    )


def append_kernels(kernels, entries):
    """kernels with one more term per entry (emission curve (E), CSR rows (hats, hats + 1)), the
    last column being the part landing off the grid."""
    n_terms, n = kernels.first.shape
    k = len(entries)
    emission = np.vstack([kernels.emission, *[e[None] for e, _ in entries]])
    starts = np.vstack([kernels.starts, np.zeros((k, n), dtype=np.int64)])
    first = np.vstack([kernels.first, np.zeros((k, n), dtype=np.int64)])
    last = np.vstack([kernels.last, np.zeros((k, n), dtype=np.int64)])
    lost = np.vstack([kernels.lost, np.zeros((k, n))])
    values = [kernels.values]
    offset = kernels.values.shape[0]
    for i, (_, rows) in enumerate(entries):
        t = n_terms + i
        lost[t] = rows[:, n].toarray().ravel()
        body = rows[:, :n].tocsr()
        body.sort_indices()
        for j in range(n):
            cols = body.indices[body.indptr[j] : body.indptr[j + 1]]
            starts[t, j] = offset
            if cols.shape[0] == 0:
                continue
            a, b = int(cols[0]), int(cols[-1]) + 1
            piece = np.zeros(b - a)
            piece[cols - a] = body.data[body.indptr[j] : body.indptr[j + 1]]
            first[t, j], last[t, j] = a, b
            values.append(piece)
            offset += piece.shape[0]
    return InelasticKernels(
        coarse=kernels.coarse,
        coarse_index=kernels.coarse_index,
        hat=kernels.hat,
        emission=emission,
        starts=starts,
        first=first,
        last=last,
        values=np.concatenate(values),
        lost=lost,
    )


def coefficients(modes, temperature):
    """Curve modes' a_r at one temperature."""
    if modes.n_modes == 0:
        return np.zeros(0)
    return coefficients_at(modes, temperature)[:, 0]
