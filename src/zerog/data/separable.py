"""Temperature-separable cross sections: sigma(E, T) ~ sigma(E, T_ref) + sum_r a_r(T) db_r(E).

Phase 3 (decision 016). Reactions are stacked, so one mode carries the total, elastic, capture
and fission corrections together, with one coefficient a_r(T); a mode is then one pseudo-term in
the energy subproblem, whose density in a cell at T is N a_r(T). The separation is the best
rank-r truncation of the differences from the reference temperature in a weighted norm,

    ||d||^2 = sum_x sum_E w_x(E) d_x(E)^2,   w_x = wu(E) phi(E) / R_x^2,

with wu lethargy weights, phi a weighting flux per unit lethargy (one, by default) and R_x the
reaction's weighted norm at the reference temperature, so each reaction's relative error counts
alike. Where phi is zero the modes carry no correction, so reconstruct returns the reference
curve there: a flux with zeros fits only problems whose flux is zero there too.

a_r(T) between the training temperatures is a cubic spline in sqrt(T), since a Doppler width
grows as sqrt(T).

Energy arrays run high to low. Curves are barns; temperatures kelvin.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from zerog.analysis.rank import lethargy_weights


@dataclass(frozen=True)
class TemperatureModes:
    """Modes of one nuclide's curves over temperature, on one energy grid."""

    energy: np.ndarray  # (E), descending
    temperatures: np.ndarray  # (T) training temperatures, ascending, kelvin
    reference: int  # index of T_ref in temperatures
    base: np.ndarray  # (reactions, E): the curves at T_ref
    delta: np.ndarray  # (modes, reactions, E): db_r
    coefficients: np.ndarray  # (modes, T): a_r at the training temperatures
    singular: np.ndarray  # (modes) weighted singular values, descending

    @property
    def n_modes(self):
        return self.delta.shape[0]


def temperature_modes(curves, energy, temperatures, reference, flux=None, max_modes=None):
    """Separate curves (T, reactions, E), sampled at ascending temperatures, about one of them.

    flux, (E) per unit lethargy, weights the norm (module note); None weights by lethargy alone.
    Returns every mode with a nonzero singular value, up to max_modes.
    """
    curves = np.asarray(curves, dtype=float)
    n_t, n_r, n_e = curves.shape
    if energy.shape[0] != n_e or np.any(np.diff(energy) >= 0.0):
        raise ValueError("energy must be descending and match the curves")
    if np.any(np.diff(temperatures) <= 0.0):
        raise ValueError("temperatures must ascend")
    base = curves[reference]
    if flux is not None:
        flux = np.asarray(flux, dtype=float)
        if flux.shape != energy.shape or not np.all(np.isfinite(flux)) or np.any(flux < 0.0):
            raise ValueError("flux must be finite, non-negative and match the energy grid")
    weight = lethargy_weights(energy) * (1.0 if flux is None else flux)
    norms = np.sqrt((base**2 * weight).sum(axis=1))
    norms[norms == 0.0] = 1.0  # a reaction absent at T_ref (zero fission) keeps unit scale
    root = np.sqrt(weight)[None, :] / norms[:, None]  # (reactions, E)

    d = (curves - base[None]) * root[None]
    u, s, vt = np.linalg.svd(d.reshape(n_t, n_r * n_e), full_matrices=False)
    keep = s > s[0] * 1e-14 if s.size and s[0] > 0.0 else np.zeros(s.shape, dtype=bool)
    if max_modes is not None:
        keep[max_modes:] = False
    m = int(keep.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = vt[:m].reshape(m, n_r, n_e) / root[None]
    delta[~np.isfinite(delta)] = 0.0  # zero-weight nodes carry no information
    return TemperatureModes(
        energy=energy,
        temperatures=np.asarray(temperatures, dtype=float),
        reference=reference,
        base=base.copy(),
        delta=delta,
        coefficients=(u[:, :m] * s[:m]).T.copy(),
        singular=s[:m].copy(),
    )


def coefficients_at(modes, temperature, n_modes=None):
    """a_r at temperatures (scalar or array) by cubic splines in sqrt(T), as (modes, T).

    Outside the training range it raises ValueError; the splines would extrapolate.
    """
    t = np.atleast_1d(np.asarray(temperature, dtype=float))
    lo, hi = modes.temperatures[0], modes.temperatures[-1]
    if np.any(t < lo - 1e-9) or np.any(t > hi + 1e-9):
        raise ValueError(f"temperatures must lie in [{lo}, {hi}] K")
    m = modes.n_modes if n_modes is None else n_modes
    if not 0 <= m <= modes.n_modes:
        raise ValueError(f"n_modes must lie in [0, {modes.n_modes}], not {m}")
    if m == 0:
        return np.zeros((0, t.shape[0]))
    spline = CubicSpline(np.sqrt(modes.temperatures), modes.coefficients[:m], axis=1)
    return spline(np.sqrt(t))


def reconstruct(modes, temperature, n_modes=None):
    """The curves at temperatures from the first n_modes modes, as (T, reactions, E)."""
    a = coefficients_at(modes, temperature, n_modes)
    m = a.shape[0]
    return modes.base[None] + np.einsum("mt,mre->tre", a, modes.delta[:m])


def rate_error_path(modes, curves, temperatures, flux):
    """Relative rate errors for 0 .. n_modes modes, as (modes + 1, spectra, T, reactions).

    Rates are linear in the modes, and the splines act row by row, so the first m modes' rate is
    the base rate plus a cumulative sum of each mode's own, computed once.
    """
    wu = lethargy_weights(modes.energy)
    phi = np.atleast_2d(flux) * wu[None]  # (spectra, E)
    exact = np.einsum("se,tre->str", phi, curves)
    base = np.einsum("se,re->sr", phi, modes.base)  # (spectra, reactions)
    per_mode = np.einsum("se,mre->msr", phi, modes.delta)  # (modes, spectra, reactions)
    a = coefficients_at(modes, temperatures)  # (modes, T)
    steps = per_mode[:, :, None, :] * a[:, None, :, None]  # (modes, spectra, T, reactions)
    approx = base[None, :, None, :] + np.concatenate(
        [np.zeros((1, *steps.shape[1:])), np.cumsum(steps, axis=0)]
    )
    out = np.zeros_like(approx)
    nonzero = np.broadcast_to(exact != 0.0, approx.shape)
    diff = approx - exact[None]
    out[nonzero] = diff[nonzero] / np.broadcast_to(exact[None], approx.shape)[nonzero]
    return out


def rate_errors(modes, curves, temperatures, flux, n_modes):
    """Relative errors of the rates sum_E wu(E) phi(E) sigma_x(E, T) from n_modes modes.

    curves (T, reactions, E) are the exact curves at temperatures, which need not be the training
    ones; flux is (spectra, E) per unit lethargy. Returns (spectra, T, reactions), zero where the
    exact rate is zero.
    """
    return rate_error_path(modes, curves, temperatures, flux)[n_modes]


def rates(modes, curves, flux):
    """Rates sum_E wu(E) phi(E) sigma_x(E, T) of curves (T, reactions, E), as (spectra, T,
    reactions)."""
    phi = np.atleast_2d(flux) * lethargy_weights(modes.energy)[None]
    return np.einsum("se,tre->str", phi, curves)


def modes_for(modes, curves, temperatures, flux, tolerance, include=None):
    """The fewest modes whose worst |rate error| (rate_errors) is within tolerance at every
    temperature and spectrum, and stays so for every larger count. None if no count reaches it.
    include, a boolean (spectra, T, reactions), limits the worst to those rates, such as bands
    carrying a share of a reaction's rate. Also returns the worst error for each count."""
    path = np.abs(rate_error_path(modes, curves, temperatures, flux))
    if include is not None:
        path = path * np.asarray(include, dtype=bool)[None]
    worst = path.reshape(path.shape[0], -1).max(axis=1)
    bad = np.nonzero(worst > tolerance)[0]
    if bad.size == 0:
        return 0, worst
    if bad[-1] == worst.shape[0] - 1:
        return None, worst
    return int(bad[-1]) + 1, worst
