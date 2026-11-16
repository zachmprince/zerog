"""Rank of a reference flux: best rank-M truncations and the reaction-rate error they leave.

Ported from study 00 (run_cases.angular_path and truncation_path). The angular flux psi(x, Omega, E)
is separated as (x, Omega) x E in the weighted norm

    ||psi||^2 = sum_E wu_E sum_p w_p psi(E, p)^2,

over entries p, each a direction in a cell, with wu lethargy weights and w_p the entry's share of
its cell's angle and volume integral (for a slab, angle weight times width). The
best rank-M truncation in that norm projects onto the top M eigenvectors of the (x, Omega) Gram
matrix, accumulated over energy in chunks, so the E x (x, Omega) matrix is never formed. Energy
bands, as index sets, are separated each on their own and their modes pooled by singular value,
which is how study 00 compared band splitting with one global expansion.

A reaction's rank-M rate in cell x is sum_E wu_E Sigma(x, E) phi_M(x, E); its error is relative
to the same sum over the full flux, so the energy weights cancel out of the comparison.
"""

from itertools import pairwise

import numpy as np

CHUNK = 4096


def lethargy_weights(energy):
    """Trapezoid weights in lethargy at descending nodes."""
    du = np.log(energy[:-1] / energy[1:])
    w = np.zeros(energy.shape[0])
    w[:-1] += 0.5 * du
    w[1:] += 0.5 * du
    return w


def _band_modes(psi, index, wu, weight, cell, volume, xs, max_modes, chunk):
    """Singular values of one band, its squared norm, and each mode's contribution to every
    reaction's rate in every cell, (modes, reactions, cells)."""
    n_cells = volume.shape[0]
    sp = np.sqrt(weight)
    sw = np.sqrt(wu[index])

    def block(a, b):
        return psi[index[a:b]] * sw[a:b, None] * sp[None, :]

    size = psi.shape[1]
    gram = np.zeros((size, size))
    for a in range(0, index.shape[0], chunk):
        piece = block(a, min(a + chunk, index.shape[0]))
        gram += piece.T @ piece
    lam, vectors = np.linalg.eigh(gram)
    lam = np.clip(lam[::-1], 0.0, None)
    vectors = vectors[:, ::-1]
    keep = min(max_modes, size)
    v = vectors[:, :keep]
    # Each mode's scalar-flux shape per cell: phi_x V_x = sum over the cell's entries of w psi.
    shape = np.zeros((keep, n_cells))
    np.add.at(shape.T, cell, (sp[:, None] * v))
    shape /= volume[None, :]
    contribution = np.zeros((keep, len(xs), n_cells))
    for a in range(0, index.shape[0], chunk):
        b = min(a + chunk, index.shape[0])
        projected = block(a, b) @ v  # (energies, modes)
        for r, sigma in enumerate(xs):
            contribution[:, r] += projected.T @ (sw[a:b, None] * sigma[index[a:b]])
    contribution *= shape[:, None, :]
    return np.sqrt(lam), lam.sum(), contribution


def slab_entries(w, dx):
    """(weight, cell) of a slab's angular flux (energies, 2 * directions, cells) flattened per
    energy, with w the S_N half-quadrature's weights (zerog.space.slab.quadrature)."""
    w_row = np.concatenate([w, w])
    weight = (w_row[:, None] * dx[None, :]).ravel()
    cell = np.tile(np.arange(dx.shape[0]), w_row.shape[0])
    return weight, cell


def cylinder_entries(space):
    """(weight, cell) of a cylinder's angular flux (energies, polar angles, segments) flattened per
    energy, for a zerog.space.reference.cylinder_space Space: polar weight x track weight x
    segment length, so that a ring's entries sum to phi times its area."""
    n_seg = space.c_ring.shape[0]
    track_weight = np.repeat(space.c_weight, np.diff(space.c_start))
    weight = (space.w[:, None] * (track_weight * space.c_len)[None, :]).ravel()
    cell = np.tile(space.c_ring, space.w.shape[0])
    assert weight.shape[0] == space.w.shape[0] * n_seg
    return weight, cell


def angular_path(psi, wu, weight, cell, volume, xs, mask, bands=None, max_modes=300, chunk=CHUNK):
    """Error against rank for an angular flux psi (energies, entries), each entry a direction in a
    cell: weight is its share of the cell's angle and volume integral (sum over a cell's entries
    of weight psi = phi V) and cell its cell; slab_entries and cylinder_entries give them.

    xs is a list of macroscopic reaction cross sections (energies, cells), and mask a matching list
    of (cells) booleans, the cells each reaction is gated in. bands is a list of energy index
    arrays, one band of everything by default. Returns S (pooled singular values, largest first),
    l2 (the relative norm left out after M modes), cell (the worst gated per-cell rate error after
    M modes), total (the worst error in a reaction's volume total) and band (each mode's band).
    """
    psi = np.asarray(psi, dtype=float)
    psi = psi.reshape(psi.shape[0], -1)
    wu = np.asarray(wu, dtype=float)
    weight = np.asarray(weight, dtype=float)
    cell = np.asarray(cell)
    volume = np.asarray(volume, dtype=float)
    if weight.shape != (psi.shape[1],) or cell.shape != weight.shape:
        raise ValueError(f"weight and cell must hold one value per entry, {psi.shape[1]}")
    bands = [np.arange(psi.shape[0])] if bands is None else [np.asarray(b) for b in bands]
    values, contributions, energy_total, labels = [], [], 0.0, []
    for b, index in enumerate(bands):
        s, total, c = _band_modes(psi, index, wu, weight, cell, volume, xs, max_modes, chunk)
        values.append(s[: c.shape[0]])
        contributions.append(c)
        labels.append(np.full(c.shape[0], b))
        energy_total += total
    s_all = np.concatenate(values)
    c_all = np.concatenate(contributions, axis=0)
    order = np.argsort(-s_all, kind="stable")
    s_all = s_all[order]
    band_of_mode = np.concatenate(labels)[order]
    cumulative = np.cumsum(c_all[order], axis=0)
    # phi per cell, in chunks: a full weighted copy of psi would double its memory.
    gather = np.zeros((weight.shape[0], volume.shape[0]))
    gather[np.arange(weight.shape[0]), cell] = weight / volume[cell]
    phi = np.zeros((psi.shape[0], volume.shape[0]))
    for a in range(0, psi.shape[0], chunk):
        phi[a : a + chunk] = psi[a : a + chunk] @ gather
    reference = [(wu[:, None] * sigma * phi).sum(axis=0) for sigma in xs]
    out = _errors(s_all, energy_total, cumulative, reference, mask, volume)
    out["band"] = band_of_mode  # the band each pooled mode came from
    return out


def scalar_path(flux, wu, volume, xs, mask, bands=None):
    """As angular_path for the scalar flux (energies, cells), separated as x x E."""
    flux = np.asarray(flux, dtype=float)
    wu = np.asarray(wu, dtype=float)
    volume = np.asarray(volume, dtype=float)
    bands = [np.arange(flux.shape[0])] if bands is None else [np.asarray(b) for b in bands]
    values, contributions, energy_total = [], [], 0.0
    for index in bands:
        sw = np.sqrt(wu[index])
        weighted = sw[:, None] * flux[index] * np.sqrt(volume)[None, :]
        u, s, vt = np.linalg.svd(weighted, full_matrices=False)
        per = [
            (s[:, None] * vt / np.sqrt(volume)[None, :]) * (u.T @ (sw[:, None] * sigma[index]))
            for sigma in xs
        ]
        values.append(s)
        contributions.append(np.stack(per, axis=1))
        energy_total += (s**2).sum()
    s_all = np.concatenate(values)
    c_all = np.concatenate(contributions, axis=0)
    order = np.argsort(-s_all, kind="stable")
    cumulative = np.cumsum(c_all[order], axis=0)
    reference = [(wu[:, None] * sigma * flux).sum(axis=0) for sigma in xs]
    return _errors(s_all[order], energy_total, cumulative, reference, mask, volume)


def _errors(s, energy_total, cumulative, reference, mask, volume):
    l2 = np.sqrt(np.clip(1.0 - np.cumsum(s**2) / energy_total, 0.0, None))
    cell = np.zeros(s.shape[0])
    total = np.zeros(s.shape[0])
    for r, (ref, gated) in enumerate(zip(reference, mask, strict=True)):
        gated = np.asarray(gated, dtype=bool) & (ref != 0.0)  # a zero rate has no relative error
        if gated.any():
            err = np.abs(cumulative[:, r, gated] - ref[gated]) / np.abs(ref[gated])
            cell = np.maximum(cell, err.max(axis=1))
        whole = (ref * volume).sum()
        if whole != 0.0:
            sums = (cumulative[:, r, :] * volume).sum(axis=1)
            total = np.maximum(total, np.abs(sums - whole) / abs(whole))
    return {"S": s, "l2": l2, "cell": cell, "total": total}


def converged_rank(err, tol):
    """The smallest M with err below tol for every M' >= M (study 00's definition)."""
    above = np.nonzero(np.asarray(err) >= tol)[0]
    return 1 if above.shape[0] == 0 else int(above[-1]) + 2


def band_indices(energy, edges):
    """Index arrays of descending energy nodes in bands between descending edges; the lowest band
    takes its bottom edge."""
    out = []
    for j, (high, low) in enumerate(pairwise(edges)):
        last = j == len(edges) - 2
        inside = (energy <= high) & ((energy >= low) if last else (energy > low))
        out.append(np.nonzero(inside)[0])
    return out
