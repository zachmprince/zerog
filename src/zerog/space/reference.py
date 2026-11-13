"""Phase 2's full-order reference: pointwise energy on 1D cells, by the energy march in space.

A problem's composition (cells, terms) gives each cell a pair per term it holds, so the march's
window state is per cell and term (zerog.energy.subproblem._march). Legendre orders above zero
take the extended operators' pseudo-terms, each driven by its cell's flux moment of that order and
feeding that order's source.

Units: cm for widths, atoms/b-cm for densities, so densities times barns are 1/cm.
"""

from dataclasses import dataclass

import numpy as np

from zerog.energy.eigen import K_TOLERANCE, MAX_ITERATIONS, SOURCE_TOLERANCE
from zerog.energy.fission import fission_hats, fission_source, production_rates
from zerog.energy.subproblem import MAX_SWEEPS, Space, sweeps
from zerog.space.cylinder import WHITE, tracks
from zerog.space.slab import REFLECTIVE, legendre_table, quadrature


@dataclass(frozen=True)
class SpaceSolution:
    """Flux moments (cells, orders + 1, energies) per unit lethargy, each cell's diagonal, and the
    sweeps it took. emission is the lagged hat emission, (pairs, coarse), to start a later solve
    from."""

    flux: np.ndarray
    diagonal: np.ndarray
    sweeps: int
    block_marches: int
    converged: bool
    emission: np.ndarray


def _pairs(composition, orders, n_terms):
    """Each cell's pairs: a pair per term with a nonzero density there, and per order."""
    n_cells, terms = composition.shape
    n_terms = terms if n_terms is None else n_terms
    pair_term, pair_cell, pair_order, d_removal, d_scatter = [], [], [], [], []
    for x in range(n_cells):
        for ell in range(orders + 1):
            for t in range(terms):
                density = composition[x, t]
                if density == 0.0:
                    continue
                pair_term.append(n_terms * ell + t)
                pair_cell.append(x)
                pair_order.append(ell)
                d_removal.append(density if ell == 0 else 0.0)
                d_scatter.append(density)
    return (
        np.array(pair_term, dtype=np.int64),
        np.array(pair_cell, dtype=np.int64),
        np.array(pair_order, dtype=np.int64),
        np.array(d_removal),
        np.array(d_scatter),
    )


def cylinder_space(composition, radii, per_ring=4, polar=4, boundary=WHITE):
    """The Space of an annular cylinder and its pair densities: (space, d_removal, d_scatter,
    ring areas). composition is (rings, terms) in atoms/b-cm, radii the rings' outer radii in cm;
    scattering is isotropic (order 0)."""
    composition = np.asarray(composition, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if radii.shape != (composition.shape[0],):
        raise ValueError(f"radii must be {composition.shape[0]} outer radii")
    seg_ring, seg_len, start, weight, mu, wmu, area = tracks(radii, per_ring, polar)
    pair_term, pair_cell, pair_order, d_removal, d_scatter = _pairs(composition, 0, None)
    space = Space(
        composition.shape[0],
        pair_term,
        pair_cell,
        pair_order,
        geometry=2,
        dx=area,
        mu=mu,
        w=wmu,
        right=boundary,
        c_ring=seg_ring,
        c_len=seg_len,
        c_start=start,
        c_weight=weight,
    )
    return space, d_removal, d_scatter, area


def slab_space(composition, dx, sn=16, left=REFLECTIVE, right=REFLECTIVE, orders=0, n_terms=None):
    """The Space of a slab and its pair densities: (space, d_removal, d_scatter).

    composition is (cells, terms) in atoms/b-cm and dx (cells) in cm. Each cell takes a pair for
    every term with a nonzero density there. With orders, term t's order-l pseudo-term is term
    n_terms * l + t of the extended operators (subproblem._extended_operators), n_terms being the
    composition's terms; it has no removal and scatters with the cell's density.
    """
    composition = np.asarray(composition, dtype=float)
    dx = np.asarray(dx, dtype=float)
    n_cells = composition.shape[0]
    if dx.shape != (n_cells,) or np.any(dx <= 0.0):
        raise ValueError(f"dx must be {n_cells} positive widths")
    pair_term, pair_cell, pair_order, d_removal, d_scatter = _pairs(composition, orders, n_terms)
    mu, w = quadrature(sn)
    space = Space(
        n_cells,
        pair_term,
        pair_cell,
        pair_order,
        geometry=1,
        dx=dx,
        mu=mu,
        w=w,
        p_table=legendre_table(mu, orders),
        left=left,
        right=right,
        flux_orders=orders + 1,
    )
    return space, d_removal, d_scatter


def solve_fixed(
    ops, space, d_removal, d_scatter, source, anisotropy="separable", initial=None, psi=None
):
    """A fixed-source solve in space: source is (cells, energies), isotropic, per unit lethargy.
    ops must be the extended operators if space holds orders above zero."""
    if space.flux_orders > 1 and ops.extended is not None:
        ops = ops.extended
    flux, diagonal, count, used, _, converged, emission = sweeps(
        ops, space, d_removal, d_scatter, 0.0, source, anisotropy, initial, psi=psi
    )
    return SpaceSolution(flux, diagonal, count, used, converged, emission)


@dataclass(frozen=True)
class SpaceEigen:
    """k, the flux moments normalized to one fission neutron produced over the cells' volumes,
    and iteration counts."""

    k: float
    flux: np.ndarray
    iterations: int
    sweeps: int
    history: np.ndarray
    block_marches: int
    emission: np.ndarray


def production(ops, fission, composition, volume, flux):
    """Fission neutrons produced per cell and term, volume-weighted: (cells, terms)."""
    return np.array(
        [
            v * production_rates(fission, composition[x], ops.energy, flux[x, 0], ops.rate_weights)
            for x, v in enumerate(volume)
        ]
    )


def solve_k_space(
    ops,
    fission,
    space,
    d_removal,
    d_scatter,
    composition,
    volume=None,
    anisotropy="separable",
    sweeps_per_iteration=1,
    psi=None,
):
    """k by power iteration on the cells' fission source, as zerog.energy.eigen.solve_k does in
    0D: by default one inelastic sweep per iteration, from the last one's lagged emission, until
    k, the source shape and the sweep have all converged.

    composition (cells, terms) holds the physical densities that produce fission neutrons, and
    volume (cells) the cells' volumes, by default the space's (widths for a slab, ring areas for a
    cylinder). The flux is normalized so that it produces one fission neutron over all cells.
    """
    base = ops
    composition = np.asarray(composition, dtype=float)
    volume = np.asarray(space.dx if volume is None else volume, dtype=float)
    if volume.shape != (space.n_cells,):
        raise ValueError(f"volume must hold {space.n_cells} cells")
    n = base.energy.shape[0]
    flux = np.ones((space.n_cells, space.flux_orders, n))
    produced = production(base, fission, composition, volume, flux).sum()
    if produced <= 0.0:
        raise ValueError("this problem produces no fission neutrons")
    flux /= produced

    def shape_of(flux):
        hats = []
        for x, v in enumerate(volume):
            values, _ = fission_hats(
                fission, composition[x], base.energy, flux[x, 0], base.rate_weights
            )
            hats.append(v * values)
        return np.concatenate(hats)

    k = 1.0
    shape = shape_of(flux)
    history = []
    total_sweeps = 0
    marches = 0
    emission = None
    limit = (
        MAX_ITERATIONS
        if sweeps_per_iteration is None
        else MAX_ITERATIONS * max(1, MAX_SWEEPS // int(sweeps_per_iteration))
    )
    marched = base.extended if space.flux_orders > 1 and base.extended is not None else base
    for iteration in range(1, limit + 1):
        cells = range(space.n_cells)
        source = np.array(
            [fission_source(base, fission, composition[x], flux[x, 0]) for x in cells]
        )
        source /= k
        new, _, count, used, _, converged, emission = sweeps(
            marched,
            space,
            d_removal,
            d_scatter,
            0.0,
            source,
            anisotropy,
            emission,
            sweeps_per_iteration,
            psi,
        )
        total_sweeps += count
        marches += used
        produced = production(base, fission, composition, volume, new).sum()
        k_new = k * produced
        flux = new / produced
        emission = emission / produced
        new_shape = shape_of(flux)
        history.append(k_new)
        change = np.abs(new_shape - shape).max() / np.abs(new_shape).max()
        if abs(k_new - k) <= K_TOLERANCE * k_new and change <= SOURCE_TOLERANCE and converged:
            return SpaceEigen(
                k_new, flux, iteration, total_sweeps, np.array(history), marches, emission
            )
        k = k_new
        shape = new_shape
    raise RuntimeError(f"power iteration did not converge in {limit} iterations")
