"""The PGD energy subproblem, in flux per unit lethargy F = E * epsilon(E) at the grid's nodes:

    [a + sum_t d_R[t] sigma_R[t](E)] F(u) = sum_t,l d_S[t, l] Y[t, l](E) + q(u)

Y[t, l] is the emission density per unit lethargy of term t and Legendre order l, so q is a source
per unit lethargy as well. Y[t, l] carries sigma_s times the kernel's P_l(mu_lab) moment, with no
(2l + 1) / 2: a projection's (2l + 1) / 2 belongs in d_S[t, l], as study 06 builds it.
Densities and the streaming coefficient a can be negative. The equation is collocated at the
nodes, and the implicit part of each node's own panel moves to the left.

Orders above zero enter as pseudo-terms with transfer rows (build_operators, order_rows).
"""

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from zerog.energy.elastic import (
    LEGENDRE_MIN_ALPHA,
    WIDE_WINDOW,
    AngleKernels,
    anisotropic_correction,
    compile_angle_tables,
    legendre_combine,
    legendre_panel_moments,
    moment_tree_add,
    moment_tree_size,
    separable_correction,
    window_widths,
)
from zerog.energy.grid import MAX_PANEL, centred_weights, emission_weights, rate_weights
from zerog.energy.inelastic import InelasticKernels, no_inelastic, panel_hats
from zerog.energy.urr import UrrData, band_mean, band_xs, in_range, no_urr
from zerog.linalg import solve
from zerog.space.cylinder import node_solve as cylinder_solve
from zerog.space.slab import node_solve

MAX_SWEEPS = 50
SWEEP_TOLERANCE = 1e-12  # on the hats' emission, relative to the largest
# With the Legendre form, round-off in its running moments leaves noise near 1e-12 of F, far
# below its truncation error, on which the exact tolerance would stall (elastic.LEGENDRE_MAX_ORDER).
LEGENDRE_SWEEP_TOLERANCE = 1e-10
BLOCK_RESTARTS = 20  # GMRES restart cycles per block solve
# GMRES stop relative to the block's right-hand side. Each sweep's block solve only has to beat the
# next sweep's change, so 1e-4 takes 32 block marches where 1e-10 took 44 on study 03's PWR at 1%,
# for the same flux to 7e-15; 1e-1 doubled the sweeps (study 08).
BLOCK_RTOL = 1e-4
UPSCATTER_SHARE = 1e-6  # share of a hat's row above its upper neighbour that calls for the block
# The anisotropic elastic window: the direct sum (the oracle), the moment tree with quadrature of f
# on every cut panel (decision 008), and the tree with each knot's cut shared between its segments.
ANISOTROPY_MODES = {"direct": 0, "tree": 1, "separable": 2}


@dataclass(frozen=True)
class EnergyOperators:
    """Data for the subproblem. Arrays are (terms, energies), or (terms) for alpha."""

    energy: np.ndarray
    removal: np.ndarray  # barns
    scatter: np.ndarray  # barns
    alpha: np.ndarray
    rate_weights: np.ndarray
    emission_weights: np.ndarray
    moment_weights: np.ndarray  # powers 0, 1 and 2 of E_i / E - 1, as (3, panels, 4)
    angle: AngleKernels
    inelastic: InelasticKernels
    panel_m: np.ndarray
    panel_share: np.ndarray
    node_m: np.ndarray
    node_theta: np.ndarray
    urr: UrrData
    sweep_tolerance: float = SWEEP_TOLERANCE
    # Orders above zero, as pseudo-terms of a second set of operators (build_operators).
    orders: int = 0
    extended: "EnergyOperators | None" = None


@dataclass(frozen=True)
class EnergySolution:
    """F at the nodes, each node's solved diagonal in 1/cm, and the inelastic sweeps it took.

    A diagonal at or near zero means a singular subproblem at that node. It can happen with negative
    densities, and it is reported here, not treated.
    """

    flux: np.ndarray
    diagonal: np.ndarray
    sweeps: int = 1
    block_marches: int = 0  # marches of the upscatter block, inside its Krylov solves
    # Per banded term (ops.urr.terms), its self-shielded (total, elastic, capture, fission) at every
    # node, the smooth cross sections where no tables apply; capture is absorption less fission.
    shield: np.ndarray | None = None
    # False if max_sweeps ran out first. emission is the lagged hat emission the next sweep would
    # take, (terms, coarse nodes) of the operators solved, to start a later solve from.
    converged: bool = True
    emission: np.ndarray | None = None


def build_operators(
    energy,
    removal,
    scatter,
    alpha,
    angle=None,
    inelastic=None,
    urr=None,
    order_rows=None,
    legendre=None,
):
    """Check a grid against its terms, and collect the panel weights.

    angle is a list of AngleTables per term, with None for an isotropic one. None means all are.
    inelastic is InelasticKernels from zerog.energy.inelastic.build_inelastic, or None for none.
    Its emission adds to scattering, so removal must hold the term's whole total cross section.
    urr is UrrData from zerog.energy.urr.build_urr, or None for no probability tables. Where a
    banded term's tables apply, its inelastic emission is only the flagged reaction's, as OpenMC's
    total there holds no other.

    order_rows, for Legendre orders above zero, holds per term a list over l = 1 .. L of
    (SparseRows, lost) on the inelastic kernels' coarse grid, as zerog.energy.moments.
    elastic_order_rows gives them. Each (term, order) becomes a pseudo-term of extended operators,
    with no removal and no window kernel, emitting through its rows what the term's elastic
    cross section restricts to each hat; order 0 keeps the window recursion.
    """
    energy = np.asarray(energy, dtype=float)
    if np.any(np.diff(energy) >= 0.0):
        raise ValueError("energy must strictly decrease")
    alpha = np.asarray(alpha, dtype=float)
    removal = np.asarray(removal, dtype=float)
    scatter = np.asarray(scatter, dtype=float)
    expected = (alpha.shape[0], energy.shape[0])
    if alpha.ndim != 1 or removal.shape != expected or scatter.shape != expected:
        raise ValueError(
            f"shape: removal {removal.shape} and scatter {scatter.shape} must be {expected}"
        )
    widest = np.log(energy[:-1] / energy[1:]).max()
    if widest > MAX_PANEL:
        raise ValueError(f"panel of {widest} wider than the quadrature's limit, {MAX_PANEL}")
    narrowest = window_widths(alpha).min()
    if widest >= narrowest:
        raise ValueError(f"panel of {widest} wider than the narrowest elastic window, {narrowest}")
    kernels = no_inelastic(energy, alpha.shape[0]) if inelastic is None else inelastic
    if kernels.emission.shape != expected:
        raise ValueError(f"shape: inelastic emission {kernels.emission.shape} must be {expected}")
    # Kernels built on another grid would restrict and prolong across the wrong panels, silently.
    index = kernels.coarse_index
    if (
        index.shape != kernels.coarse.shape
        or index.max() >= energy.shape[0]
        or not np.array_equal(energy[index], kernels.coarse)
        or index[0] != 0
        or index[-1] != energy.shape[0] - 1
    ):
        raise ValueError(
            "inelastic kernels were built on a grid that this energy grid doesn't hold"
        )
    bands = no_urr(energy.shape[0]) if urr is None else urr
    if bands.smooth.shape[2] != energy.shape[0]:
        raise ValueError("probability tables were built on another grid")
    if bands.terms.shape[0] and (bands.terms.max() >= alpha.shape[0] or bands.terms.min() < 0):
        raise ValueError(f"banded terms {bands.terms} outside {alpha.shape[0]} terms")
    if bands.terms.shape[0]:
        emission = kernels.emission.copy()
        for j, t in enumerate(bands.terms):
            low = bands.energy[bands.start[j]]
            high = bands.energy[bands.start[j + 1] - 1]
            inside = (energy > low) & (energy < high)
            emission[t, inside] = bands.smooth[j, 3, inside]
        kernels = InelasticKernels(**{**kernels.__dict__, "emission": emission})
    extended = None
    n_orders = 0
    if order_rows is not None:
        n_orders = len(order_rows[0])
        if len(order_rows) != alpha.shape[0] or any(len(r) != n_orders for r in order_rows):
            raise ValueError("order_rows must hold the same orders for every term")
        extended = _extended_operators(
            energy, removal, scatter, alpha, angle, kernels, bands, order_rows, legendre
        )
    panel_m, panel_share, node_m, node_theta = panel_hats(energy, kernels.coarse)
    rates = rate_weights(energy)
    emissions = emission_weights(energy)
    return EnergyOperators(
        energy=energy,
        removal=removal,
        scatter=scatter,
        alpha=alpha,
        rate_weights=rates,
        emission_weights=emissions,
        moment_weights=centred_weights(energy),
        angle=compile_angle_tables(
            [None] * alpha.shape[0] if angle is None else angle, legendre=legendre
        ),
        inelastic=kernels,
        panel_m=panel_m,
        panel_share=panel_share,
        node_m=node_m,
        node_theta=node_theta,
        urr=bands,
        sweep_tolerance=SWEEP_TOLERANCE if legendre is None else LEGENDRE_SWEEP_TOLERANCE,
        orders=n_orders,
        extended=extended,
    )


def _extended_operators(
    energy, removal, scatter, alpha, angle, kernels, bands, order_rows, legendre=None
):
    """Operators over the terms and then each (order, term) pseudo-term, order by order."""
    n_terms, n = removal.shape
    n_orders = len(order_rows[0])
    n_coarse = kernels.coarse.shape[0]
    zeros = np.zeros((n_terms * n_orders, n))
    emission = np.vstack([kernels.emission, *([scatter] * n_orders)])
    # The terms' rows keep their offsets into the flat values; order rows follow them.
    starts = list(kernels.starts)
    firsts = list(kernels.first)
    lasts = list(kernels.last)
    losts = list(kernels.lost)
    values = [kernels.values]
    offset = kernels.values.shape[0]
    for order in range(n_orders):
        for t in range(n_terms):
            rows, lost = order_rows[t][order]
            if rows.starts.shape[0] != n_coarse:
                raise ValueError("order rows were built on another coarse grid")
            starts.append(rows.starts + offset)
            values.append(rows.values)
            offset += rows.values.shape[0]
            firsts.append(rows.first)
            lasts.append(rows.last)
            losts.append(lost)
    merged = InelasticKernels(
        coarse=kernels.coarse,
        coarse_index=kernels.coarse_index,
        hat=kernels.hat,
        emission=emission,
        starts=np.array(starts, dtype=np.int64),
        first=np.array(firsts, dtype=np.int64),
        last=np.array(lasts, dtype=np.int64),
        values=np.concatenate(values) if values else np.empty(0),
        lost=np.array(losts),
    )
    angles = [None] * n_terms if angle is None else list(angle)
    return build_operators(
        energy,
        np.vstack([removal, zeros]),
        np.vstack([scatter, zeros]),
        np.concatenate([alpha, np.tile(alpha, n_orders)]),
        angles + [None] * (n_terms * n_orders),
        merged,
        bands,
        legendre=legendre,
    )


@njit(cache=True, error_model="numpy")
def _edge_integral(energy, sigma, flux, running, j, edge):
    """The running integral of sigma F / E du at an energy edge inside panel j.

    On the piece from energy[j] down to the edge, v in lethargy below its top and s its width,
    sigma = sigma_j + (sigma_edge - sigma_j) (1 - e^-v) / (1 - e^-s), since it is linear in E, and
    F = F_j + (F_edge - F_j) v / s. So the piece's integral is exact in closed form:
    [sigma_j (F_j I + dF P) + (sigma_edge - sigma_j) (F_j J0 + dF J1) / (1 - e^-s)] / energy[j],
    with I = expm1(s), P = int v e^v / s, J0 = int (e^v - 1) and J1 = int v (e^v - 1) / s over
    0 < v < s. Below s = 0.1 these take their series, which cancel nothing.
    """
    upper = energy[j]
    lower = energy[j + 1]
    g = (edge - lower) / (upper - lower)
    sigma_edge = g * sigma[j] + (1.0 - g) * sigma[j + 1]
    h = np.log(upper / lower)
    s = np.log(upper / edge)
    flux_edge = flux[j] + (flux[j + 1] - flux[j]) * (s / h)
    df = flux_edge - flux[j]
    i0 = np.expm1(s)
    if s < 0.1:
        term = 1.0  # s^(m - 1) / m!
        j0 = 0.0
        j1 = 0.0
        for m in range(2, 12):
            term *= s / m
            j0 += term * s
            if m >= 3:
                j1 += (m - 1) * term
        p = j1 + 0.5 * s
    else:
        p = (s * (i0 + 1.0) - i0) / s
        j0 = i0 - s
        j1 = p - 0.5 * s
    shape = (sigma_edge - sigma[j]) * (flux[j] * j0 + df * j1) / -np.expm1(-s) if s > 0.0 else 0.0
    return running[j] + (sigma[j] * (flux[j] * i0 + df * p) + shape) / upper


@njit(cache=True, error_model="numpy")
def edge_integral_quadrature(energy, sigma, flux, running, j, edge):
    """_edge_integral by Gauss quadrature, its oracle."""
    upper = energy[j]
    lower = energy[j + 1]
    g = (edge - lower) / (upper - lower)
    sigma_edge = g * sigma[j] + (1.0 - g) * sigma[j + 1]
    h = np.log(upper / lower)
    s = np.log(upper / edge)
    t = s / h
    flux_edge = (1.0 - t) * flux[j] + t * flux[j + 1]
    # Lin-lin holds on the piece. Three Gauss points per 0.05 of lethargy reach round-off.
    total = 0.0
    x = (0.1127016653792583, 0.5, 0.8872983346207417)
    w = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)
    denominator = np.expm1(-s) if s > 0.0 else -1.0
    pieces = 1 + int(s / 0.05)
    width = s / pieces
    for p in range(pieces):
        for q in range(3):
            v = (p + x[q]) * width
            r = v / s if s > 0.0 else 0.0
            gamma = np.expm1(-v) / denominator
            sigma_v = (1.0 - gamma) * sigma[j] + gamma * sigma_edge
            flux_v = (1.0 - r) * flux[j] + r * flux_edge
            total += w[q] * width * sigma_v * flux_v * np.exp(v) / upper
    return running[j] + total


@njit(error_model="numpy", inline="always")
def _legendre_window(
    energy,
    widths,
    k,
    sigma,
    flux,
    alpha,
    j,
    reach,
    current_start,
    previous_start,
    current,
    previous,
    top_sum,
    top_block,
    top_panel,
    own_a,
    own_b,
    stored,
    legendre_b,
    low,
    high,
    table_energy,
    binomial,
    part_a,
    part_b,
    upper_sum,
    span_sum,
    scratch,
):
    """The Legendre form's (known, own) of node k's window, as separable_correction gives them.

    j is the panel holding the window's top edge, energy[k] / alpha, or the grid's top. Panels at
    and below reach, the term's anisotropy bottom, take none. The window top's running sum
    advances lazily from the top of the block holding the edge, and restarts when that block
    changes, from each panel's moments as stored when it was solved (about its block's top).
    own_a and own_b receive panel k - 1's moments per unit F at its ends, about the current
    block's top.
    """
    order = legendre_b.shape[1] - 1
    n_moments = current.shape[0]
    c = 2.0 / (1.0 - alpha)
    d = -(1.0 + alpha) / (1.0 - alpha)
    target = energy[k]
    edge = target / alpha
    known = 0.0
    own = 0.0
    at_top = edge >= energy[0]
    if not at_top and j >= reach:
        return known, own
    if at_top:
        block = current_start if current_start == 0 else previous_start
        for q in range(n_moments):
            upper_sum[q] = 0.0
    else:
        block = current_start if j >= current_start else previous_start
        reference = energy[block]
        if top_block[0] != block:
            top_block[0] = block
            top_panel[0] = block
            for q in range(n_moments):
                top_sum[q] = 0.0
        while top_panel[0] < j:
            p = top_panel[0]
            slot = p % stored.shape[0]
            for q in range(n_moments):
                top_sum[q] += stored[slot, q]
            top_panel[0] = p + 1
        for q in range(n_moments):
            part_a[q] = 0.0
            part_b[q] = 0.0
        legendre_panel_moments(
            energy,
            sigma,
            j,
            widths[j],
            energy[j],
            edge,
            c * alpha * reference,
            d,
            legendre_b,
            low,
            high,
            table_energy,
            part_a,
            part_b,
            scratch,
        )
        for q in range(n_moments):
            upper_sum[q] = top_sum[q] + flux[j] * part_a[q] + flux[j + 1] * part_b[q]
    rho = target / (alpha * energy[current_start])
    tau = d * (1.0 - rho)
    if block == current_start:
        for q in range(n_moments):
            span_sum[q] = current[q] - upper_sum[q]
        known += legendre_combine(span_sum, rho, tau, order, binomial, scratch)
    else:
        for q in range(n_moments):
            span_sum[q] = previous[q] - upper_sum[q]
        rho_p = target / (alpha * energy[previous_start])
        known += legendre_combine(span_sum, rho_p, d * (1.0 - rho_p), order, binomial, scratch)
        known += legendre_combine(current, rho, tau, order, binomial, scratch)
    if k - 1 < reach:
        for q in range(n_moments):
            own_a[q] = 0.0
            own_b[q] = 0.0
        legendre_panel_moments(
            energy,
            sigma,
            k - 1,
            widths[k - 1],
            energy[k - 1],
            energy[k],
            c * alpha * energy[current_start],
            d,
            legendre_b,
            low,
            high,
            table_energy,
            own_a,
            own_b,
            scratch,
        )
        known += flux[k - 1] * legendre_combine(own_a, rho, tau, order, binomial, scratch)
        own += legendre_combine(own_b, rho, tau, order, binomial, scratch)
    return known, own


@njit(error_model="numpy", inline="always")
def _light_window(
    energy,
    widths,
    k,
    sigma,
    flux,
    alpha,
    j,
    reach,
    cumulative,
    legendre_b,
    low,
    high,
    table_energy,
    binomial,
    part_a,
    part_b,
    span_sum,
    scratch,
):
    """The Legendre form's window of node k below a light target's bottom node, reach: from the
    bottom up to min(energy[k] / alpha, the grid's top), with no unknown in it.

    cumulative[m] holds the moments of panels 0 .. m - 1 with v = energy[reach] / E', in (0, 1],
    so x = (c energy[k] / energy[reach]) v + d and |rho v| + |tau| stays under 3 however light
    the target. j is the panel holding the edge, if the edge is below the grid's top.
    """
    order = legendre_b.shape[1] - 1
    n_moments = span_sum.shape[0]
    c = 2.0 / (1.0 - alpha)
    d = -(1.0 + alpha) / (1.0 - alpha)
    target = energy[k]
    bottom = energy[reach]
    edge = target / alpha if alpha > 0.0 else np.inf
    if edge >= energy[0]:
        for q in range(n_moments):
            span_sum[q] = cumulative[reach, q]
    else:
        if j >= reach:
            return 0.0
        # Panels below j, and panel j's part below the edge.
        for q in range(n_moments):
            part_a[q] = 0.0
            part_b[q] = 0.0
        legendre_panel_moments(
            energy,
            sigma,
            j,
            widths[j],
            edge,
            energy[j + 1],
            bottom,
            0.0,
            legendre_b,
            low,
            high,
            table_energy,
            part_a,
            part_b,
            scratch,
        )
        for q in range(n_moments):
            span_sum[q] = (
                cumulative[reach, q]
                - cumulative[j + 1, q]
                + flux[j] * part_a[q]
                + flux[j + 1] * part_b[q]
            )
    return legendre_combine(span_sum, c * target / bottom, d, order, binomial, scratch)


def _march_py(
    energy,
    removal,
    scatter,
    alpha,
    weights,
    d_removal,
    d_scatter,
    streaming,
    source,
    tables,
    table_energy,
    points,
    mu,
    pdf,
    cutoff,
    peak,
    legendre_b,
    legendre_switch,
    rates,
    emission,
    hat,
    coarse_index,
    panel_m,
    panel_share,
    node_m,
    node_theta,
    starts,
    first,
    last,
    values,
    lagged,
    coarse_source,
    mode,
    moment_weights,
    start,
    u_terms,
    u_start,
    u_bands,
    u_energy,
    u_cdf,
    u_elastic,
    u_fission,
    u_capture,
    u_multiply,
    u_rule,
    u_smooth,
    u_points,
    u_weights,
    pair_term,
    pair_cell,
    pair_order,
    geometry,
    dx,
    s_mu,
    s_w,
    p_table,
    left,
    right,
    c_ring,
    c_len,
    c_start,
    c_weight,
    flux_orders,
    psi_out,
):
    """Forward substitution over the nodes from start, with F zero above it, for every cell.

    The march runs over pairs p of a cell pair_cell[p] and a term pair_term[p], each with its own
    window state, densities d_removal[p] and d_scatter[p], restricted emission and lagged
    emission. Pair p's emission is driven by its cell's flux moment pair_order[p] and deposits
    into that cell's source of the same order. At each node every cell collects its removal, its
    own panel's self-scattering and its sources, and the geometry solves for F there: 0 is a
    point (0D: F = source / diagonal, cell by cell), 1 a slab (zerog.space.slab.node_solve, with
    dx, the S_N half-quadrature s_mu and s_w, its Legendre table, and the end conditions), 2 an
    annular cylinder (zerog.space.cylinder.node_solve: its tracks c_ring, c_len, c_start and
    c_weight, polar cosines and weights in s_mu and s_w, ring areas in dx and its boundary in
    right; isotropic scattering only). The 0D subproblem is one cell whose pairs are its terms,
    all of order 0.

    Inelastic emission is restricted to coarse hats as each panel completes. A hat's row goes to
    coarse_source (cells, orders, coarse) once the march leaves the hat, replacing its lagged
    value; what lands in hats not yet passed stays lagged until the caller's next sweep.

    Each pair's running integral restarts once its block is a window wide. A window then spans at
    most the current block and the previous one, so the subtraction cancels only local magnitudes
    and F keeps its relative accuracy when it falls faster than E.

    mode picks the anisotropic window: 0 is the direct sum, anisotropic_correction; above 0,
    anisotropic terms keep a tree of centred panel moments for separable_correction, which shares
    each knot's cut panel between its two segments if mode is 2 (ANISOTROPY_MODES).

    Every running sum is linear in the F above it, so with F zero above start, marching from start
    with empty sums is the whole march. The block solve uses that for sources that only reach
    below start.

    Where a banded term's probability tables apply (zerog.energy.urr), the node's F splits into one
    F_c per band combination c of weight p_c, each with its own removal, and all fed by one
    scattering source: D_c F_c = p_c (R + sum_c' g_c' F_c'), where g_c is the own panel's
    scattering, so F_c = p_c R / ((1 - A) D_c) with A = sum_c p_c g_c / D_c. The panel above
    takes each band's own products, so running sums are exact. Window edges and moment trees take
    each banded term's self-shielded cross section, sum_c sigma_c F_c / F, which shield returns
    per banded term: (total, elastic, capture, fission) at every node. capture is absorption less
    fission. Bands need one cell whose pairs are its terms.

    Returns the flux moments (cells, flux_orders, nodes), each cell's diagonal, the restricted
    emission (pairs, coarse) and shield. With psi_out of shape (nodes, 2 * directions, cells),
    a slab's cell-average angular fluxes at every node are kept there; a cylinder's are
    (nodes, polar angles, segments).
    """
    n_terms = removal.shape[0]
    n_pairs = pair_term.shape[0]
    n_cells = source.shape[0]
    n = energy.shape[0]
    separable = mode > 0
    shared_cuts = mode == 2
    keep_psi = psi_out.shape[0] == n
    flux = np.zeros((n_cells, flux_orders, n))
    diagonal = np.zeros((n_cells, n))
    running = np.zeros((n_pairs, n))
    pointer = np.zeros(n_pairs, dtype=np.int64)
    block_start = np.zeros(n_pairs, dtype=np.int64)
    previous_total = np.zeros(n_pairs)
    width = np.array([-np.log(a) if a > 0.0 else WIDE_WINDOW for a in alpha])
    # Terms with no elastic scattering, such as the pseudo-terms of orders above zero, add nothing
    # to the window recursion, so they skip it (and their running sums stay zero).
    term_elastic = np.zeros(n_terms, dtype=np.bool_)
    for t in range(n_terms):
        for m in range(n):
            if scatter[t, m] != 0.0:
                term_elastic[t] = True
                break
    for j in range(u_terms.shape[0]):
        term_elastic[u_terms[j]] = True  # band elastic can be nonzero where the smooth one is not
    elastic = np.zeros(n_pairs, dtype=np.bool_)
    for p in range(n_pairs):
        elastic[p] = term_elastic[pair_term[p]]
    restricted = np.zeros(lagged.shape)
    # Anisotropic terms' bottoms and reach, then each pair's slots in the moment state.
    bottom = np.zeros(n_terms)
    term_reach = np.zeros(n_terms, dtype=np.int64)
    active = np.zeros(n_terms, dtype=np.bool_)
    for t in range(n_terms):
        reach = n - 1
        for m in range(n):
            if energy[m] <= cutoff[t]:
                bottom[t] = energy[m]
                reach = m
                break
        # Windows take no panel below reach, and F is zero on every panel above start, so a march
        # starting below reach (an upscatter block's) has no anisotropic part for this term.
        term_reach[t] = reach
        active[t] = cutoff[t] < np.inf and start <= reach
    slot = np.full(n_pairs, -1)
    n_slots = 0
    legendre_slot = np.full(n_pairs, -1)
    n_legendre = 0
    # Light targets in the Legendre form: below their bottom node a window is the fixed range from
    # the bottom up to its edge, so cumulative moments from the grid's top serve every node there.
    light_slot = np.full(n_pairs, -1)
    light_reach = 0
    n_light = 0
    # Panels the moment trees must hold: windows never reach below a term's bottom node.
    tree_panels = 0
    for p in range(n_pairs):
        t = pair_term[p]
        if not elastic[p]:
            continue
        if separable and active[t]:
            # The tree's size follows every anisotropic term, so trees in use keep their layout,
            # but a pair whose Legendre form covers every window never reads or adds to a tree,
            # and gets none: at 244k nodes each is 17 MB, gigabytes over a lattice's pairs.
            tree_panels = max(tree_panels, term_reach[t])
            covered = (
                alpha[t] >= LEGENDRE_MIN_ALPHA
                and legendre_switch[t] > 0.0
                and alpha[t] * legendre_switch[t] >= energy[0]
            )
            if not covered:
                slot[p] = n_slots
                n_slots += 1
        if separable and active[t] and alpha[t] >= LEGENDRE_MIN_ALPHA and legendre_switch[t] > 0.0:
            legendre_slot[p] = n_legendre
            n_legendre += 1
        if (
            separable
            and active[t]
            and alpha[t] < LEGENDRE_MIN_ALPHA
            and legendre_switch[t] >= energy[0]
        ):
            light_slot[p] = n_light
            light_reach = max(light_reach, term_reach[t])
            n_light += 1
    size = moment_tree_size(tree_panels + 1)
    # The Legendre form's running moments per pair (elastic.legendre_panel_moments): the current
    # block's from its top node down to the last panel solved, the whole previous block's, and the
    # window top's from the top of the block holding it down to top_panel, all about each block's
    # top energy. own_a and own_b are panel k - 1's, per unit F there, kept for after the solve.
    order = legendre_b.shape[1] - 1
    n_moments = (order + 1) * (order + 2) // 2
    # Each panel's moments, kept from its solve for the window top's sum, in a ring holding the
    # previous block's start to the node being solved: two windows and two panels at most.
    capacity = 4
    for t in range(n_terms):
        if not (separable and active[t] and alpha[t] >= LEGENDRE_MIN_ALPHA):
            continue
        if not (legendre_switch[t] > 0.0 and term_elastic[t]):
            continue
        far = 0
        for m in range(n):
            limit = energy[m] / (alpha[t] * alpha[t])
            while energy[far] > limit:
                far += 1
            capacity = max(capacity, m - far + 4)
    stored = np.zeros((n_legendre, capacity, n_moments))
    cumulative = np.zeros((n_light, light_reach + 1 if n_light > 0 else 0, n_moments))
    current = np.zeros((n_legendre, n_moments))
    previous = np.zeros((n_legendre, n_moments))
    top_sum = np.zeros((n_legendre, n_moments))
    own_a = np.zeros((n_legendre, n_moments))
    own_b = np.zeros((n_legendre, n_moments))
    own_ready = np.zeros(n_legendre, dtype=np.bool_)
    current_start = np.zeros(n_legendre, dtype=np.int64)
    previous_start = np.full(n_legendre, -1, dtype=np.int64)
    top_block = np.full(n_legendre, -1, dtype=np.int64)
    top_panel = np.zeros(n_legendre, dtype=np.int64)
    # Scratch for the Legendre windows, one row per cell so that cells can run in parallel.
    part_a_all = np.zeros((n_cells, n_moments))
    part_b_all = np.zeros((n_cells, n_moments))
    upper_sum_all = np.zeros((n_cells, n_moments))
    span_sum_all = np.zeros((n_cells, n_moments))
    scratch_all = np.zeros((n_cells, 6 * (order + 1)))
    # Pairs are grouped by cell: cell x holds pairs cell_start[x] .. cell_start[x + 1] - 1.
    cell_start = np.zeros(n_cells + 1, dtype=np.int64)
    for p in range(n_pairs):
        if p > 0 and pair_cell[p] < pair_cell[p - 1]:
            raise ValueError("pairs must be grouped by cell, in increasing cell order")
        cell_start[pair_cell[p] + 1] += 1
    for x in range(n_cells):
        cell_start[x + 1] += cell_start[x]
    binomial = np.zeros((order + 1, order + 1))
    for a in range(order + 1):
        binomial[a, 0] = 1.0
        for b in range(1, a + 1):
            binomial[a, b] = binomial[a - 1, b - 1] + (binomial[a - 1, b] if b < a else 0.0)
    widths = np.log(energy[:-1] / energy[1:])
    trees = np.zeros((n_slots, 2 * size if n_slots > 0 else 0, 4))
    # Bands: each banded term's index, its band cross sections at this node and the one above, and
    # every combination's F there. With bands, pair p is term p of the one cell.
    n_banded = u_terms.shape[0]
    n_comb = u_points.shape[0]
    band_of = np.full(n_terms, -1)
    for j in range(n_banded):
        band_of[u_terms[j]] = j
    scatter = scatter.copy()  # banded nodes take their self-shielded elastic
    shield = np.zeros((n_banded, 4, n if n_banded > 0 else 0))
    for j in range(n_banded):
        t = u_terms[j]
        shield[j, 0] = removal[t]
        shield[j, 1] = scatter[t]
        shield[j, 2] = u_smooth[j, 1]
        shield[j, 3] = u_smooth[j, 2]
    in_now = np.zeros(n_banded, dtype=np.bool_)
    in_before = np.zeros(n_banded, dtype=np.bool_)
    el_now = np.zeros((n_banded, n_comb))
    el_before = np.zeros((n_banded, n_comb))
    tot_now = np.zeros((n_banded, n_comb))
    cap_now = np.zeros((n_banded, n_comb))
    fis_now = np.zeros((n_banded, n_comb))
    f_now = np.zeros(n_comb)
    f_before = np.zeros(n_comb)
    d_band = np.zeros(n_comb)
    g_band = np.zeros(n_comb)
    smooth_k = np.zeros(4)
    # Each cell's node equation: lhs F = rhs in 0D; in space its removal, own scattering and
    # sources of every order.
    lhs = np.zeros(n_cells)
    rhs = np.zeros(n_cells)
    sig_cell = np.zeros(n_cells)
    own_cell = np.zeros(n_cells)
    higher = np.zeros((max(flux_orders - 1, p_table.shape[0] - 1), n_cells))
    n_dir = s_mu.shape[0]
    if geometry == 2:
        psi_node = np.zeros((n_dir, c_ring.shape[0]))
    else:
        psi_node = np.zeros((2 * n_dir, n_cells))
    moments_node = np.zeros((flux_orders, n_cells))
    guess = np.zeros(n_cells)
    # The node above start only sets the band state, which the panel down to start needs.
    for k in range(max(start - 1, 0), n):
        # Band state at node k: which tables apply, and every combination's cross sections.
        any_now = False
        for j in range(n_banded):
            in_before[j] = in_now[j]
            for c in range(n_comb):
                el_before[j, c] = el_now[j, c]
            in_now[j] = in_range(u_energy, u_start, j, energy[k])
            t = u_terms[j]
            if in_now[j]:
                any_now = True
                for q in range(4):
                    smooth_k[q] = u_smooth[j, q, k]
                for c in range(n_comb):
                    xs = band_xs(
                        u_energy,
                        u_start,
                        u_bands,
                        u_cdf,
                        u_elastic,
                        u_fission,
                        u_capture,
                        u_multiply,
                        u_rule,
                        j,
                        energy[k],
                        u_points[c, j],
                        smooth_k,
                    )
                    el_now[j, c] = xs[0]
                    cap_now[j, c] = xs[1]
                    fis_now[j, c] = xs[2]
                # Scale each reaction so the points' mean is the exact mean over r.
                exact = band_mean(
                    u_energy,
                    u_start,
                    u_bands,
                    u_cdf,
                    u_elastic,
                    u_fission,
                    u_capture,
                    u_multiply,
                    u_rule,
                    j,
                    energy[k],
                    smooth_k,
                )
                means = np.zeros(3)
                for c in range(n_comb):
                    means[0] += u_weights[c] * el_now[j, c]
                    means[1] += u_weights[c] * cap_now[j, c]
                    means[2] += u_weights[c] * fis_now[j, c]
                for c in range(n_comb):
                    if means[0] > 0.0 and exact[0] > 0.0:
                        el_now[j, c] *= exact[0] / means[0]
                    if means[1] > 0.0 and exact[1] > 0.0:
                        cap_now[j, c] *= exact[1] / means[1]
                    if means[2] > 0.0 and exact[2] > 0.0:
                        fis_now[j, c] *= exact[2] / means[2]
                    tot_now[j, c] = el_now[j, c] + cap_now[j, c] + fis_now[j, c] + smooth_k[3]
            else:
                for c in range(n_comb):
                    el_now[j, c] = scatter[t, k]
                    tot_now[j, c] = removal[t, k]
                    cap_now[j, c] = u_smooth[j, 1, k]
                    fis_now[j, c] = u_smooth[j, 2, k]
        if k < start:
            continue
        banded = any_now
        for j in range(n_banded):
            if in_before[j]:
                banded = True
        if banded:
            for c in range(n_comb):
                d_band[c] = 0.0
                g_band[c] = 0.0
        common_own = 0.0
        for x in range(n_cells):
            lhs[x] = streaming
            rhs[x] = source[x, k]
            sig_cell[x] = streaming
            own_cell[x] = 0.0
        for x in prange(n_cells):
            part_a = part_a_all[x]
            part_b = part_b_all[x]
            upper_sum = upper_sum_all[x]
            span_sum = span_sum_all[x]
            scratch = scratch_all[x]
            for p in range(cell_start[x], cell_start[x + 1]):
                t = pair_term[p]
                x = pair_cell[p]
                cell_flux = flux[x, 0]
                jt = band_of[t]
                # A banded term takes the band path where its tables apply at this node or the last.
                split = banded and jt >= 0 and (in_now[jt] or in_before[jt])
                if split:
                    for c in range(n_comb):
                        d_band[c] += d_removal[p] * tot_now[jt, c]
                else:
                    lhs[x] += d_removal[p] * removal[t, k]
                    sig_cell[x] += d_removal[p] * removal[t, k]
                if k == 0 or not elastic[p]:
                    continue
                sigma = scatter[t]
                w = weights[k - 1]
                if k > 1 and energy[k - 1] <= alpha[t] * energy[block_start[p]]:
                    previous_total[p] = running[p, k - 1]
                    running[p, k - 1] = 0.0
                    block_start[p] = k - 1
                i = 1.0 / energy[k - 1]
                if split:
                    panel = 0.0
                    for c in range(n_comb):
                        panel += f_before[c] * (el_before[jt, c] * w[0] + el_now[jt, c] * w[2])
                    known = running[p, k - 1] + i * panel
                else:
                    panel = cell_flux[k - 1] * (sigma[k - 1] * w[0] + sigma[k] * w[2])
                    known = running[p, k - 1] + i * panel
                own = i * (sigma[k - 1] * w[1] + sigma[k] * w[3]) if not split else 0.0
                factor = energy[k] / (1.0 - alpha[t])
                window = known
                if alpha[t] > 0.0:
                    edge = energy[k] / alpha[t]
                    if edge < energy[0]:
                        j = pointer[p]
                        while energy[j + 1] >= edge:
                            j += 1
                        pointer[p] = j
                        # running[p, j] may belong to the previous block, which still holds
                        # its values below the node where it ended.
                        part = _edge_integral(energy, sigma, cell_flux, running[p], j, edge)
                        window += -part if j >= block_start[p] else previous_total[p] - part
                    else:
                        window += previous_total[p]
                ls = legendre_slot[p]
                if ls >= 0 and k > 1 and energy[k - 1] <= alpha[t] * energy[current_start[ls]]:
                    for q in range(n_moments):
                        previous[ls, q] = current[ls, q]
                        current[ls, q] = 0.0
                    previous_start[ls] = current_start[ls]
                    current_start[ls] = k - 1
                if (
                    ls >= 0
                    and energy[k] / alpha[t] <= legendre_switch[t]
                    and energy[pointer[p]] > cutoff[t]
                ):
                    extra, extra_own = _legendre_window(
                        energy,
                        widths,
                        k,
                        sigma,
                        cell_flux,
                        alpha[t],
                        pointer[p],
                        term_reach[t],
                        current_start[ls],
                        previous_start[ls],
                        current[ls],
                        previous[ls],
                        top_sum[ls],
                        top_block[ls : ls + 1],
                        top_panel[ls : ls + 1],
                        own_a[ls],
                        own_b[ls],
                        stored[ls],
                        legendre_b,
                        tables[t],
                        tables[t + 1],
                        table_energy,
                        binomial,
                        part_a,
                        part_b,
                        upper_sum,
                        span_sum,
                        scratch,
                    )
                    own_ready[ls] = k - 1 < term_reach[t]
                    window += extra
                    own += extra_own
                elif light_slot[p] >= 0 and k > term_reach[t]:
                    extra = _light_window(
                        energy,
                        widths,
                        k,
                        sigma,
                        cell_flux,
                        alpha[t],
                        pointer[p],
                        term_reach[t],
                        cumulative[light_slot[p]],
                        legendre_b,
                        tables[t],
                        tables[t + 1],
                        table_energy,
                        binomial,
                        part_a,
                        part_b,
                        span_sum,
                        scratch,
                    )
                    window += extra
                elif slot[p] >= 0 and energy[pointer[p]] > cutoff[t]:
                    extra, extra_own = separable_correction(
                        energy,
                        k,
                        sigma,
                        cell_flux,
                        alpha[t],
                        pointer[p],
                        bottom[t],
                        widths,
                        trees[slot[p]],
                        size,
                        t,
                        tables,
                        table_energy,
                        points,
                        mu,
                        pdf,
                        shared_cuts,
                    )
                    window += extra
                    own += extra_own
                elif active[t] and energy[pointer[p]] > cutoff[t]:
                    extra, extra_own, mean = anisotropic_correction(
                        energy,
                        k,
                        sigma,
                        cell_flux,
                        alpha[t],
                        width[t],
                        pointer[p],
                        energy[k] / alpha[t] if alpha[t] > 0.0 else np.inf,
                        cutoff[t],
                        t,
                        tables,
                        table_energy,
                        points,
                        mu,
                        pdf,
                        peak,
                    )
                    window += extra
                    own += extra_own
                    if (
                        alpha[t] > 0.0
                        and energy[k] / alpha[t] < energy[0]
                        and energy[k] > cutoff[t]
                    ):
                        # The whole window is on the grid and above the cutoff, so this should
                        # vanish. A window crossing either is truly cut short; see the kernel.
                        own -= mean * sigma[k]
                if split:
                    # own holds the anisotropic part only, taken as common to every band.
                    for c in range(n_comb):
                        band_own = i * (el_before[jt, c] * w[1] + el_now[jt, c] * w[3]) + own
                        g_band[c] += d_scatter[p] * factor * band_own
                elif banded:
                    common_own += d_scatter[p] * factor * own
                else:
                    lhs[x] -= d_scatter[p] * factor * own
                    own_cell[x] += d_scatter[p] * factor * own
                rhs[x] += d_scatter[p] * factor * window
                running[p, k] = known  # completed below, once F[k] is known
        m = node_m[k]
        theta = node_theta[k]
        for x in range(n_cells):
            rhs[x] += (1.0 - theta) * coarse_source[x, 0, m] / hat[m] + theta * coarse_source[
                x, 0, m + 1
            ] / hat[m + 1]
            for ell in range(1, coarse_source.shape[1]):
                higher[ell - 1, x] = (1.0 - theta) * coarse_source[x, ell, m] / hat[
                    m
                ] + theta * coarse_source[x, ell, m + 1] / hat[m + 1]
        if banded:
            coupling = 0.0
            for c in range(n_comb):
                d_band[c] += lhs[0]
                g_band[c] += common_own
                coupling += u_weights[c] * g_band[c] / d_band[c]
            shared = rhs[0] / (1.0 - coupling)
            total = 0.0
            for c in range(n_comb):
                f_now[c] = u_weights[c] * shared / d_band[c]
                total += f_now[c]
            flux[0, 0, k] = total
            # The effective diagonal, whatever the source; a band at or below zero is reported.
            inverse = 0.0
            lowest = d_band[0]
            for c in range(n_comb):
                inverse += u_weights[c] / d_band[c]
                lowest = min(lowest, d_band[c])
            diagonal[0, k] = (1.0 - coupling) / inverse
            if lowest <= 0.0:
                diagonal[0, k] = min(diagonal[0, k], lowest)
            for j in range(n_banded):
                if not in_now[j]:
                    continue
                t = u_terms[j]
                sums = np.zeros(4)
                for c in range(n_comb):
                    sums[0] += tot_now[j, c] * f_now[c]
                    sums[1] += el_now[j, c] * f_now[c]
                    sums[2] += cap_now[j, c] * f_now[c]
                    sums[3] += fis_now[j, c] * f_now[c]
                if total != 0.0:
                    for q in range(4):
                        shield[j, q, k] = sums[q] / total
                    scatter[t, k] = shield[j, 1, k]
        elif geometry == 0:
            for x in range(n_cells):
                diagonal[x, k] = lhs[x]
                flux[x, 0, k] = rhs[x] / lhs[x]
            for c in range(n_comb):
                f_now[c] = u_weights[c] * flux[0, 0, k]
        else:
            # The last node's F starts the source iteration; zeros take the infinite medium's.
            for x in range(n_cells):
                guess[x] = flux[x, 0, k - 1] if k > start else 0.0
                diagonal[x, k] = sig_cell[x] - own_cell[x]
            if geometry == 1:
                node_solve(
                    sig_cell,
                    own_cell,
                    rhs,
                    higher,
                    dx,
                    s_mu,
                    s_w,
                    p_table,
                    left,
                    right,
                    guess,
                    psi_node,
                    moments_node,
                )
            else:
                cylinder_solve(
                    sig_cell,
                    own_cell,
                    rhs,
                    c_ring,
                    c_len,
                    c_start,
                    c_weight,
                    s_mu,
                    s_w,
                    dx,
                    right,
                    guess,
                    psi_node,
                    moments_node[0],
                )
            for x in range(n_cells):
                for ell in range(flux_orders):
                    flux[x, ell, k] = moments_node[ell, x]
            if keep_psi:
                for r in range(psi_node.shape[0]):
                    for c in range(psi_node.shape[1]):
                        psi_out[k, r, c] = psi_node[r, c]
        if k > 0 and values.shape[0] > 0:
            hat_p = panel_m[k - 1]
            w = rates[k - 1]
            for x in prange(n_cells):
                part_a = part_a_all[x]
                part_b = part_b_all[x]
                upper_sum = upper_sum_all[x]
                span_sum = span_sum_all[x]
                scratch = scratch_all[x]
                for p in range(cell_start[x], cell_start[x + 1]):
                    sigma = emission[pair_term[p]]
                    driving = flux[pair_cell[p], pair_order[p]]
                    rate = sigma[k - 1] * (w[0] * driving[k - 1] + w[1] * driving[k]) + sigma[k] * (
                        w[2] * driving[k - 1] + w[3] * driving[k]
                    )
                    restricted[p, hat_p] += rate * panel_share[k - 1]
                    restricted[p, hat_p + 1] += rate * (1.0 - panel_share[k - 1])
            if k == coarse_index[hat_p + 1]:
                # Hat hat_p is complete: send its emission, less what the lagged pass already sent.
                for x in prange(n_cells):
                    part_a = part_a_all[x]
                    part_b = part_b_all[x]
                    upper_sum = upper_sum_all[x]
                    span_sum = span_sum_all[x]
                    scratch = scratch_all[x]
                    for p in range(cell_start[x], cell_start[x + 1]):
                        t = pair_term[p]
                        change = d_scatter[p] * (restricted[p, hat_p] - lagged[p, hat_p])
                        row_start = starts[t, hat_p]
                        target = coarse_source[pair_cell[p], pair_order[p]]
                        for c in range(first[t, hat_p], last[t, hat_p]):
                            target[c] += change * values[row_start + c - first[t, hat_p]]
        if k > 0:
            for x in prange(n_cells):
                part_a = part_a_all[x]
                part_b = part_b_all[x]
                upper_sum = upper_sum_all[x]
                span_sum = span_sum_all[x]
                scratch = scratch_all[x]
                for p in range(cell_start[x], cell_start[x + 1]):
                    if not elastic[p]:
                        continue
                    t = pair_term[p]
                    cell_flux = flux[pair_cell[p], 0]
                    sigma = scatter[t]
                    w = weights[k - 1]
                    jt = band_of[t]
                    if banded and jt >= 0 and (in_now[jt] or in_before[jt]):
                        panel = 0.0
                        for c in range(n_comb):
                            panel += f_now[c] * (el_before[jt, c] * w[1] + el_now[jt, c] * w[3])
                        running[p, k] += panel / energy[k - 1]
                    else:
                        running[p, k] += (
                            cell_flux[k] * (sigma[k - 1] * w[1] + sigma[k] * w[3]) / energy[k - 1]
                        )
                    # Windows of nodes below alpha * switch take the Legendre form, and those above
                    # reach no panel below it, so the tree stops there.
                    if (
                        slot[p] >= 0
                        and k - 1 < tree_panels
                        and (legendre_slot[p] < 0 or energy[k - 1] > alpha[t] * legendre_switch[t])
                    ):
                        moment_tree_add(
                            trees[slot[p]], size, energy, sigma, cell_flux, moment_weights, k - 1
                        )
                    lt = light_slot[p]
                    if lt >= 0 and energy[k - 1] > bottom[t]:
                        for q in range(n_moments):
                            part_a[q] = 0.0
                            part_b[q] = 0.0
                        legendre_panel_moments(
                            energy,
                            sigma,
                            k - 1,
                            widths[k - 1],
                            energy[k - 1],
                            energy[k],
                            bottom[t],
                            0.0,
                            legendre_b,
                            tables[t],
                            tables[t + 1],
                            table_energy,
                            part_a,
                            part_b,
                            scratch,
                        )
                        for q in range(n_moments):
                            cumulative[lt, k, q] = (
                                cumulative[lt, k - 1, q]
                                + cell_flux[k - 1] * part_a[q]
                                + cell_flux[k] * part_b[q]
                            )
                    ls = legendre_slot[p]
                    if ls >= 0 and k - 1 < term_reach[t]:
                        # Banded terms' sigma at k changed with the solve, so their panel is redone.
                        if not own_ready[ls] or (jt >= 0 and banded):
                            for q in range(n_moments):
                                own_a[ls, q] = 0.0
                                own_b[ls, q] = 0.0
                            legendre_panel_moments(
                                energy,
                                sigma,
                                k - 1,
                                widths[k - 1],
                                energy[k - 1],
                                energy[k],
                                2.0 * alpha[t] / (1.0 - alpha[t]) * energy[current_start[ls]],
                                -(1.0 + alpha[t]) / (1.0 - alpha[t]),
                                legendre_b,
                                tables[t],
                                tables[t + 1],
                                table_energy,
                                own_a[ls],
                                own_b[ls],
                                scratch,
                            )
                        ring = (k - 1) % capacity
                        for q in range(n_moments):
                            value = cell_flux[k - 1] * own_a[ls, q] + cell_flux[k] * own_b[ls, q]
                            stored[ls, ring, q] = value
                            current[ls, q] += value
                        own_ready[ls] = False
        for c in range(n_comb):
            f_before[c] = f_now[c]
    return flux, diagonal, restricted, shield


# Cached, but Numba's cache only notices changes to this file, and a cached _march would keep
# running an old callee from elastic.py, urr.py or space/; _forget_stale_march drops it when they
# change. Compiled serially, prange is range. A parallel build (parallel=True, prange over cells)
# was 5 times slower on a 9-cell pin cell: each cell's work at a node is microseconds, less than
# starting a parallel region, which the march does four times per node. Parallelism belongs
# outside the march (independent cases, or batched modes).
_march = njit(error_model="numpy", cache=True)(_march_py)


def _forget_stale_march():
    """Delete _march's cached machine code if a file it inlines or calls has changed since it was
    cached, so Numba compiles it afresh; a hash of those files is kept beside the cache."""
    import hashlib
    from pathlib import Path

    from zerog.energy import elastic, urr
    from zerog.space import cylinder, slab

    digest = hashlib.sha256()
    for module in (elastic, urr, slab, cylinder):
        digest.update(Path(module.__file__).read_bytes())
    try:
        folder = Path(_march._cache._cache_path)
        stamp = folder / "subproblem._march.deps"
        if stamp.exists() and stamp.read_text() == digest.hexdigest():
            return
        for path in folder.glob("subproblem._march-*"):
            path.unlink()
        folder.mkdir(parents=True, exist_ok=True)
        stamp.write_text(digest.hexdigest())
    except (AttributeError, OSError):
        pass  # no cache to keep (read-only install or another Numba): it compiles each run


_forget_stale_march()


@njit
def _lagged_source(
    d_scatter, lagged, starts, first, last, values, pair_term, pair_cell, pair_order, target
):
    """Add each pair's lagged hat emission, through its term's rows, into target[cell, order]."""
    for p in range(lagged.shape[0]):
        t = pair_term[p]
        out = target[pair_cell[p], pair_order[p]]
        for j in range(lagged.shape[1]):
            change = d_scatter[p] * lagged[p, j]
            if change == 0.0:
                continue  # block marches lag nothing above the block
            for c in range(first[t, j], last[t, j]):
                out[c] += change * values[starts[t, j] + c - first[t, j]]


def upscatter_block(kernels):
    """The first coarse hat of the block solved by Krylov, and the fine node its rows reach up to.

    The block starts at the highest hat whose row puts more than UPSCATTER_SHARE of itself above
    its upper neighbour, which only thermal scattering does, and runs to the bottom. None if no
    row reaches up.
    """
    n = kernels.coarse.shape[0]
    filled = kernels.last > kernels.first
    upward = filled & (kernels.first < np.arange(n)[None, :] - 1)
    # Inelastic rows can leave round-off above their neighbour (1e-11 of a row, in Pu239's), which
    # lagged sweeps handle; only a real share of a row going up needs the block.
    for t, j in zip(*np.nonzero(upward), strict=True):
        a = kernels.starts[t, j]
        row = kernels.values[a : a + kernels.last[t, j] - kernels.first[t, j]]
        above = np.abs(row[: j - 1 - kernels.first[t, j]]).sum()
        if above <= UPSCATTER_SHARE * np.abs(row).sum():
            upward[t, j] = False
    if not upward.any():
        return None
    first_hat = int(np.nonzero(upward.any(axis=0))[0].min())
    reach = int(kernels.first[:, first_hat:][filled[:, first_hat:]].min())
    # Nodes in interval m take a share of hat m + 1, so a deposit in hat reach drives F from the
    # top of interval reach - 1.
    return first_hat, int(kernels.coarse_index[max(reach - 1, 0)])


@dataclass(frozen=True)
class Space:
    """Cells and their geometry for a spatial march. geometry is 0 (point: cells are independent
    0D problems), 1 (slab) or 2 (annular cylinder). pair_term, pair_cell and pair_order describe
    each pair (_march); the slab's dx (cm), S_N half-quadrature mu and w, Legendre table, and end
    conditions (zerog.space.slab.VACUUM or REFLECTIVE) are as zerog.space.slab.node_solve takes
    them.
    flux_orders is the number of flux moments kept per cell."""

    n_cells: int
    pair_term: np.ndarray
    pair_cell: np.ndarray
    pair_order: np.ndarray
    geometry: int = 0
    dx: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mu: np.ndarray = field(default_factory=lambda: np.zeros(0))
    w: np.ndarray = field(default_factory=lambda: np.zeros(0))
    p_table: np.ndarray = field(default_factory=lambda: np.zeros((1, 0)))
    left: int = 0
    right: int = 0
    flux_orders: int = 1
    # A cylinder's tracks (zerog.space.cylinder.tracks); its polar angles go in mu and w, its ring
    # areas in dx and its boundary in right.
    c_ring: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    c_len: np.ndarray = field(default_factory=lambda: np.zeros(0))
    c_start: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))
    c_weight: np.ndarray = field(default_factory=lambda: np.zeros(0))


def point_space(n_terms):
    """The 0D subproblem's space: one cell whose pairs are its terms, of order 0."""
    return Space(
        1,
        np.arange(n_terms, dtype=np.int64),
        np.zeros(n_terms, dtype=np.int64),
        np.zeros(n_terms, dtype=np.int64),
    )


def march(ops, removal, scatter, streaming, source, lagged, start=0, anisotropy="separable"):
    """One march from node start with lagged hat emission (terms, coarse nodes): (flux, diagonal,
    restricted emission, shield). removal is (terms) and scatter (terms, 1), as solve_energy takes
    them; F is zero above start, and source must be too."""
    removal = np.asarray(removal, dtype=float)
    scatter = np.asarray(scatter, dtype=float)
    source = np.asarray(source, dtype=float)
    space = point_space(removal.shape[0])
    flux, diagonal, restricted, shield = space_march(
        ops, space, removal, scatter[:, 0], streaming, source[None, :], lagged, start, anisotropy
    )
    return flux[0, 0], diagonal[0], restricted, shield


def space_march(
    ops,
    space,
    d_removal,
    d_scatter,
    streaming,
    source,
    lagged,
    start=0,
    anisotropy="separable",
    psi=None,
):
    """One march over space's pairs: d_removal and d_scatter are per pair, source (cells,
    energies) and lagged (pairs, coarse nodes). Returns (flux moments (cells, orders, energies),
    diagonal (cells, energies), restricted emission (pairs, coarse), shield). psi, if given as
    (energies, 2 * directions, cells), receives a slab's cell-average angular fluxes, or as
    (energies, polar angles, segments) a cylinder's segment averages."""
    kernels = ops.inelastic
    n_coarse = kernels.coarse.shape[0]
    d_removal = np.asarray(d_removal, dtype=float)
    d_scatter = np.asarray(d_scatter, dtype=float)
    lagged = np.asarray(lagged, dtype=float)
    coarse_source = np.zeros((space.n_cells, space.flux_orders, n_coarse))
    _lagged_source(
        d_scatter,
        lagged,
        kernels.starts,
        kernels.first,
        kernels.last,
        kernels.values,
        space.pair_term,
        space.pair_cell,
        space.pair_order,
        coarse_source,
    )
    return _march(
        ops.energy,
        ops.removal,
        ops.scatter,
        ops.alpha,
        ops.emission_weights,
        d_removal,
        d_scatter,
        float(streaming),
        np.asarray(source, dtype=float),
        ops.angle.tables,
        ops.angle.table_energy,
        ops.angle.points,
        ops.angle.mu,
        ops.angle.pdf,
        ops.angle.cutoff,
        ops.angle.peak,
        ops.angle.legendre_b,
        ops.angle.legendre_switch,
        ops.rate_weights,
        kernels.emission,
        kernels.hat,
        kernels.coarse_index,
        ops.panel_m,
        ops.panel_share,
        ops.node_m,
        ops.node_theta,
        kernels.starts,
        kernels.first,
        kernels.last,
        kernels.values,
        lagged,
        coarse_source,
        ANISOTROPY_MODES[anisotropy],
        ops.moment_weights,
        start,
        ops.urr.terms,
        ops.urr.start,
        ops.urr.bands,
        ops.urr.energy,
        ops.urr.cdf,
        ops.urr.elastic,
        ops.urr.fission,
        ops.urr.capture,
        ops.urr.multiply,
        ops.urr.rule,
        ops.urr.smooth,
        ops.urr.points,
        ops.urr.weights,
        space.pair_term,
        space.pair_cell,
        space.pair_order,
        space.geometry,
        space.dx,
        space.mu,
        space.w,
        space.p_table,
        space.left,
        space.right,
        space.c_ring,
        space.c_len,
        space.c_start,
        space.c_weight,
        space.flux_orders,
        np.zeros((0, 0, 0)) if psi is None else psi,
    )


def solve_energy(
    ops,
    removal,
    scatter,
    streaming,
    source,
    anisotropy="separable",
    initial=None,
    max_sweeps=None,
):
    """Solve for F. removal is (terms), scatter is (terms, orders), source is (energies).

    anisotropy is "separable" (elastic.separable_correction), "tree" (the same with quadrature of f
    on both sides of every cut, decision 008) or "direct", the oracle's direct sum.
    initial is a first guess of the lagged inelastic emission, (terms, coarse nodes) as
    zerog.energy.inelastic.restrict gives it, such as that of a previous flux; zero by default.

    Each sweep marches the whole grid with the emission of hats not yet passed lagged. Hats above
    the upscatter block then take the sweep's emission. Hats in the block take the exact solution
    of their own lagged problem given the rest, by GMRES on the lagged emission, with marches from
    the block's top as the operator: a march is Gauss-Seidel, so this is GMRES preconditioned by
    the downward sweep. Sweeps end when one reproduces the emission it was given.
    """
    if max_sweeps is not None and int(max_sweeps) < 1:
        raise ValueError(f"max_sweeps must be at least 1, not {max_sweeps}")
    if anisotropy not in ANISOTROPY_MODES:
        raise ValueError(f"anisotropy must be one of {list(ANISOTROPY_MODES)}, not {anisotropy!r}")
    removal = np.asarray(removal, dtype=float)
    scatter = np.asarray(scatter, dtype=float)
    source = np.asarray(source, dtype=float)
    n_terms, n = ops.removal.shape
    if scatter.ndim == 2 and scatter.shape[0] == n_terms and scatter.shape[1] > 1:
        orders = scatter.shape[1] - 1
        if ops.extended is None or orders > ops.orders:
            raise ValueError(f"scatter has {orders} orders above zero, ops holds {ops.orders}")
        if removal.shape != (n_terms,) or source.shape != (n,):
            raise ValueError(f"shape: removal {removal.shape} and source {source.shape}")
        # Pseudo-terms, order by order, after the terms: no removal, each order's density.
        padded = np.zeros((n_terms, ops.orders + 1))
        padded[:, : orders + 1] = scatter
        d_removal = np.concatenate([removal, np.zeros(n_terms * ops.orders)])
        d_scatter = padded.T.ravel()[:, None]
        start = None
        if initial is not None:
            initial = np.asarray(initial, dtype=float)
            if initial.shape[0] == d_removal.shape[0]:
                start = initial
            else:
                start = np.zeros((d_removal.shape[0], ops.extended.inelastic.coarse.shape[0]))
                start[:n_terms] = initial
        return solve_energy(
            ops.extended, d_removal, d_scatter, streaming, source, anisotropy, start, max_sweeps
        )
    if removal.shape != (n_terms,) or scatter.shape != (n_terms, 1) or source.shape != (n,):
        raise ValueError(
            f"shape: removal {removal.shape}, scatter {scatter.shape} and source {source.shape} "
            f"do not fit {n_terms} terms and {n} energies"
        )
    flux, diagonal, count, applications, shield, converged, emission = sweeps(
        ops,
        point_space(n_terms),
        removal,
        scatter[:, 0],
        streaming,
        source[None, :],
        anisotropy,
        initial,
        max_sweeps,
    )
    return EnergySolution(flux[0, 0], diagonal[0], count, applications, shield, converged, emission)


def sweeps(
    ops,
    space,
    d_removal,
    d_scatter,
    streaming,
    source,
    anisotropy="separable",
    initial=None,
    max_sweeps=None,
    psi=None,
):
    """solve_energy's sweeps over space's pairs (space_march), for one cell or many.

    Returns (flux moments, diagonal, sweeps, block marches, shield, converged, emission), with
    emission the lagged hat emission the next sweep would take, (pairs, coarse). psi, if given,
    receives the last sweep's angular fluxes (space_march).
    """
    kernels = ops.inelastic
    n_coarse = kernels.coarse.shape[0]
    n_pairs = space.pair_term.shape[0]
    if n_pairs and space.pair_term.max() >= ops.removal.shape[0]:
        raise ValueError(
            f"pairs reach term {space.pair_term.max()}, ops hold {ops.removal.shape[0]}: orders "
            "above zero need the extended operators"
        )
    if ops.urr.terms.shape[0] and (space.geometry != 0 or space.n_cells > 1):
        raise ValueError("probability tables need the one-cell 0D problem (decision 011)")
    lagged = np.zeros((n_pairs, n_coarse))
    if initial is not None:
        lagged = np.array(initial, dtype=float)
        if lagged.shape != (n_pairs, n_coarse):
            raise ValueError(f"shape: initial {lagged.shape} must be {(n_pairs, n_coarse)}")

    def sweep(source, lagged, start, psi=None):
        return space_march(
            ops, space, d_removal, d_scatter, streaming, source, lagged, start, anisotropy, psi
        )

    block = upscatter_block(kernels) if kernels.values.shape[0] > 0 else None
    applications = 0
    limit = MAX_SWEEPS if max_sweeps is None else min(int(max_sweeps), MAX_SWEEPS)
    for count in range(1, limit + 1):
        flux, diagonal, restricted, shield = sweep(source, lagged, 0, psi)
        scale = np.abs(restricted).max()
        if (
            kernels.values.shape[0] == 0
            or np.abs(restricted - lagged).max() <= ops.sweep_tolerance * scale
        ):
            return flux, diagonal, count, applications, shield, True, restricted
        if block is None:
            lagged = restricted
            if count == limit and max_sweeps is not None:
                return flux, diagonal, count, applications, shield, False, lagged
            continue
        first_hat, start = block
        zero = np.zeros(source.shape)
        shape = (n_pairs, n_coarse - first_hat)

        def apply(v, first_hat=first_hat, start=start, zero=zero, shape=shape):
            x = np.zeros((n_pairs, n_coarse))
            x[:, first_hat:] = v.reshape(shape)
            out = sweep(zero, x, start)[2]
            return v - out[:, first_hat:].ravel()

        # The sweep gave r = G x + b; the block's own problem is (I - G_bb) dx = r_b - x_b.
        rhs = (restricted[:, first_hat:] - lagged[:, first_hat:]).ravel()
        # The outer test is SWEEP_TOLERANCE * scale on each entry. A 2-norm bound bounds every
        # entry, so a tenth of it leaves the outer test to the other hats; a bound scaled by
        # sqrt(entries) would not, and the outer sweeps would never pass.
        # A relative stop as well keeps GMRES off its round-off floor; what it leaves is a smaller
        # right-hand side for the next sweep's block solve.
        tolerance = 0.1 * ops.sweep_tolerance * scale
        change, used = solve(
            apply, rhs, atol=tolerance, rtol=BLOCK_RTOL, max_iterations=BLOCK_RESTARTS
        )
        applications += used
        updated = restricted.copy()
        updated[:, first_hat:] = lagged[:, first_hat:] + change.reshape(shape)
        lagged = updated
        if count == limit and max_sweeps is not None:
            return flux, diagonal, count, applications, shield, False, lagged
    raise RuntimeError(f"inelastic sweeps did not converge in {MAX_SWEEPS}")
