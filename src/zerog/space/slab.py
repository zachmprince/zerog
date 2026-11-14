"""One-group slab transport at one energy node, as the energy march solves each node in space.

At node k the march gives each cell x its removal sigma[x] (1/cm), its own panel's implicit
self-scattering coefficient own[x] (the scattering into node k per unit F(x, k), also 1/cm), an
isotropic source s0[x] and order-l sources s[l, x] for l >= 1, all per unit lethargy as F is.
The node's transport problem is then, with psi the angular flux per unit lethargy,

    mu dpsi/dx + sigma psi = 1/2 [own phi_0 + s0 + sum_l (2l + 1) P_l(mu) s_l],

where phi_l = int P_l(mu) psi dmu. A source per order follows the subproblem's convention: the
march's emission of order l carries no (2l + 1) / 2, which is applied here.

Space is step characteristics on cells of width dx with flat sources, angle is double-Gauss S_N
(Gauss-Legendre on each half range), and either end is vacuum or reflective. Full-range Gauss
converges only at second order in a slab, whose angular flux has a kink at mu = 0 wherever
there is an interface or a vacuum end: S_16 was 9% off a bare slab of optical thickness 0.1,
which double-Gauss S_16 gets within 0.2% and S_64 within 1e-7. The self-scattering is iterated
(source iteration) from the infinite-medium guess, which is exact for a uniform reflected slab,
to a change in phi_0 below NODE_TOLERANCE of its largest value over the cells, so deeply
depressed cells converge in absolute terms; failing to converge raises.
Everything here is Numba-compilable on flat arrays, so the march inlines it.
"""

import numpy as np
from numba import njit

VACUUM = 0
REFLECTIVE = 1
NODE_TOLERANCE = 1e-13  # on the change in phi_0 per source iteration, relative to its largest
NODE_ITERATIONS = 1000
# Fluxes this small are denormal or near it (seen at 1e-318 in Krylov vectors of the thermal
# block), where no relative test can pass: a change below this is converged.
TINY = 1e-280
# Below this optical width a cell is treated as void: psi grows by q * path, the tau -> 0 limit.
THIN = 1e-10


def quadrature(n):
    """The positive half of double-Gauss S_N, n / 2 Gauss-Legendre points on (0, 1): cosines,
    largest first, and weights summing to one, so phi = sum_m w_m (psi(mu_m) + psi(-mu_m)).
    n must be even."""
    if n < 2 or n % 2:
        raise ValueError(f"S_N order must be even and at least 2, not {n}")
    x, w = np.polynomial.legendre.leggauss(n // 2)
    return (0.5 * (x + 1.0))[::-1].copy(), (0.5 * w)[::-1].copy()


def legendre_table(mu, orders):
    """P_l(mu_m) for l = 0 .. orders, as (orders + 1, directions)."""
    table = np.zeros((orders + 1, mu.shape[0]))
    table[0] = 1.0
    if orders >= 1:
        table[1] = mu
    for ell in range(2, orders + 1):
        table[ell] = ((2 * ell - 1) * mu * table[ell - 1] - (ell - 1) * table[ell - 2]) / ell
    return table


@njit(cache=True, error_model="numpy")
def _pass(sigma, q, optical, absorbed, path, inflow, forward, psi_out, row):
    """One step-characteristic pass in one direction; returns the outgoing angular flux.

    q is the angular source density per cell, optical and absorbed each cell's optical width in
    this direction and 1 - its transmission, path its width over |mu|. With row >= 0, cell
    averages go to psi_out[row]. A void cell (optical below THIN) takes the tau -> 0 limit.
    """
    n = sigma.shape[0]
    psi = inflow
    for step in range(n):
        i = step if forward else n - 1 - step
        if optical[i] < THIN:
            if row >= 0:
                psi_out[row, i] = psi + 0.5 * q[i] * path[i]
            psi += q[i] * path[i]
            continue
        omt = absorbed[i]
        s = q[i] / sigma[i]
        if row >= 0:
            psi_out[row, i] = s + (psi - s) * omt / optical[i]
        psi = psi * (1.0 - omt) + s * omt
    return psi


@njit(cache=True, error_model="numpy")
def node_solve(sigma, own, s0, s, dx, mu, w, p_table, left, right, guess, psi, moments):
    """Solve the node's slab problem. Returns the source iterations taken.

    s is (orders, cells) for l = 1 .. orders, possibly empty. guess is phi_0 to start from (cells),
    overwritten with the solution. psi (2 * directions, cells) receives cell-average angular
    fluxes, +mu_m in row m and -mu_m in row directions + m. moments (L + 1, cells) receives
    phi_l for l = 0 .. L, L at most p_table's orders.
    """
    n = sigma.shape[0]
    n_dir = mu.shape[0]
    n_src = s.shape[0]
    q_plus = np.zeros(n)
    q_minus = np.zeros(n)
    phi = guess
    if np.all(phi == 0.0):
        for i in range(n):
            removal = sigma[i] - own[i]
            phi[i] = s0[i] / removal if removal > 0.0 else 0.0
    r_left = 1.0 if left == REFLECTIVE else 0.0
    r_right = 1.0 if right == REFLECTIVE else 0.0
    # Optical widths, 1 - transmissions and slab transmissions per direction, fixed at the node.
    optical = np.zeros((n_dir, n))
    absorbed = np.zeros((n_dir, n))
    path = np.zeros((n_dir, n))
    across = np.zeros(n_dir)
    for m in range(n_dir):
        tau = 0.0
        for i in range(n):
            path[m, i] = dx[i] / mu[m]
            optical[m, i] = sigma[i] * path[m, i]
            absorbed[m, i] = -np.expm1(-optical[m, i])
            tau += optical[m, i]
        across[m] = np.exp(-tau)
    # Convergence is relative to the larger of phi and the source's own scale: with sources of
    # both signs (the thermal block's Krylov vectors) phi can be far smaller than the terms that
    # make it, whose round-off would otherwise stall the iteration.
    source_scale = 0.0
    for i in range(n):
        if sigma[i] > 0.0:
            size = abs(s0[i])
            for ell in range(n_src):
                size += (2 * ell + 3) * abs(s[ell, i])
            source_scale = max(source_scale, size / sigma[i])
    iterations = 0
    while iterations < NODE_ITERATIONS:
        iterations += 1
        new = np.zeros(n)
        for m in range(n_dir):
            for i in range(n):
                iso = own[i] * phi[i] + s0[i]
                odd = 0.0
                even = 0.0
                for ell in range(1, n_src + 1):
                    term = (2 * ell + 1) * p_table[ell, m] * s[ell - 1, i]
                    if ell % 2:
                        odd += term
                    else:
                        even += term
                q_plus[i] = 0.5 * (iso + even + odd)
                q_minus[i] = 0.5 * (iso + even - odd)
            # Outgoing flux at each end from zero inflow, and the attenuation across the slab:
            # psi_left (1 - r_l r_r A^2) = r_l (A r_r B + C).
            inflow = 0.0
            o = optical[m]
            ab = absorbed[m]
            ln = path[m]
            if r_left > 0.0:
                b = _pass(sigma, q_plus, o, ab, ln, 0.0, True, psi, -1)
                c = _pass(sigma, q_minus, o, ab, ln, 0.0, False, psi, -1)
                a = across[m]
                inflow = r_left * (a * r_right * b + c) / (1.0 - r_left * r_right * a * a)
            out = _pass(sigma, q_plus, o, ab, ln, inflow, True, psi, m)
            _pass(sigma, q_minus, o, ab, ln, r_right * out, False, psi, n_dir + m)
            for i in range(n):
                new[i] += w[m] * (psi[m, i] + psi[n_dir + m, i])
        change = 0.0
        scale = 0.0
        for i in range(n):
            change = max(change, abs(new[i] - phi[i]))
            scale = max(scale, abs(new[i]))
            phi[i] = new[i]
        if change <= NODE_TOLERANCE * max(scale, source_scale) or change <= TINY:
            break
        if iterations == NODE_ITERATIONS:
            raise RuntimeError("slab node source iteration did not converge")
    for ell in range(moments.shape[0]):
        sign = 1.0 if ell % 2 == 0 else -1.0
        for i in range(n):
            total = 0.0
            for m in range(n_dir):
                total += w[m] * p_table[ell, m] * (psi[m, i] + sign * psi[n_dir + m, i])
            moments[ell, i] = total
    return iterations
