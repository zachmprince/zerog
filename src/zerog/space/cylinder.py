"""One-group transport in an annular cylinder at one energy node: method of characteristics.

The cell is a cylinder of rings with outer radii r_1 < ... < r_N = R, infinite in z, with a white
boundary at R (the Wigner-Seitz cell of a pin) or vacuum. Each ring has a flat source, as the
march gives it (zerog.space.slab describes the node problem); scattering is isotropic.

Tracks. By rotational symmetry one azimuth serves: chords at offset y in (0, R), each run once
inward from the boundary, and the polar angle theta from the cylinder's axis. With psi~ = 4 pi psi,
so that phi is the mean of psi~ over directions,

    phi_i A_i = int_0^1 dmu  2 int_0^R dy  int_(chord in ring i) psi~ ds,      mu = cos theta,

with ds the in-plane length; the path length is ds / sin theta. Offsets take Gauss points within
each ring's interval (r_(i-1), r_i) after y = r_i - (r_i - r_(i-1)) s^2, which removes the square-
root end point of the chord lengths there; polar angles take Gauss points in theta on (0, pi/2).
Each ring's segment lengths are rescaled so its tracked area is exact.

White boundary: the entering psi~ is uniform, the cosine-weighted mean of the leaving one, which
per track and polar angle is a psi_in + b: so psi_in = sum c b / sum c (1 - a), with c = W_y W_mu
sin theta, exact at each source iteration.
"""

import numpy as np
from numba import njit

VACUUM = 0
WHITE = 1
NODE_TOLERANCE = 1e-13
NODE_ITERATIONS = 1000
# Fluxes this small are denormal or near it (seen at 1e-318 in Krylov vectors of the thermal
# block), where no relative test can pass: a change below this is converged.
TINY = 1e-280
THIN = 1e-10  # optical length below which a segment is void (tau -> 0 limit)


def tracks(radii, per_ring=4, polar=4):
    """Track layout: (segment ring, segment length (cm, in-plane), track start, track weight W_y,
    polar cosines, polar weights, ring areas). Segments run inward then outward along each chord.
    """
    radii = np.asarray(radii, dtype=float)
    if np.any(np.diff(radii) <= 0.0) or radii[0] <= 0.0:
        raise ValueError("radii must be positive and increasing")
    s, ws = np.polynomial.legendre.leggauss(per_ring)
    s = 0.5 * (s + 1.0)
    ws = 0.5 * ws
    inner = np.concatenate([[0.0], radii[:-1]])
    seg_ring, seg_len, start, weight = [], [], [0], []
    for i in range(radii.shape[0]):
        span = radii[i] - inner[i]
        for sq, wq in zip(s, ws, strict=True):
            y = radii[i] - span * sq**2
            dy = 2.0 * span * sq * wq  # |dy/ds| ds
            # Half-chords in each ring the line crosses, from the outermost inward.
            half = np.sqrt(np.clip(radii**2 - y**2, 0.0, None))
            rings = np.arange(i, radii.shape[0])
            pieces = half[rings] - np.concatenate([[0.0], half[rings[:-1]]])
            order = rings[::-1]
            lengths = pieces[::-1]
            seg_ring.extend(order.tolist() + order[::-1].tolist())
            seg_len.extend(lengths.tolist() + lengths[::-1].tolist())
            start.append(len(seg_ring))
            weight.append(2.0 * dy)
    seg_ring = np.array(seg_ring, dtype=np.int64)
    seg_len = np.array(seg_len)
    weight = np.array(weight)
    area = np.pi * (radii**2 - inner**2)
    tracked = np.zeros(radii.shape[0])
    for t in range(weight.shape[0]):
        for q in range(start[t], start[t + 1]):
            tracked[seg_ring[q]] += weight[t] * seg_len[q]
    seg_len = seg_len * (area / tracked)[seg_ring]
    # Gauss in theta, not mu: with path lengths ds / sin theta the integrand has a square-root
    # point at mu = 1 that Gauss in mu converges to slowly (3e-4 at 8 points for a bare cylinder
    # of optical radius 1); in theta it is smooth.
    theta, wtheta = np.polynomial.legendre.leggauss(polar)
    theta = 0.25 * np.pi * (theta + 1.0)
    mu = np.cos(theta)
    wmu = 0.25 * np.pi * wtheta * np.sin(theta)
    wmu /= wmu.sum()  # an isotropic flux is then exact, as the rescaled areas make it in space
    return seg_ring, seg_len, np.array(start, dtype=np.int64), weight, mu, wmu, area


@njit(cache=True, error_model="numpy")
def node_solve(
    sigma, own, s0, seg_ring, seg_len, start, weight, mu, wmu, area, boundary, guess, psi, phi_out
):
    """Solve the node's cylinder problem with isotropic scattering. Returns the source iterations.

    guess is phi to start from (rings), zeros taking the infinite medium's; psi (polar, segments)
    receives segment-average psi~; phi_out (rings) the ring fluxes.
    """
    n = sigma.shape[0]
    n_tracks = weight.shape[0]
    n_polar = mu.shape[0]
    phi = guess
    if np.all(phi == 0.0):
        for i in range(n):
            removal = sigma[i] - own[i]
            phi[i] = s0[i] / removal if removal > 0.0 else 0.0
    q = np.zeros(n)
    sin = np.sqrt(1.0 - mu * mu)
    n_seg = seg_ring.shape[0]
    # Each segment's optical length and 1 - its transmission, the same at every iteration.
    optical = np.zeros((n_polar, n_seg))
    absorbed = np.zeros((n_polar, n_seg))
    path = np.zeros((n_polar, n_seg))
    transmit = np.ones((n_polar, n_tracks))
    for p in range(n_polar):
        for t in range(n_tracks):
            for g in range(start[t], start[t + 1]):
                path[p, g] = seg_len[g] / sin[p]
                x = sigma[seg_ring[g]] * path[p, g]
                optical[p, g] = x
                absorbed[p, g] = -np.expm1(-x)
                transmit[p, t] *= 1.0 - absorbed[p, g]
    # Convergence is relative to the larger of phi and the source's own scale: with sources of
    # both signs (the thermal block's Krylov vectors) phi can be far smaller than the terms that
    # make it, whose round-off would otherwise stall the iteration.
    source_scale = 0.0
    for i in range(n):
        if sigma[i] > 0.0:
            source_scale = max(source_scale, abs(s0[i]) / sigma[i])
    iterations = 0
    while iterations < NODE_ITERATIONS:
        iterations += 1
        for i in range(n):
            q[i] = own[i] * phi[i] + s0[i]  # psi~'s source: psi~ -> q / sigma
        # Leaving flux per track and polar angle from zero inflow, and its attenuation.
        inflow = 0.0
        if boundary == WHITE:
            numerator = 0.0
            denominator = 0.0
            for t in range(n_tracks):
                for p in range(n_polar):
                    value = 0.0
                    for g in range(start[t], start[t + 1]):
                        r = seg_ring[g]
                        if optical[p, g] < THIN:
                            value += q[r] * path[p, g]
                            continue
                        omt = absorbed[p, g]
                        value = value * (1.0 - omt) + q[r] / sigma[r] * omt
                    c = weight[t] * wmu[p] * sin[p]
                    numerator += c * value
                    denominator += c * (1.0 - transmit[p, t])
            inflow = numerator / (denominator if denominator > 0.0 else 1.0)
        new = np.zeros(n)
        for t in range(n_tracks):
            for p in range(n_polar):
                value = inflow
                for g in range(start[t], start[t + 1]):
                    r = seg_ring[g]
                    if optical[p, g] < THIN:
                        average = value + 0.5 * q[r] * path[p, g]
                        value += q[r] * path[p, g]
                    else:
                        omt = absorbed[p, g]
                        limit = q[r] / sigma[r]
                        average = limit + (value - limit) * omt / optical[p, g]
                        value = value * (1.0 - omt) + limit * omt
                    psi[p, g] = average
                    new[r] += weight[t] * wmu[p] * seg_len[g] * average
        change = 0.0
        scale = 0.0
        for i in range(n):
            value = new[i] / area[i]
            change = max(change, abs(value - phi[i]))
            scale = max(scale, abs(value))
            phi[i] = value
        if change <= NODE_TOLERANCE * max(scale, source_scale) or change <= TINY:
            break
        if iterations == NODE_ITERATIONS:
            raise RuntimeError("cylinder node source iteration did not converge")
    for i in range(n):
        phi_out[i] = phi[i]
    return iterations
