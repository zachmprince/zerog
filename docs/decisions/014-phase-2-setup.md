# 014: Phase 2 builds a 1D full-order reference on the energy march, and gates on its own SVD

Date: 2026-11-13

## Context

Phase 2 asks whether the space-energy rank of ψ(x,Ω,E) stays small with real data over the full
range, 20 MeV to 1e-5 eV, for PWR and SFR heterogeneity. Its gate (development plan): pin and
small-cluster cases reach 0.1% reaction rates in about 100 modes or fewer, and rank grows slower
than linearly with distinct pin types. Study 00 found 17 to 30 modes on a toy. Measuring the rank
needs a full-order reference: pointwise energy × 1D space × angle.

## Decision

- **The reference solver is the energy march with a cell axis.** `subproblem._march` carries a
  batch of cells, and at each energy node a one-group 1D transport solve takes the place of the 0D
  diagonal. The 0D subproblem is the one-cell case and must stay bit-identical to study 08's
  baselines. Keeping one kernel means the reference and the PGD energy subproblem cannot drift
  apart.
- **Slab:** step characteristics with double-Gauss S_N (Gauss-Legendre on each half range, which
  converges spectrally across interfaces and vacuum ends, where full-range Gauss is second order)
  and P_L scattering. **Cylinder:** annular method of characteristics with a white boundary and
  flat sources per ring. Anisotropy starts at P1 and goes higher only if the twin needs it.
- **Reference against its twins:** k within 100 pcm, and gated per-cell rates within 0.5%. This is
  looser than Phase 1's 0D gate because 1D adds spatial and angular discretization, and Phase 1's
  inelastic, thermal and probability-table physics stays at order 0 (decision 012). Probability
  tables stay off in both codes.
- **Grid:**
  - The twin comparison (study 09) runs on decision 010's grid: rtol 1e-3, subdivide 2. On the 1%
    grid without subdivision the SFR cell came out 232 pcm off, all of it a softer spectrum. That
    is study 04's 0D finding for 1% grids, not a transport error.
  - The rank ladder runs on the 1% grid (rtol 1e-2), where the rank is a property of our own
    reference rather than an accuracy claim. The UO2 pin is repeated on decision 010's grid to
    check that the coarser grid does not understate rank.
  - Both use the Legendre form (`legendre=(8, 1.0)`). The exact form is spot-checked on the first
    case.
- **Rank metric:** as in study 00, the best rank-M truncation of our own reference in the weighted
  norm (lethargy × volume × angle), separated as (x,Ω) × E and also for the scalar flux. The error
  is the worst per-cell capture or fission rate error over the nuclide-cell pairs that carry at
  least 1e-3 of their cell's absorption, so trace nuclides cannot set the rank.
- **ψ is never stored.** The final sweep accumulates the weighted Gram matrix over (x,Ω), along
  with one cross-moment vector per nuclide and reaction. Rank-M rates come from the Gram matrix's
  top eigenvectors.
- **Cases vary one thing at a time,** as decision 002 asked. The distinct-pin-type curve comes from
  multi-pin slab cells with 1, 2, 3, 4 and 6 types.

## Consequences

- Temperatures are tabulated points only. Between-point temperatures are Phase 3's.
- **Study 09 outcome:**
  - Every k passes (−30, +16 and +11 pcm), and so do all SFR rates.
  - In the PWR cells, H1 capture in the water fails: +0.56% in the cylinder and +1.25% in the
    slab. Free-gas and S(alpha, beta) scattering are isotropic (order 0), so hydrogen's lab
    anisotropy is missing below about 2 keV.
  - Accepted (2026-11-15): the gap is recorded as a limit of the reference, and the rank ladder
    goes ahead. Thermal anisotropy is needed before Phase 6 gates pin powers.
- A union grid over several materials is larger than any single mix's grid, so each case reports
  its N_E.
- Disk use is O((cells × angles)²) per case for the Gram matrices, a few hundred MB at most. It
  stays out of git and is deleted when the phase closes.
