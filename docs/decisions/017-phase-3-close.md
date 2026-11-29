# 017: Phase 3 closes as a go: the operator separates in temperature with few terms

Date: 2026-11-29

## Context

Phase 3 asked whether Σ(x, E) = Σₖ Nₖ(x) Σᵣ aₖᵣ(T(x)) bₖᵣ(E) holds with few enough terms that
the subproblems stay cheap. Its kill criterion: the operator cannot be made separable without
terms that scale with the number of temperature zones. Decision 016 set the data (an NJOY
library at 25 K steps for fuel and 10 K for coolant and structure), and study 11 ran milestones
M1 to M6. The gate proposed in the Phase 3 plan:

1. major actinides need about 20 terms or fewer each;
2. the collapse onto energy modes costs a small fraction (under 10%) of a spatial one-group solve
   per mode;
3. the separable solve is within 10 pcm and 0.1% rates of the full path;
4. the term count does not grow with the number of temperature zones.

## Decision

**Go: continue to Phase 4, with the separable per-nuclide form as the operator's representation.**

- **Item 1 passes.** One stacked SVD of total, elastic, capture and fission per nuclide, with
  splines in √T, needs at most 5 modes for 0.1% band-gated rates (U238 and U236 over PWR fuel's
  300–1500 K). Free-gas kernels add 2–5 modes per thermal term (M5). Separating the reactions
  together costs 1 to 3 times fewer modes than separating each alone.
- **Item 4 passes, so the kill criterion does not trigger.** A UO2 pin needs 16 terms, the
  four-fuel PWR lattice 54 and the SFR core 17, whatever the number of zones (M3). Today's path
  grows as nuclides × zones: 33 terms for the 10-ring pin, against the separable 34 whatever the
  ring count.
- **Item 3 passes for the PWR, and for the SFR with corrected counts** (M6, against the full path
  on one grid):
  - the 3-zone pin: +0.1 pcm and 6.0e-5 worst gated rate; 10 rings at held-out temperatures:
    +0.3 pcm and 1.1e-4;
  - the SFR traverse at M3's counts: −0.4 pcm but 1.8e-3, Pu242 capture in the coldest zone,
    because M3 gave Pu242 no modes. With two more modes per nuclide, 2.0e-5.
  - Free-gas kernels left at the reference temperature give 8.8–9.6e-4, just inside the gate, so
    the kernel modes are needed for margin, not for the gate itself.
- **Item 2 is unresolved in 1D and moves to Phase 6.** The collapse costs 10 to 200 times a 1D
  one-group node solve, but it is independent of the mesh. By estimate it falls under 10% of a
  solve near 3 × 10⁴ cells. Only a 2D or 3D spatial solver can measure it.
- **DEIM is not needed** (M4). Per-composition POD needs 4–5 modes for any PWR fuel, but a joint
  basis over four fuels needs 14–15 or more and grows with the number of compositions. DEIM
  stalled at 1–4e-3. Burnup makes compositions distinct, so only the per-nuclide form stays
  exact in Nₖ(x).
- **H in H₂O is limited by its data.** Its S(α,β) tables, 50 K apart, floor any interpolation at
  0.1–0.4% of a transfer rate (M5). Linear interpolation between neighbouring tables does as well
  as any mode count.

## Consequences

- **Allot modes against the gate's own measure.** M3 allotted modes on each material's total
  rates, which undercounts minor nuclides against decision 014's per-nuclide, per-cell gate. Give
  every gated nuclide at least one mode, or allot on per-nuclide rates. This costs a few terms
  (SFR at most 26 instead of 17), not growth with zones.
- **Fold modes per nuclide before the kernel.** A nuclide's base and curve modes share its elastic
  kernel above the thermal range, so a cell's emission can fold them into one effective σₛ. The
  march then runs over (cell, nuclide) pairs. Without it, the separable march over (cell, term)
  pairs costs 1.3 to 1.5 times the full path's in M6, and 3 times with twice the modes. Not
  implemented. Phase 4's PGD energy subproblem needs it.
- **Code Phase 3 leaves:**
  - `zerog.data.separable`: per-nuclide temperature modes and spline coefficients;
  - `zerog.energy.separable` and `build_problem(separable=..., thermal_top=..., grid=...)`: base
    terms, curve modes, free-gas elastic entries ("e") and kernel modes ("t") with densities
    N·aᵣ(T);
  - `build_fission` takes a per-term factor; `build_inelastic` builds identical rows once and
    shares them.
  - The default path is bit-identical to Phase 2's (every kernel row checked against the previous
    builders).
- **Limits Phase 4 to 8 inherit:**
  - The separable path refuses probability tables, S(α,β) nuclides and Legendre orders. The
    unresolved range's temperature dependence is not separated, and it carries much of an SFR's
    Doppler effect.
  - Separable nuclides sit at library labels; a continuous field (Phase 8) needs the spline
    evaluated at any T, which the coefficients already allow but `build_problem` does not.
  - The free-gas top is fixed at 400 kT of the training range's top, unlike OpenMC's per
    temperature top, so an OpenMC twin of a separable case needs matching settings.
  - The kernel modes assume the flux is flat within a hat, which is weakest under U238's
    resonances below 52 eV. M6's 1.1e-4 bounds the effect in the pins tested.
  - Inelastic rows stay at the reference label. uo2-profile, the one case with per-label rows in
    the reference, puts what that costs inside 6.0e-5.
  - Hydrogen's thermal scattering is still isotropic (decision 015).
- **Memory and time.** Every (nuclide, label) term carries its own inelastic rows, about 1.7 GB
  per fuel label on the PWR grid. The full 10-ring reference did not fit in 31 GB, so M6's
  held-out cases share the reference label's inelastic rows. The SFR traverse's k solves take 2.5
  to 7.5 hours serially.
- **Disk.** Results stay gitignored. The fine library (4.0 GB) and the ENDF-6 sources are kept or
  deleted at the close (study 11's README).
