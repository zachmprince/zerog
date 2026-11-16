# 015: Phase 2 closes as a conditional go: pins pass, rank grows linearly with pin types

Date: 2026-11-16

## Context

Phase 2 asked whether the space-energy rank of ψ(x, Ω, E) stays small with real data over the full
energy range, for PWR and SFR heterogeneity. Its gate:

1. Pin and small-cluster cases reach 0.1% reaction rates in about 100 modes or fewer.
2. Rank grows slower than linearly with distinct pin types. Linear growth makes spatial
   localization in Phase 6 mandatory.

Decision 014 set the method. Study 09 validated the reference against OpenMC, and study 10 ran
the ladder.

## Decision

**Conditional go: continue to Phase 3, with spatial localization mandatory in Phase 6.**

- **Item 1 passes for pins, traverses and clusters of up to three pin types.**
  - Pins (UO2, temperature profile, MOX, burned, gadolinia) need 28 to 68 modes for 0.1%, against
    173k to 509k energy points.
  - The SFR traverses need 22 and 57. Three pins and a water reflector need 55.
  - Clusters of four and six pin types need 171 and 208 modes, so they fail.
- **Item 2 fails.** Six-pin lattices need 27, 45, 68, 171 and 208 modes for 1, 2, 3, 4 and 6
  distinct pin types.
  - Identical pins cost nothing: six take one pin's 27.
  - Each new pin type costs about 20 modes, and gadolinia about 100 by itself.
- **No kill criterion is met.** The kill criterion compares total cost with an ultrafine-group run,
  which Phase 4 measures. Assembly-local expansions with a few pin types each stay in the
  30–70-mode range measured here.
- **Banding is not the default.** Physical bands cut unknowns by 15–50% (UO2 0.51–0.60, SFR
  0.75–0.94 of one global expansion), but need 40–75% more modes. That settles decision 002's open
  item as a modest option.
- **The reference is accepted with its H1 gap** (study 09). k is within 37 pcm of OpenMC in every
  pin cell, and the SFR's rates within 0.07%. Hydrogen capture in water is 0.5–1.3% high, because
  free-gas and S(alpha, beta) scattering are isotropic.

## Consequences

- **Phase 6 must localize.** It needs assembly-local (or pin-type-local) expansions coupled by
  domain decomposition, sized from these numbers: roughly 30–70 modes per domain of a few pin
  types. Phase 4's PGD tests should include a localized variant on the multi-type lattices.
- **Gadolinia is the hardest case,** at 68 modes alone and about 100 added to a lattice. Its rim
  shielding is the first candidate for a dedicated treatment, such as a local domain or extra
  rings.
- **Open items Phase 3 to 6 inherit:**
  - anisotropic thermal scattering (order-1 free-gas and S(alpha, beta) rows, and P1 sources in the
    cylinder's MOC), before Phase 6 gates pin powers;
  - temperatures between tabulated points (Phase 3);
  - 2D lattices in place of six-pin slabs.
- **Code Phase 2 leaves:**
  - `zerog.space` (slab and cylinder node solves, `reference.solve_k_space`), with the march run
    over (cell, term) pairs in `zerog.energy.subproblem`;
  - `zerog.energy.mix.build_problem` for several materials and temperatures;
  - `zerog.analysis.rank`.
  - The 0D subproblem is bit-identical to Phase 1's.
- **Speed and memory.**
  - A spatial march costs Phase 1's per-term cost times the (cell, term) pairs: 5 to 60 minutes
    per k solve on the 1% grid, serially.
  - Parallelizing over cells inside the march was 5 times slower; cases run in parallel instead.
  - Kernel builds over many nuclides need capped worker pools (`build_problem(workers=...)`).
  - Keeping ψ in memory takes 1.6 to 5.9 GB per case.
- **Disk.** The kernel caches (59 GB) and study 09's flux results are deleted. The studies'
  summaries remain, and are gitignored.
