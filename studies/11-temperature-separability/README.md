# Study 11: temperature separability of the operator

Status: closed ([decision 017](../../docs/decisions/017-phase-3-close.md)). The setup is
[decision 016](../../docs/decisions/016-phase-3-setup.md).

## Question

Can Σ(x, E) = Σₖ Nₖ(x) Σᵣ aₖᵣ(T(x)) bₖᵣ(E) be written with few enough terms that the
subproblems stay cheap? Phase 3's proposed gate:

- major actinides need about 20 terms or fewer each;
- effective cross sections, at O(N_E × terms) per mode, cost a small fraction of a spatial solve;
- the term count does not grow with the number of temperature zones (the kill criterion).

## Method

Milestones M1 to M7 of the Phase 3 plan:

- M1, the fine-temperature library;
- M2, per-nuclide SVDs in temperature;
- M3, the term count;
- M4, DEIM;
- M5, the thermal kernels;
- M6, the solver check;
- M7, the close.

**M1: the fine-temperature library.**

- **Source.** The ENDF/B-VIII.0 ENDF-6 files from NNDC, in `~/data/endfb80-endf/`.
- **Processing.** NJOY 2016.78 through `openmc.data.njoy.make_ace` with OpenMC's defaults
  (reconstruction tolerance 0.001), HEATR, GASPR and PURR off, at most 10 temperatures per run.
- **Temperatures.**
  - Fuel nuclides: 250 to 2000 K in 25 K steps.
  - Coolant, moderator, cladding and structure: 500 to 950 K in 10 K steps.
  - Both grids also include 250, 293.6, 600, 900 and 1200 K.
- **Output.** `~/data/endfb80-fine/`, with its own `cross_sections.xml`. It links the official
  H in H₂O table until M5.

```bash
cd studies/11-temperature-separability/scripts
pixi run python -u make_library.py --workers 12
pixi run python -u compare_library.py curves
pixi run python -u compare_library.py k
ZEROG_FINE_CROSS_SECTIONS=~/data/endfb80-fine/cross_sections.xml pixi run pytest tests/data/test_fine_library.py
```

`results/` is gitignored.

## Result

**M1.**

- **The build.** All 28 nuclides were built on 12 workers, 4.0 GB in all.
  - Most took 1 to 25 minutes.
  - Fe56 took 42 minutes, U238 1.5 hours and U235 2.2 hours (1.4 GB, a third of the library).
- **The curves.** Every nuclide is bit-identical to the official library at 250, 294, 600, 900
  and 1200 K: 460 comparisons of total, elastic, capture and fission, with the same grids and
  cross sections (`results/compare_curves.log`). The official library appears to come from the
  same OpenMC and NJOY pipeline.
- `tests/data/test_fine_library.py`: 5 passed.
- **k-infinity** (`compare_library.py k`, 1% grid, Legendre form): the PWR at 600 K gives
  1.311464 and the SFR at 900 K 1.325473 with both libraries, +0.0 pcm. The secondary data
  (angular distributions, inelastic laws, χ) agree as well. **M1 passes.**

**M2: modes per nuclide** (`zerog.data.separable`, `scripts/ranks.py`, `results/ranks.json`,
reviewed by `physics-reviewer` and then gated by band).

- **Method.** Each nuclide's total, elastic, capture and fission are separated together about a
  reference temperature, on the union of its grids over the range.
  - Every other library temperature trains, plus the range's top. The ones between are held out,
    and the splines in √T must reproduce them.
  - The SFR ranges are cut at the SFR cases' 50 eV floor.
  - The SVD is weighted by lethargy. Rates are weighted by:
    - the range's 0D spectra (`scripts/spectra.py`);
    - a flat flux;
    - narrow-resonance fluxes at 20, 100 and 1000 b on the nuclide's own total. These carry the
      test: broadening keeps a resonance's area, so the flat flux is nearly a null test there.
  - **The gate is per band.** It counts the fewest modes with every held-out rate within the
    tolerance, in every decade band of energy that carries at least 1% of that rate.
    - Bands stop errors in separate resonances from cancelling. On one resonance the review
      found the wings' errors 2.3 times the whole-range error.
    - The whole-range count is reported beside it.
  - At the gated 0.1% count, the error is also given as a share of the Doppler change
    |R(T) − R(T_ref)|, over rates whose change is at least 0.1% of the rate.
- **Analytic check.** U238's 6.67 eV resonance, broadened exactly, needs 4 modes for 0.1% over
  300–1500 K (whole-range, `tests/data/test_separable.py`).
- **Results** (modes for the band-gated tolerance; "alone" sums elastic, capture and fission each
  separated on its own, without the total):

| Range | T (K), training points | Nuclides | Whole-range, 0.1% | Bands, 1% | **Bands, 0.1%** | Alone, 0.1% | Error / Doppler change, worst |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PWR fuel | 300–1500, 25 | U238 | 4 | 3 | **5** | 9 | 0.3% |
| | | U236 | 3 | 3 | 5 | 13 | 1.2% |
| | | Pu240, Pu242 | 3 | 3 | 4 | 10–11 | 1.4% |
| | | Pu239, Am241 | 2 | 2 | 3 | 8 | 1.0% |
| | | U235, Pu241 | 2 | 2 | 2 | 6–7 | 2.4% |
| | | Gd152 to Gd160 | 2–3 | 2–3 | 2–4 | 4–8 | 2.2% |
| | | Xe135, Sm149, Rh103, Tc99, Cs133, Nd143 | 2–3 | 2 | 2–3 | 4–6 | 2.4% |
| | | O16 | 2 | 2 | 2 | 2 | 1.4% |
| SFR fuel, above 50 eV | 600–2000, 29 | U238, Pu240, Pu242 | 3 | 2–3 | **4** | 7–10 | 0.9% |
| | | Pu239, Am241 | 2–3 | 2 | 3 | 7 | 0.7% |
| | | U235, Pu241 | 2 | 1–2 | 2 | 5 | 2.9% |
| | | O16 | 0 | 0 | 1 | 1 | — |
| Moderator | 550–650, 3–6 | H1, O16 | 1 | 1 | 1 | 1 | 1.4% |
| Cladding | 550–750, 11 | Zr90 | 1 | 1 | 2 | 2 | 1.6% |
| SFR coolant and steel, above 50 eV | 600–900, 16 | Na23, Fe56, Cr52, Ni58 | 0–1 | 0–1 | 1–2 | 1–2 | 7.4% (Ni58) |

- **Findings.**
  - With the reference temperature alone, the worst band rate is 58–62% off for U235, U238 and
    Gd157 in PWR fuel. Above 50 eV in SFR fuel it is 22% (U238) and 4% (U235), and 2% for Fe56.
    Each mode then cuts it by 3 to 40 times, down to a floor of 1e-5 to 2e-4.
  - The plan asks for 20 terms or fewer per major actinide. With band gating at 0.1%, every
    nuclide needs 5 at most: U238 and U236 in PWR fuel. Bands cost at most one or two modes more
    than whole-range rates.
  - At those counts the error is at most 3% of the rate's own Doppler change, and its median is
    under 1% for every nuclide. Ni58 is the exception (7%, median 5%), whose change over
    600–900 K is barely above the 0.1% floor.
  - Separating the reactions together needs 1 to 3 times fewer modes than separating elastic,
    capture and fission each alone (U238: 5 against 9), so one pseudo-term per mode is the right
    form. Light nuclides with one curve that changes gain nothing.
  - In O16, H1 and Zr90 below 50 eV, the modes come mostly from the free-gas broadening of elastic
    scattering. That range belongs to the thermal kernels (M5).
- **Limits.**
  - Rates are weighted by spectra fixed at the reference temperature. The review's self-consistent
    check on one resonance came out slightly better than the fixed flux.
  - Decade bands still integrate several resonances each, and rates in finer bands or single
    resonances would need more modes.
  - The unresolved range's temperature dependence is not separated: probability tables are off
    (PURR off, decision 016), and only its smooth averages enter. For an SFR it carries much of
    U238's Doppler effect, so it must be revisited when tables are turned on.
  - The thermal kernels' temperature dependence is M5's.
  - Whether a solve reproduces rates in a heterogeneous pin with a real temperature profile is
    M6's check.

**M3: terms per composition, zones and cost** (`scripts/terms.py`, `results/terms.json`;
`scripts/cost.py`, `results/cost.json`).

- **Method.** A material needs fewer modes than M2's per-nuclide counts: a minor nuclide's whole
  Doppler change can sit far below 0.1% of the material's rate.
  - Each material (study 10's four fuels, water, Zr, the homogenized SFR core) gets the fewest
    modes per nuclide that keep its *macroscopic* total, elastic, capture and fission rates within
    the tolerance. The check covers every held-out temperature and every decade band carrying at
    least 1% of the material's rate.
  - Nuclides are separated as in M2 (same ranges and temperatures), on the union of their grids
    and the material's reference grid.
  - Fluxes: the material's 0D spectrum and, for PWR fuel, that spectrum times a narrow-resonance
    factor Σₑ/(Σₜ+Σₑ) on the fuel's own total, with Σₑ = 1/(2r) for a 0.41 cm pellet.
  - Errors are bounded by Σₖ Nₖ maxₜ |errorₖ|, so opposite signs cannot cancel. Modes go
    greedily: the nuclide with the largest share of the worst rate's error gains one.
  - An assembly counts distinct (nuclide, range) pairs, each with the most modes any of its
    materials needs. Terms = bases + modes.
- **Counts** (0.1% material rates; "own" is M2's per-nuclide count summed):

| Assembly | Bases | Modes, own 0.1% | Modes, 1% | **Modes, 0.1%** | **Terms** |
| --- | --- | --- | --- | --- | --- |
| UO2 pin (fuel, Zr, water) | 6 | 13 | 6 | 10 | **16** |
| MOX pin | 10 | 26 | 8 | 16 | 26 |
| Gadolinia pin | 13 | 36 | 9 | 17 | 30 |
| Burned pin | 16 | 44 | 8 | 19 | 35 |
| PWR lattice, all four fuels | 24 | 71 | 15 | 30 | **54** |
| SFR core (homogenized) | 12 | 29 | 2 | 5 | **17** |

- **Who needs modes.**
  - U238 keeps all 5 in every PWR fuel, and 3 in the SFR core.
  - Pu240 needs 3 and the other major actinides 1–2.
  - Most gadolinium isotopes, fission products, U235 in MOX and the SFR's sodium and steel need
    none: their Doppler change is below 0.1% of their material's rate.
  - H1 keeps 1, which comes from free-gas elastic below 50 eV (M5's range).
  - The worst material rate at these counts is 0.02–0.10% (`results/terms.log`).
- **Zones (the kill criterion).** Today's path makes one term per (nuclide, temperature), so a
  pin with Z fuel temperatures has 3Z + 3 terms (UO2) and 13Z + 3 (burned). The separable count
  stays fixed at 16 and 35:
  - The modes are trained over the whole range and checked at held-out temperatures between
    training points. Any temperature in the range costs a spline evaluation, not a term.
  - Study 10's 3-zone profile pin already has 11 terms, since O16 at 600 K is shared by the rim
    and the water. A 10-ring profile would have up to 33 against 16, and a continuous field one
    set per element.
  - The term count does not grow with zones. **The kill criterion does not trigger.**
- **Cost.** A PGD enrichment collapses each term's curves against the new energy mode and every
  earlier one, once: (terms × 4, N_E) @ (N_E, M). Each element then sums over terms, with the
  splines aᵣ(T) at its temperature.
  - The collapse takes 2–8 ms at M = 1 and 16–100 ms at M = 30–70 on the pin's 173,295 nodes. On
    the 6-type lattice's 352,773 nodes it takes 4–15 ms and 45–150 ms (16–54 terms).
  - The per-element sum costs about 0.5 µs per element at 54 terms: 10 ms for 10⁴ elements and
    0.5 s for 10⁶.
  - One-group node solves to convergence (scattering ratio 0.9) take 0.19 ms for study 10's pin
    cylinder and 0.68 ms for its 72-cell S16 slab.
  - **Against a 1D node solve the collapse is 10 to 200 times more expensive, not a small
    fraction.** That is a property of 1D, not of separability. Per term, the collapse costs the
    same as today's isothermal path. Separability costs 16/6 = 2.7 times the terms of an
    isothermal UO2 pin and 54/24 = 2.3 times for the lattice, and it removes growth with zones.
  - The collapse doesn't depend on the mesh, while a spatial solve grows with it. The slab costs
    about 9 µs per cell at S16, so the collapse falls below 10% of a solve somewhere near 3 × 10⁴
    cells. That is an estimate. The real comparison needs Phase 6's 2D or 3D spatial solver.
- **For M6.** Base and modes of one nuclide share its elastic kernel, and above the thermal range
  that kernel does not depend on T. A cell's (or a PGD energy subproblem's) emission can therefore
  fold them into one effective σₛ, Nₖ(σₛ,base + Σᵣ aᵣ Δσₛ,ᵣ), before the kernel, at O(N_E × rₖ).
  The march then runs over (cell, nuclide) pairs, as many as today, and not over (cell, term)
  pairs.
- **Limits.**
  - The sum of absolute errors is conservative, and the greedy allotment is not guaranteed to be
    the fewest modes.
  - The fluxes are 0D spectra with a narrow-resonance factor, not transport fluxes (M6).
  - The cost compares against 1D node solves only. The timings are single runs on this machine
    (best of 3–5) and noisy at the 10 ms scale.

**M4: POD and DEIM of macroscopic cross sections** (`scripts/deim.py`, `results/deim.json`;
211 s, 16.8 GB peak).

- **Method.** The alternative to per-nuclide terms is to separate each material's macroscopic
  Σ(E, T) directly. That loses the Nₖ(x) structure.
  - **Snapshots.** Each composition's macroscopic total, elastic, capture and fission are built
    on one union grid, at every library temperature:
    - study 10's four PWR fuels, 300–1500 K, on 848,087 nodes;
    - the SFR core with its fuel at 600–2000 K and its sodium and steel at their reference
      temperature, above 50 eV, on 478,276 nodes.
  - **Held-out temperatures.** Training and held-out temperatures are M2's. Each held-out
    temperature stands for a ring of any profile, such as a 10-ring pin from 1400 to 650 K.
  - **Coefficients.** The differences from T_ref are separated in M2's weighted norm. Held-out
    curves are rebuilt from r modes, with coefficients found three ways:
    - by splines in √T (M2's form);
    - by weighted projection of the exact curves, which is the best r modes can do;
    - by DEIM, which takes r greedy interpolation points in (reaction, energy) where the exact
      curves are evaluated.
  - **Joint basis.** One basis also covers all four fuels' training snapshots, with projection
    and DEIM.
  - **Gate.** M3's: material rates within 0.1% for the spectrum and narrow-resonance fluxes, in
    every decade band with at least 1% of the rate.
- **Results** (modes for 0.1%; terms = bases + modes):

| Composition | M3 per nuclide: bases + modes | POD, splines | POD, projection | DEIM | Terms, M3 / POD / DEIM |
| --- | --- | --- | --- | --- | --- |
| UO2 | 3 + 8 | 5 | 5 | 11 | 11 / 6 / 12 |
| MOX | 7 + 14 | 4 | 4 | 4 | 21 / 5 / 5 |
| Gadolinia | 10 + 15 | 4 | 4 | 3 | 25 / 5 / 4 |
| Burned | 13 + 17 | 4 | 4 | 7 | 30 / 5 / 8 |
| SFR core | 12 + 5 | 2 | 2 | 2 | 17 / 3 / 3 |
| Four PWR fuels, joint basis | 21 + 28 | — | 14–15; gadolinia not within 30 | 30; MOX and gadolinia not within 30 | 49 / over 34 / over 34 |

- **Findings.**
  - **One composition.** A macroscopic basis needs 4–5 modes for any PWR fuel and 2 for the SFR
    core. U238's Doppler change dominates each, so the macroscopic singular values fall like
    U238's. Splines in √T give the same counts as the best projection, with errors at most about
    1.5 times projection's, so M2's coefficient form costs no modes.
  - **DEIM** matches projection up to 4–5 modes, then stalls at errors of 1–4 × 10⁻³ in UO2 and
    burned fuel. Its count at 0.1% there is 7–11, and it isn't monotone in r. Its interpolation
    points come from the norm, not from the band rates.
  - **More compositions.** With four fuels the joint basis needs 14–15 modes by projection and
    doesn't reach 0.1% for gadolinia within 30. The gadolinia rates are far off at 1–3 modes
    (errors up to 17 times the rate), because a basis dominated by the UO2-like fuels misplaces
    gadolinia's own changes. I didn't trace which band rate it is. The basis grows with the
    number of distinct compositions, as study 10's space-energy rank did with pin types (decision
    015).
  - **Verdict.** Per-composition POD is 2 to 6 times cheaper in terms than M3's per-nuclide form,
    but only for a fixed handful of compositions. Burnup makes every element's composition
    distinct, and then only the per-nuclide form stays exact in Nₖ(x). M3's counts are small, so
    **DEIM is not needed as a fallback.** It also behaved worse than projection or splines here.
    A macroscopic term per fixed composition remains an option for unburned regions (fresh fuel,
    reflectors) if M6 finds the term count costly.
- **Limits.**
  - The SFR snapshots vary the fuel temperature only, with coolant and steel at their reference.
  - The joint basis uses each composition's own reaction norms, with the snapshots stacked
    unweighted.
  - DEIM here is the classical greedy point choice, without oversampling (gappy POD), which might
    stabilize it.

**M5: thermal kernels over temperature** (`scripts/thermal.py`, `results/thermal.json`; 908 s,
22.7 GB peak).

- **Method.** Below a term's thermal top the kernel itself depends on T. Free gas depends on it
  through kT, and S(α,β) through its tables.
  - **The matrix separated.** Each case's emission matrix M[j, i] = σ̄ⱼ R[j, i] is separated over
    T:
    - R is the term's thermal rows on the coarse hats (`thermal_transfer`, per neutron);
    - σ̄ⱼ is the hat's average emission cross section.
  - **Hats.** Grids come from `thermal_coarse` at the range's lowest temperature, with du ≥ 0.002,
    giving 2,951–5,254 hats.
  - **Fixed top.** The free-gas top is fixed at its threshold times kT at the range's top, so the
    matrix keeps one shape. OpenMC moves the top with T.
  - **Coefficients.** Training and held-out temperatures, the SVD and the splines in √T are M2's.
    Differences are weighted by the incoming rate φⱼ duⱼ, with φ the 0D UO2 PWR spectrum.
  - **Gate.** Every held-out transfer rate within the tolerance, where a rate is the sum over an
    incoming decade band and an outgoing decade band. Blocks carrying at least 1% of the emission
    count, and so do the whole emission and the upscatter.
  - **Missing H1 temperatures.** H in H₂O's 524, 574 and 624 K tables have no H1 library
    temperature. H1's elastic cross section there, which only enters above 10 eV, is interpolated
    linearly between its 10 K neighbours.
- **Results:**

| Case | Kernel | T (K), training points | Hats | Largest change in a block rate | Modes, 1% | **Modes, 0.1%** |
| --- | --- | --- | --- | --- | --- | --- |
| H in H₂O | S(α,β) below 10 eV, free gas to 2.2 keV | 500–650, 4 | 5,254 | 19% | 1 | **None (0.31% floor)** |
| O16 in water | free gas | 500–650, 4 | 2,951 | 12% | 1 | 2 |
| Zr90, cladding | free gas | 550–750, 11 | 2,984 | 10% | 1 | 2 |
| O16 in fuel | free gas | 300–1500, 25 | 3,573 | 61% | 3 | 5 |
| U235 in fuel | free gas | 300–1500, 25 | 3,573 | 46% | 3 | 4 |
| U238 in fuel | free gas | 300–1500, 25 | 3,573 | 46% | 3 | 4 |

- **Free gas** separates as well as the cross sections do: 2 modes over a coolant range and 4–5
  over the fuel's 300–1500 K, for 0.1% band-to-band transfer rates.
- **H in H₂O** reaches 1% with 1 mode, but no count reaches 0.1%. Its four training tables, 50 K
  apart, allow 3 modes at most. A diagnostic (one run, not kept as a script) separated the causes:
  - **Projection:** the exact held-out matrices projected onto those modes, the best they can do,
    floor at 0.07%. The splines floor at 0.31%.
  - **Leave-one-out:** with each interior table left out in turn (6 training tables, up to 6
    modes), the floor stays at 0.06–0.38%.
  - **Linear in T** between the two neighbouring tables, with no modes, gives 0.05–0.33%.
    OpenMC's nearest table gives 5–7%.
  - **So the floor is the tables, not the modes.** S(α,β) is tabulated at discrete temperatures,
    and any method that interpolates between tables 50 K apart is limited to about 0.1–0.4%.
  - **Possible fix:** LEAPR can generate tables at any temperature from the phonon spectrum, and
    its input ships with the evaluation (`tsl-HinH2O.leapr`). A finer table set would show whether
    the floor drops.
- **Verdict.** The thermal kernels add 2–5 modes per thermal term, the same as their cross
  sections. They share the cross-section modes' temperature splines, but a separable term carries
  a kernel row block per mode. H in H₂O is limited to its data's 0.1–0.4%. The study can accept
  that floor and treat 2–3 modes as matching the data, or fix it with a LEAPR table set at finer
  temperatures.
- **Limits.**
  - These are emission rates on a fixed spectrum, not fluxes. M6 checks the solve.
  - The hydrogen kernel is isotropic, as the code is (study 09, decision 016's deferral).
  - The upscatter check is per whole case, not per band.
  - Fixing the free-gas top moves a sliver between free gas and target at rest at lower
    temperatures.

**M6: the solver check** (`scripts/solver.py`, `results/solver-<case>.{log,json}`; the separable
path is `zerog.energy.separable` with `build_problem(separable=..., thermal_top=..., grid=...)`).

```bash
cd studies/11-temperature-separability/scripts
ZEROG_BUILD_WORKERS=8 pixi run python -u solver.py uo2-profile   # also profile-10, sfr-gradient
```

- **The separable path.** Each separable nuclide becomes a base term at its reference label
  plus pseudo-terms with densities N·aᵣ(T), which may be negative:
  - **curve modes "m"** (M2's stacked SVD): total = Δσₑₗ + Δσ꜀ + Δσ_f, so reactions other than
    these stay with the base term, which also keeps the inelastic rows, ν, χ and the angle
    tables. Elastic is emitted at rest above the free-gas top. Fission production is the base's
    times Δσ_f/σ_f,ref. `build_problem` warns if the other reactions change by more than 1e-4 of
    the total over the range;
  - **"e" entries**: each curve mode's Δσₑₗ below the top, emitted through the base's free-gas
    rows per neutron;
  - **kernel modes "t"** (M5): an SVD of (H_T/H_ref)(R_T − R_ref) over T, the lost column
    included and weighted by H_ref per hat, emitted from the base's thermal emission curve. Their
    rows sum to zero, so they conserve neutrons by construction.
  - The free-gas top is fixed at 400 kT of the training range's top (`thermal_top`,
    `fixed_top_spec`), so every label's kernel has one shape. That also applies to the full
    path it is checked against, which therefore differs from OpenMC's own top, 400 kT at each
    nuclide's temperature. An OpenMC twin of these cases would need the same fixed top.
  - With every mode kept, the separable problem reproduces the full path at a training label to
    round-off (`tests/energy/test_separable_terms.py`): removal, scatter and k to 1e-9, and an
    O16 free-gas flux to 1e-8.
  - The physics review found two bugs, both fixed before these runs: the free-gas top drifted by
    one rounding step between labels, and removal and emission didn't balance for the kernel
    modes. A re-review found Legendre orders (P_L slabs) unsupported for signed modes; they are
    now refused.
- **Cases** (fine library, study 10's settings: 1% grid, Legendre windows (8, 1.0), isotropic
  cylinder or S16 slab). Modes are M3's material counts and M5's free-gas counts: PWR U235 1 + 4,
  U238 5 + 4 and O16 2 + 5 (curve + kernel), over 300–1500 K with 900 K the reference; SFR U238
  3, Pu239 1 and Pu240 1 over 600–2000 K with 1200 K the reference, and the other SFR nuclides
  none.
  - **uo2-profile:** study 10's pin at 1200, 900 and 600 K (training labels).
  - **profile-10:** ten equal-area rings, 1375 to 675 K, a parabola in radius, at held-out
    labels only.
  - **sfr-gradient:** study 10's SFR traverse with the core in five zones from 1825 to 825 K
    (held out), the blanket's fuel at 875 K and sodium and steel at 900 K.
  - **Variants:** separable (the counts above); more (PWR 2m + 1 curve and 2t kernel modes, SFR
    m + 2 for every nuclide); at-reference (separable curves, every free-gas kernel at 900 K).
  - **Gate:** decision 014's, the worst per-cell capture or fission rate over nuclide-cell pairs
    with at least 0.1% of the cell's absorption, against the full path, with Δk.
- **The reference's inelastic rows.** Each (nuclide, label) term carries its own inelastic rows,
  about 1.7 GB per fuel label on the PWR grid, and the build peaks near four times that. Ten
  rings' full path did not fit in 31 GB (killed at 31.5 GB). Rows can't be shared exactly across
  labels either: U238's MT 5 and U235's MT 51 (from 77 eV) are broadened, and every label has
  its own reconstructed grid. So profile-10's and sfr-gradient's full paths take each fuel
  nuclide's inelastic rows at the separable reference label, as the separable path does, and
  `build_inelastic` builds identical rows once and shares them. Those two cases check the curves
  and thermal kernels at held-out temperatures. uo2-profile keeps per-label rows, so it also
  includes what fixing them costs.
- **Results:**

| Case | Variant | Δk (pcm) | **Worst gated rate** | Where | Terms | (cell, term) pairs | Build, solve (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uo2-profile | full | | | | 11 | 22 | 541, 241 |
| | separable | +0.1 | **6.0e-5** | U235 capture, cell 0 | 34 | 136 | 540, 350 |
| | more | −0.1 | 1.5e-5 | U238 capture, cell 1 | 69 | 274 | 555, 523 |
| | at-reference | +3.5 | 9.6e-4 | U238 capture, cell 4 | 21 | 82 | 280, 319 |
| profile-10 | full (shared inelastic) | | | | 33 | 37 | 386, 597 |
| | separable | +0.3 | **1.1e-4** | U235 capture, cell 0 | 34 | 354 | 542, 891 |
| | more | +0.1 | 3.7e-5 | U238 capture, cell 1 | 69 | 737 | 533, 1403 |
| | at-reference | +2.2 | 8.8e-4 | U238 capture, cell 9 | 21 | 209 | 267, 806 |
| sfr-gradient | full (shared inelastic) | | | | 47 | 500 | 359, 9133 |
| | separable | −0.4 | **1.8e-3** | Pu242 capture, cell 28 | 17 | 710 | 310, 11574 |
| | more | −0.0 | 2.0e-5 | Pu242 capture, cell 28 | 33 | 1310 | 319, 27118 |

- **The PWR pins pass.** At M3's and M5's counts, k is within 0.3 pcm and every gated rate
  within 1.1e-4, at training labels (uo2-profile) and held-out ones (profile-10). The splines
  hold between training points, and the truncation's share is small: about twice the modes
  takes the worst rate to 1.5–3.7e-5.
- **The free-gas kernel modes matter.** With every kernel at 900 K, the worst rate is 8.8–9.6e-4,
  just inside the gate, and k is off by 2–4 pcm. M5's modes cut that by a factor of 8 to 16.
- **The SFR misses the gate at M3's counts, but the method doesn't.** k is within 0.4 pcm, but
  Pu242's capture in the coldest core zone (825 K, the farthest from 1200 K) is 0.18% off. M3
  gave Pu242 no modes, because its Doppler change was below 0.1% of the homogenized core's
  rate, but the gate measures each nuclide's own rate in each cell. With two more modes per
  nuclide the worst rate falls to 2.0e-5. **So M3's material criterion undercounts minor
  nuclides against a per-nuclide gate.** M3's allotment should be per nuclide rate, as the gate
  is, or give each gated nuclide at least one mode. That costs a few terms (SFR: 17 to at most
  26), not growth with zones.
- **The march cost follows (cell, term) pairs.** The separable path runs over 6 to 10 times the
  full path's pairs in the pins and 1.4 times in the SFR, and the solve costs 1.3 to 1.5 times as
  much (3 times for SFR "more"). M3's
  folding, one effective σₛ per (cell, nuclide) before the kernel, would bring the pairs back to
  today's count, since every nuclide's modes share its kernel above the thermal range. It is
  not implemented.
- **Memory.** Peaks were 21.9 GB (uo2-profile), 31.4 GB (profile-10) and 29.5 GB (sfr-gradient),
  mostly inelastic rows, so cases run one at a time.
- **Limits.**
  - The kernel modes use the base term's H_ref per hat and the solver's actual flux within a hat,
    which is exact only where σ_T/σ_ref and the flux are flat across the hat. This matters most
    under U238's 6.7, 20.9 and 36.7 eV resonances, below the 52 eV top. The pins' 1.1e-4 bounds
    its effect here, but no exactness test covers it (the test uses O16).
  - Hats are sized on the hottest label's kT, so the coldest label's narrower kernel gets about
    2 hats per width instead of 5.
  - Separable nuclides sit at library labels; an arbitrary T needs the label set to hold it.
  - No probability tables, no S(α,β) nuclides, and no Legendre orders on the separable path.
  - One fission factor scales every chance-fission component.
  - The separable and full paths share the fixed free-gas top, so neither is OpenMC's setup.

## Decision

[Decision 017](../../docs/decisions/017-phase-3-close.md): **go.** Phase 3 closes and Phase 4
uses the per-nuclide separable form.

- Every nuclide needs at most 5 curve modes, and each free-gas kernel 2–5 more. The term count
  doesn't grow with zones, so the kill criterion does not trigger.
- The solver check passes for the PWR pins. The SFR traverse passes once every gated nuclide gets
  modes. M3's material criterion undercounted Pu242.
- DEIM isn't needed. H in H₂O is limited to 0.1–0.4% by its tables' 50 K spacing.
- Two things move on:
  - The collapse's cost against a spatial solve can only be measured in 2D or 3D (Phase 6).
  - Folding each nuclide's modes before the kernel, so the march runs over (cell, nuclide)
    pairs, is for Phase 4.
- **Data kept.** The NJOY work directories were removed as the build went. The fine library
  (`~/data/endfb80-fine/`, 3.7 GB) and the ENDF-6 sources (`~/data/endfb80-endf/`, 1.7 GB) stay
  for `tests/data/test_fine_library.py` and for rerunning this study. `results/` (18 MB) is
  gitignored.
