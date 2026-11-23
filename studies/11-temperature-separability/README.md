# Study 11: temperature separability of the operator

Status: in progress (M1 and M2 done; M3 next). The setup is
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

## Decision

Pending (decision 017).
