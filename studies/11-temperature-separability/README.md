# Study 11: temperature separability of the operator

Status: in progress (M1 done; M2 next). The setup is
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

## Decision

Pending (decision 017).
