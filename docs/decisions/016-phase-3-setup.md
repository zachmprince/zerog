# 016: Phase 3 measures temperature separability on an NJOY library at fine temperatures

Date: 2026-11-22

## Context

Phase 3 asks whether Σ(x, E) = Σₖ Nₖ(x) Σᵣ aₖᵣ(T(x)) bₖᵣ(E) holds with few terms. Today every
(nuclide, library temperature) pair is its own term (`zerog.energy.mix.build_problem`). The march
costs scale with (cell, term) pairs, and only the library's six temperatures exist (250, 293.6,
600, 900, 1200 and 2500 K; decision 014).

Measuring a rank in temperature needs data at many temperatures from one evaluation. The OpenMC
ENDF/B-VIII.0 HDF5 library holds 0 K data for elastic scattering only, not for capture or fission.
So we cannot Doppler-broaden it ourselves. NJOY 2016.78 is in the pixi environment.

## Decision

- **Data.** The ENDF/B-VIII.0 ENDF-6 neutron and thermal scattering sublibraries come from NNDC.
  They are 310 MB and 61 MB zipped, unpacked in `~/data/endfb80-endf/` and never committed.
  `openmc.data.IncidentNeutron.from_njoy` processes them into a second HDF5 library in
  `~/data/endfb80-fine/`, which has its own `cross_sections.xml`. The settings are OpenMC's
  defaults (reconstruction tolerance 0.001) with HEATR, GASPR and PURR off: heating, gas
  production and probability tables are not used, and tables stay off as in every twin.
- **Temperatures.** Every grid includes the official library's 250, 293.6, 600, 900 and 1200 K,
  so the new library can be checked against the old one.
  - Fuel nuclides (actinides, Gd, fission products and O16, which is also in water): 250 to
    2000 K, in 25 K steps.
  - Coolant, moderator, cladding and structure (H1, Zr90, Na23, Fe56, Cr52 and Ni58): 500 to
    950 K, in 10 K steps.
- **Nuclides.** The union of study 10's cases, 28 nuclides:
  - U235, U236, U238, Pu239 to Pu242 and Am241;
  - Gd152 to Gd160 (seven isotopes);
  - Xe135, Sm149, Rh103, Tc99, Cs133 and Nd143;
  - O16, H1, Zr90, Na23, Fe56, Cr52 and Ni58.
- **The check.** At the shared temperatures the new library must match the official one closely
  enough that Phase 1's 0D k∞ (PWR at 600 K, SFR at 900 K) agree within 5 pcm. Curves are
  compared on the official grid, and the differences are recorded here. Reaction rates in the
  later milestones use our own library on both sides of every comparison, so a small offset from
  the official library does not enter any Phase 3 result.
- **Thermal scattering.** The H in H₂O file holds 18 temperatures: 284 K, 294 K, then every 25 K
  from 300 to 650 K, and 800 K. Milestone M5 uses those temperatures. It does not interpolate
  S(α, β) between them.
- **Study.** `studies/11-temperature-separability`, milestones M1 to M7 of the Phase 3 plan.
  Decision 017 closes it.

## Consequences

- **Outcome of the check (M1).** At every shared temperature, the total, elastic, capture and
  fission of all 28 nuclides are bit-identical to the official library: the same grids and the
  same values. The official library was evidently made by the same pipeline, so the fine library
  extends it in temperature without changing its data. Phase 1's PWR and SFR k-infinity agree to
  +0.0 pcm, so the secondary data match too.
- Disk: the new library is 4.0 GB, of which U235 is 1.4 GB. The build took 2.2 hours on 12
  workers, set by U235. It is deleted or kept when the phase closes.
- `zerog.data.library` reads whichever library `OPENMC_CROSS_SECTIONS` names. A study script
  points it at the new library, and the tests skip when that library is absent.
