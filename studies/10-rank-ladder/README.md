# Study 10: the space-energy rank of real-data pin cells, lattices and traverses

Status: done (milestones M7, M8 and M9; the SFR cases planned as study 11 are here). The decision
is [015](../../docs/decisions/015-phase-2-close.md).

## Question

Does the rank of ψ(x, Ω, E) stay small with real data, over the full energy range, for PWR and SFR
heterogeneity? Phase 2's gate: pin and small-cluster cases reach 0.1% reaction rates in about 100
modes or fewer, and rank grows slower than linearly with distinct pin types.

## Method

- **Reference.** The full-order reference of study 09 (`zerog.space.reference`), solved for k with
  the last sweep's angular flux kept.
  - Pins are white cylinders: MOC, 4 offsets per ring, 4 polar angles.
  - Lattices and traverses are slabs: double-Gauss S16.
  - All scatter at order 0. The grid is 1% (rtol 1e-2, subdivide 1), with the Legendre form
    `(8, 1.0)`.
- **Metric** (decision 014, `zerog.analysis.rank`):
  - the best rank-M truncation of ψ, separated as (x, Ω) × E in the lethargy × volume × angle
    norm, and of φ as x × E;
  - the error is the worst per-cell capture or fission rate error, over nuclide-cell pairs
    carrying at least 1e-3 of their cell's absorption;
  - the tables give the modes past which that error stays below 1% and 0.1%.
- **Cases** (`scripts/cases.py`) vary one thing at a time:
  - pins at 600 K: UO2 3.1%; the same with fuel rings at 1200, 900 and 600 K; PWR MOX (8% Pu);
    gadolinia (8 wt% Gd2O3, 10 fuel rings); burned-like (Pu, U236 and lumped fission products);
  - six-pin reflected slab lattices with 1, 2, 3, 4 and 6 distinct pin types, from UO2 3.1% (a),
    UO2 4.5% (b), MOX (c), gadolinia (d), burned (e) and UO2 at 900 K (f);
  - three UO2 pins and a 10 cm water reflector with a vacuum edge;
  - SFR slabs, 30 cm of study 03's homogenized core reflected at its centre, then 20 cm of
    depleted-UO2 blanket, or of steel and sodium, to vacuum.
- **Checks.**
  - The UO2 pin was rerun on decision 010's grid, to see whether the 1% grid understates rank.
  - Banding (M9) separates the UO2 pin at 100 keV and 4 eV, and the SFR traverses at 100 keV.
    It pools the bands' modes by singular value and counts unknowns as Σ_b M_b (N_E,b + entries).

```bash
cd studies/10-rank-ladder/scripts
```

```bash
pixi run python -u ladder.py lattice-aabbcc
```

`--bands 1e5 4` adds the banded separation. `results/` (summaries only) is gitignored. ψ is held
in memory, 1.6 to 5.9 GB per case. Kernel builds over many nuclides need `ZEROG_BUILD_WORKERS`
(6 for the six-type lattice, which peaked at 31 GB).

## Result

| Case | Nodes | Cells | Modes, 1% | Modes, 0.1% | φ only, 0.1% |
| --- | --- | --- | --- | --- | --- |
| UO2 pin | 173,295 | 9 | 17 | 28 | 8 |
| UO2 pin, decision 010's grid | 508,160 | 9 | 17 | 28 | 8 |
| UO2, temperature profile | 207,604 | 9 | 17 | 41 | 9 |
| MOX pin | 232,285 | 9 | 18 | 31 | 9 |
| Burned pin | 286,522 | 9 | 17 | 29 | 8 |
| Gadolinia pin | 212,944 | 14 | 37 | 68 | 10 |
| Lattice, 1 type (aaaaaa) | 173,295 | 72 | 20 | 27 | 5 |
| Lattice, 2 types (aaabbb) | 173,295 | 72 | 23 | 45 | 16 |
| Lattice, 3 types (aabbcc) | 232,285 | 72 | 40 | 68 | 27 |
| Lattice, 4 types (aabbcd) | 272,335 | 72 | 98 | **171** | 37 |
| Lattice, 6 types (abcdef) | 352,773 | 72 | 100 | **208** | 45 |
| UO2 pins + water reflector | 173,295 | 56 | 35 | 55 | 22 |
| SFR core and blanket | 244,110 | 50 | 12 | 22 | 11 |
| SFR core and reflector | 244,110 | 50 | 23 | 57 | 15 |

**Single pins.**

- Every pin passes, with 28 to 68 modes against 173k to 509k energy points. Real data costs
  about 1.6 times study 00's synthetic toy (17 modes).
- The grid doesn't matter: decision 010's grid, three times as fine, gives the same 17 and 28.
- Temperature adds the most of the smooth changes, 41 against 28. Gadolinia's sharp rim
  shielding costs most: 68.

**Clusters.**

- Rank grows with distinct pin types at least linearly: 27, 45, 68, 171 and 208 for 1, 2, 3, 4
  and 6 types. That is about 20 modes per type through MOX, and Gd adds about 100 by itself.
- Six identical pins need what one pin does (27 against 28), so the number of pins alone costs
  nothing.
- A reflector costs as much as a second pin type (55).

**SFR.** Long mean free paths keep the core–blanket traverse cheap: 22 modes. The core–reflector
traverse needs 57, driven by the spectral shift into steel.

**Banding (M9).** Bands always need more modes, but fewer unknowns, since each band's modes span
only its own energies:

| Case | Global modes, 0.1% | Banded modes | Banded / global unknowns, 1% and 0.1% |
| --- | --- | --- | --- |
| UO2 pin, 3 bands | 28 | 40 (11, 24, 5) | 0.51, 0.60 |
| SFR core and blanket, 2 bands | 22 | 36 (16, 20) | 0.75, 0.81 |
| SFR core and reflector, 2 bands | 57 | 98 (48, 50) | 0.94, 0.86 |

**Limits.**

- Hydrogen's thermal scattering is isotropic (study 09: H1 capture 0.5–1.3% high in water).
- The lattices are 1D slabs of six pins, not 2D assemblies.
- The temperatures are tabulated points.
- These are SVD lower bounds; a greedy PGD will need more modes (Phase 4).

## Decision

**Pins, traverses and clusters of up to three pin types pass.** Clusters with four and six types
need 171 and 208 modes, and rank grows at least linearly with distinct pin types. By the plan's
own criterion, spatial localization (assembly-local expansions) is mandatory in Phase 6.

Banding is a modest gain in unknowns (15–50%) at the cost of more modes and solves. It stays an
option for PGD, not a default.

See [decision 015](../../docs/decisions/015-phase-2-close.md).
