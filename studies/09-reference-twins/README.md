# Study 09: the 1D full-order reference against OpenMC

Status: done (milestone M6). The setup is [decision 014](../../docs/decisions/014-phase-2-setup.md).

## Question

Phase 2 measures the space-energy rank of a full-order reference: pointwise energy on 1D cells, by
the energy march with a cell axis (`zerog.space.reference`). Before its rank numbers count, does
that reference reproduce OpenMC on pin cells with the same data, within 100 pcm in k and 0.5% in
gated per-cell rates?

## Method

Three pin cells, defined in `scripts/cases.py`, which both codes read:

- **pwr-cylinder:** UO2 (3.1 wt%), Zr90 clad and water at 600 K. White boundary at the
  Wigner-Seitz radius of a 1.26 cm pitch, 5 fuel rings, 1 clad, 3 water.
- **pwr-slab:** the same materials in a reflected slab with the same volume fractions, 8, 2 and
  6 cells.
- **sfr-cylinder:** MOX, steel and sodium at 900 K, cut off at 50 eV as in study 03. White
  boundary at the Wigner-Seitz radius of a 1.1 cm hexagonal pitch.

The twins are in [`benchmarks/06-pin-cells`](../../benchmarks/06-pin-cells):

- 1e6 particles × 100 active batches, with probability tables off;
- k to 6–11 pcm, and fuel-cell rates to 0.03% at most;
- each ZeroG cell is its own OpenMC cell.

ZeroG runs on decision 010's grid (rtol 1e-3, subdivide 2), with the Legendre form `(8, 1.0)`.
Discretization:

- The slab is double-Gauss S16, scattering at order 0.
- The cylinder is MOC with 4 offsets per ring and 4 polar angles. It scatters isotropically.

Gated rates are those whose twin sd is at most 0.1%.

```bash
cd studies/09-reference-twins/scripts
```

```bash
pixi run python -u run.py pwr-cylinder --save
```

`run.py --help` lists the grid and discretization options; `results/` is gitignored.

## Result

| Case | Nodes | k − twin | Worst gated rate | Flux bins, rms z | Solve |
| --- | --- | --- | --- | --- | --- |
| sfr-cylinder | 836,778 | +11.0 pcm (twin 6.4) | O16 capture −0.064% (1.7 sd) | 1.1–1.2 | 785 s |
| pwr-cylinder | 508,160 | −29.8 pcm (twin 10.1) | **H1 capture, water, +0.556%** | 2.1–3.7 | 505 s |
| pwr-slab | 508,160 | +16.4 pcm (twin 10.8) | **H1 capture, water, +1.25%** | 2.7–7.5 | 349 s |

Every k passes. Every SFR rate passes, and its spectrum agrees with the twin's to noise. In the
PWR cells every rate passes except hydrogen capture in the water. Excluding H1, the worst is U238
fission in the central fuel cell: +0.15% in the cylinder, +0.25% in the slab.

**The H1 gap is spatial, not spectral.**

- Below 0.625 eV the fuel's flux matches the twin to 0.03%, while the water's is 0.37% high
  (cylinder) and 0.85% high (slab). Thermal neutrons stay in the moderator too long.
- That is the signature of isotropic scattering, which overstates hydrogen's transport cross
  section.
- Hydrogen is free gas below 4e4 kT (about 2 keV) and S(alpha, beta) below 4 eV. Both are order 0
  only (decision 012), so hydrogen's lab anisotropy (mu-bar near 2/3) is missing over the whole
  range that thermalizes it.
- The slab, where streaming is all along one axis, shows twice the gap.
- Doubling the cylinder's tracks and polar angles moved H1 capture from +0.556% to +0.538%, and k
  from −30 to −37 pcm, so the gap isn't the discretization.

**Smaller items.**

- U238 resonance bins in the fuel (36, 102 and 190 eV) are 1–1.5% high, at 11 to 18 sd. That
  is likely the rim's self-shielding with 5 equal-area flat-source rings.
- One twin bin at 1.5e-5 eV holds a single event. Bins with twin sd above 30% are excluded from
  the z statistics.

**Fixes on the way.**

- On a 1% grid with no subdivision, the SFR cell was +232 pcm off. All of it was a softer
  spectrum, the same in fuel and sodium. That is study 04's 0D finding for coarse grids, so the
  comparison moved to decision 010's grid.
- The thermal block's Krylov vectors carry fluxes near 1e-318, where the node solves' relative
  test could never pass. Changes below 1e-280 now count as converged.
- Bin integrals now interpolate F at the twin's bin edges. Dropping the end pieces had biased
  every region's flux 0.2–0.4% low.

## Decision

**Go for the rank ladder, with the H1 gap recorded as a physics limit of the reference.**

- The ladder measures rank against our own reference, so a 0.5–1% moderator thermal-flux bias
  should not move mode counts materially.
- Anisotropic thermal scattering is a tracked item. It needs order-1 rows for free gas and
  S(alpha, beta), plus P1 sources in the cylinder's MOC. A transport correction would be the
  cheaper approximation.
- 2D lattices (Phase 6) will need it before their pin powers are gated.
