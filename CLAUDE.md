# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

ZeroG is a research code for a deterministic full-core neutron transport solver with **no multigroup library**. The angular flux is a PGD (proper generalized decomposition) expansion ψ(x,Ω,E) ≈ Σₘ Xₘ(x,Ω) εₘ(E), with the energy modes εₘ on a pointwise grid built directly from evaluated nuclear data. It starts with PWR benchmarks but must assume nothing LWR-specific (SFR cases are an early second target: no thermal spectrum, square lattices or water assumptions in core code).

Phases 0 to 3 are closed; Phase 4 (the PGD algorithm on 1D and 2D) is next.

- **Phase 1:** `src/zerog/data/` holds the nuclear data readers and union grid. `src/zerog/energy/` holds the 0D energy subproblem (`subproblem.solve_energy`): elastic, inelastic, thermal (free gas, S(α,β)), fission, probability-table bands and Legendre orders, with `mix.build_mix` and `eigen.solve_k` around it. Gate results are in `docs/decisions/012-phase-1-close.md`.
- **Solver speed (study 08, decision 013):** the solver is 5 to 10 times faster, exact by default. An opt-in Legendre form of the anisotropic window (`legendre=(8, 1.0)`) is held to an error budget against the exact path. The 10 s speed target is still unmet.
- **Phase 2's full-order 1D reference:**
  - The march (`subproblem._march`) runs over (cell, term) pairs, with a per-node geometry stage: 0D, slab (`space/slab.py`: step characteristics, double-Gauss S_N, P_L) or annular cylinder (`space/cylinder.py`: MOC, white boundary, isotropic).
  - `space/reference.py` builds slab and cylinder spaces and solves fixed-source and k problems.
  - `mix.build_problem` assembles several materials and temperatures on one union grid.
  - `analysis/rank.py` does the SVD truncation paths.
  - The 0D subproblem stays bit-identical to Phase 1's. Check any kernel change against a saved regression baseline.
- **Phase 2 verdict (`docs/decisions/015-phase-2-close.md`):** conditional go.
  - Pins need 28 to 68 modes for 0.1% rates.
  - Rank grows at least linearly with distinct pin types (27 to 208 modes for 1 to 6 types), so Phase 6 must localize.
  - Hydrogen's thermal scattering is still isotropic (study 09: H1 capture in water 0.5–1.3% high).
- **Phase 3 verdict (`docs/decisions/017-phase-3-close.md`):** go. Study 11 is the evidence.
  - σ(E,T) ≈ σ_ref + Σᵣ aᵣ(T) Δbᵣ(E), one stacked SVD per nuclide with splines in √T, needs at most
    5 modes per nuclide for 0.1% rates, plus 2–5 per free-gas kernel. The term count does not grow
    with temperature zones.
  - `zerog.data.separable` makes the modes. `build_problem(separable=..., thermal_top=...)`, via
    `zerog.energy.separable`, gives base, curve-mode ("m"), free-gas elastic ("e") and kernel-mode
    ("t") terms with densities N·aᵣ(T), which may be negative. It refuses probability tables,
    S(α,β) nuclides and Legendre orders.
  - M6 passes for PWR pins (≤ 0.3 pcm, ≤ 1.1e-4 rates). Allot modes against per-nuclide rates,
    not material totals: M3's counts left SFR Pu242 at 1.8e-3.
  - Not done: folding each nuclide's modes before the kernel, so the march runs over (cell,
    nuclide) pairs. The separable march costs 1.3–1.5 times the full path's without it.
  - The fine-temperature NJOY library is `~/data/endfb80-fine/cross_sections.xml` (25 K fuel
    steps, 10 K coolant). Point `OPENMC_CROSS_SECTIONS` at it in study scripts.
- **Practical limits:**
  - Every (nuclide, label) term carries its own inelastic rows (about 1.7 GB per fuel label on a
    PWR grid). Ten fuel temperatures don't fit in 31 GB, and cases run one at a time.
  - Parallelizing over cells inside the march is slower; run independent cases in parallel instead.
  - Builds over many nuclides need `build_problem(workers=...)`, `ZEROG_BUILD_WORKERS` in study scripts, to stay in memory.
- `pgd/` and `mesh/` are still empty.

The development plan lives in `Pointwise-Energy PGD Transport Development Plan.md` in the repo root. It is deliberately **untracked and not in `.gitignore`**; never `git add -A` blindly, and never commit it.

## Commands

Development happens in WSL (Ubuntu), in `~/projects/zerog` on the Linux filesystem. Environments are managed by `pixi` (conda-forge), with all dependencies declared in `[tool.pixi.*]` in `pyproject.toml`; `[project] dependencies` is intentionally empty. Python is pinned to 3.13 because conda-forge's `openmc` is only built for it. Add dependencies with `pixi add`, not `pip`/`uv`.

```bash
pixi install                     # create/update the environment
pixi run pytest                  # all tests (also: pixi run test)
pixi run pytest tests/test_x.py::test_name   # single test
pixi run ruff check              # lint (also: pixi run lint)
pixi run ruff format             # format (also: pixi run fmt)
```

Nuclear data comes from the `OPENMC_CROSS_SECTIONS` env var (ENDF/B-VIII.0 HDF5 library) and is never committed. GitHub access from WSL is HTTPS via `gh` (installed in `~/.local/bin`).

## Architecture

One package, `zerog`, with a module per PGD subproblem:

- `data/`: OpenMC HDF5 reader, union energy grid, temperature interpolation and temperature modes (`separable`), S(α,β), unresolved-range probability tables (built)
- `energy/`: 0D slowing-down/thermalization solve (the PGD energy subproblem), kernel Legendre moments, and the march over (cell, term) pairs that the 1D reference runs on (built)
- `space/`: 1D reference transport, slab and annular cylinder (built); DG-FEM S_N, the PGD spatial subproblem, one-group (planned)
- `pgd/`: driver, subproblem coupling, update step, eigenvalue iteration (planned)
- `mesh/`: Gmsh/meshio input, composition and temperature fields per element (planned)
- `analysis/`: twin comparison and SVD rank tools (built), error metrics

Outside the package: `studies/NN-name/` (each answers one question; README with question, method, result, decision), `benchmarks/` (OpenMC twin models and cached reference results), `docs/decisions/` (one short record per decision).

Key design constraints that span modules:

- The energy subproblem takes effective densities per nuclide-temperature term (removal and each scattering order), a streaming coefficient and a source, and returns ε(E). Design it with that interface from the start.
- Cross sections are separable, Σ(x,E) = Σₖ Nₖ(x) Σᵣ aₖᵣ(T(x)) bₖᵣ(E), with few terms per nuclide (decision 017); keep the per-nuclide form so Nₖ(x) stays exact under burnup.
- Spatial subproblems may have effective scattering ratios > 1 or negative, so Krylov solves go through a thin interface (apply operator, apply preconditioner, solve) so SciPy and petsc4py can be swapped without touching physics code.
- Python/Numba is a prototype; profiled hot paths are later ported to a C++/Kokkos core, with the Python version kept as the test oracle.

## Conventions

- **Units everywhere:** eV, cm, barns, atoms/barn-cm, kelvin. Energy arrays run high to low; lethargy is the integration variable.
- **Kernels:** flat NumPy arrays and Numba-compilable functions with no Python objects inside (GPU port should be mechanical). Keep layouts array-based and batched.
- **Tests:** every physics kernel needs an analytic check or a comparison against `openmc.data` before use in a study.
- **Validation:** each study gets an OpenMC twin with the same geometry, data and settings. Turn OpenMC's unresolved-range probability tables off until we implement ours.
- **Data and results:** never commit nuclear data; results larger than a few MB stay out of git. Disk is tight: kernel caches are opt-in (`ZEROG_KERNEL_CACHE`), and study outputs and caches should be cleaned up when a study is done.
- Ruff line length is 100.
