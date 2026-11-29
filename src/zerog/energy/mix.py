"""Mixes and problems assembled for the energy subproblem.

A mix is one infinite homogeneous material at one library temperature; a problem is several
materials, each at its own temperature, on one union grid, as Phase 2's 1D reference takes them.

Each holds the grid, each term's curves, inelastic, thermal and fission kernels, and the
operators, from a composition. Densities here are the physical ones; the subproblem takes
effective densities per term separately.
"""

import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from zerog.data.neutron import MT_FISSION, MT_PARTIAL_FISSION, read_reactions
from zerog.energy.elastic import thin_angle
from zerog.energy.fission import build_fission, data_top, fission_nodes
from zerog.energy.grid import interpolate
from zerog.energy.inelastic import SparseRows, build_inelastic
from zerog.energy.separable import (
    append_kernels,
    curve_modes,
    fission_factors,
    fixed_top_spec,
    kelvin,
    mode_terms,
    thermal_emission,
    thermal_modes,
    thermal_rows,
)
from zerog.energy.separable import coefficients as mode_coefficients
from zerog.energy.separable import temperatures as separable_temperatures
from zerog.energy.subproblem import build_operators
from zerog.energy.terms import (
    TermData,
    apply_thermal,
    awr,
    load_term,
    thermal_grid_settings,
    thermal_required,
    thermal_spec,
    transport_grid,
)
from zerog.energy.thermal import build_thermal
from zerog.energy.urr import build_urr, urr_required

OTHER_TOLERANCE = 1.0e-4  # of the base total; see the warning in build_problem
LIBRARY_BOTTOM = 1.0e-5  # eV, the bottom of ENDF/B-VIII.0's neutron grids
ORDER_WORKERS = 4
# Off by default: thinning angle tables to 1e-3 (absolute, in pdf units) saved nothing on study
# 03's SFR mix, and 3e-3 saved a fifth of a sweep for 1e-3 of the flux (M9). The anisotropic
# correction's cost is per node, not per cosine piece.
ANGLE_TOLERANCE = 0.0


@dataclass(frozen=True)
class Mix:
    """A mix's names, densities (atoms/b-cm), grid, curves and kernels."""

    names: list
    label: str
    densities: np.ndarray
    energy: np.ndarray
    coarse: np.ndarray
    top: float
    energy_min: float
    terms: list
    thermal: list  # ThermalTerm or None per nuclide
    ops: object
    fission: object
    timings: dict = field(default_factory=dict)  # seconds, filled by callers that time solves

    def fission_xs(self, i):
        """Nuclide i's fission cross section on the grid, partial reactions included."""
        data = read_reactions(self.names[i], self.label)
        selected = data.xs[np.isin(data.mt, (MT_FISSION, *MT_PARTIAL_FISSION))].sum(axis=0)
        return interpolate(self.energy, data.energy, selected)


def build_mix(
    densities,
    label,
    energy_min=None,
    sab=None,
    rtol=1e-3,
    subdivide=1,
    curves="all",
    required=(),
    light=None,
    cache=None,
    atol=1e-8,
    bands=0,
    orders=0,
    angle_tolerance=ANGLE_TOLERANCE,
    legendre=None,
):
    """Assemble a mix of {name: atoms/b-cm} at a library temperature label.

    energy_min defaults to the library's bottom. sab maps a nuclide to its S(alpha, beta) table.
    Thermal scattering applies to every nuclide whose free gas top lies above energy_min; light
    sets the top, in kT, for targets of awr <= 1 (terms.thermal_spec). rtol, subdivide and curves
    choose the grid (terms.transport_grid), and required energies are added to it. cache is a
    directory for inelastic and thermal kernels. bands, a power of two, turns probability tables on
    with that many band combinations (zerog.energy.urr); 0 leaves them off. orders adds elastic
    Legendre orders 1 .. orders (zerog.energy.moments), built one process per nuclide.
    angle_tolerance thins each elastic angle table's cosines (zerog.energy.elastic.thin_angle),
    the anisotropic correction's main cost; 0 keeps the library's tables. legendre, (order,
    tolerance) or None, is passed to build_operators: the truncated Legendre form of the
    anisotropic windows, an approximation, where each nuclide's tables allow it.
    """
    problem = build_problem(
        {"mix": (label, densities)},
        energy_min=energy_min,
        sab=sab,
        rtol=rtol,
        subdivide=subdivide,
        curves=curves,
        required=required,
        light=light,
        cache=cache,
        atol=atol,
        bands=bands,
        orders=orders,
        angle_tolerance=angle_tolerance,
        legendre=legendre,
    )
    return Mix(
        [name for name, _ in problem.keys],
        label,
        problem.composition[0],
        problem.energy,
        problem.coarse,
        problem.top,
        problem.energy_min,
        problem.terms,
        problem.thermal,
        problem.ops,
        problem.fission,
    )


@dataclass(frozen=True)
class Problem:
    """Several materials on one grid. Term t is the nuclide keys[t][0] at the library temperature
    label keys[t][1]; composition[m, t] is material m's density of it, in atoms/b-cm."""

    keys: list
    materials: list
    composition: np.ndarray
    energy: np.ndarray
    coarse: np.ndarray
    top: float
    energy_min: float
    terms: list
    thermal: list  # ThermalTerm or None per term
    ops: object
    fission: object
    timings: dict = field(default_factory=dict)
    # Temperature-separable terms (zerog.energy.separable): fission curves of mode terms by term
    # index, and each separable nuclide's curve and thermal modes.
    mode_fission: dict = field(default_factory=dict)
    separable: dict = field(default_factory=dict)

    def material(self, name):
        """A material's densities by term."""
        return self.composition[self.materials.index(name)]

    def fission_xs(self, t):
        """Term t's fission cross section on the grid, partial reactions included."""
        if t in self.mode_fission:
            return self.mode_fission[t]
        if len(self.keys[t]) > 2:
            return np.zeros(self.energy.shape[0])
        data = read_reactions(*self.keys[t])
        selected = data.xs[np.isin(data.mt, (MT_FISSION, *MT_PARTIAL_FISSION))].sum(axis=0)
        return interpolate(self.energy, data.energy, selected)


def build_problem(
    materials,
    energy_min=None,
    sab=None,
    rtol=1e-3,
    subdivide=1,
    curves="all",
    required=(),
    light=None,
    cache=None,
    atol=1e-8,
    bands=0,
    orders=0,
    angle_tolerance=ANGLE_TOLERANCE,
    legendre=None,
    workers=None,
    separable=None,
    grid=None,
    thermal_top=None,
):
    """Assemble materials {material: (label, {name: atoms/b-cm})} on one union grid. A density
    given as (label, atoms/b-cm) puts that nuclide at its own label within the material.

    Each distinct (nuclide, label) is one term, in order of first appearance, so a nuclide at two
    temperatures is two terms. sab maps a nuclide to its S(alpha, beta) table, taken at each of its
    terms' labels. The other arguments are as for build_mix. The macroscopic grid (curves =
    "macroscopic") holds one composition only, so it takes a single material. workers caps the
    inelastic and thermal kernel builds' process pools (by default up to the CPU count): forked
    workers grow as they touch the parent's pages, and a build over many nuclides peaked at 29 GB.

    separable maps nuclides to zerog.energy.separable.SeparableNuclide: such a nuclide is one
    base term at its reference label plus mode terms, whatever labels the materials give it, with
    densities N a_r(T) at each material's label (keys (name, reference, "m1"), (name, reference,
    "t1"), ...). grid, (energy, coarse), replaces the transport grid, so that two problems can
    share one; it must hold every node the terms require. thermal_top maps nuclides to a fixed
    free gas top in eV, in place of their threshold times kT at each label.
    """
    separable = separable or {}
    thermal_top = thermal_top or {}
    if separable and (bands or orders or curves == "macroscopic"):
        # Legendre order rows are per neutron from a positive elastic; a curve mode's elastic
        # change is signed, so its order rows would be wrong (study 11, M6 review).
        raise NotImplementedError(
            "separable terms take no probability tables, Legendre orders or macroscopic grid"
        )
    keys, rows, placed = [], [], []
    for m, (label, densities) in enumerate(materials.values()):
        row = {}
        for name, value in densities.items():
            own = label
            if isinstance(value, tuple):  # (label, density): this nuclide's own temperature
                own, value = value
            key = (name, separable[name].reference) if name in separable else (name, own)
            if key not in keys:
                keys.append(key)
            row[key] = row.get(key, 0.0) + float(value)
            if name in separable:
                placed.append((m, name, own, float(value)))
        rows.append(row)
    composition = np.array([[row.get(k, 0.0) for k in keys] for row in rows])
    if curves == "macroscopic" and len(rows) > 1:
        raise ValueError("a macroscopic grid holds one composition: give one material")
    energy_min = LIBRARY_BOTTOM if energy_min is None else energy_min
    sab = sab or {}
    for name, spec in separable.items():
        if name in sab:
            raise NotImplementedError(f"{name}: S(alpha, beta) is not separated in temperature")
        if (name, spec.reference) not in keys:
            raise ValueError(f"separable {name} is in no material")
        t = separable_temperatures(name, spec)
        for _, n, label, _ in placed:
            if n == name and not t[0] - 1e-9 <= kelvin(name, label) <= t[-1] + 1e-9:
                raise ValueError(f"{name} at {label}: temperatures must lie in [{t[0]}, {t[-1]}] K")
    top = data_top(keys)

    def spec_of(n, label):
        if n in thermal_top:
            return fixed_top_spec(n, label, thermal_top[n], sab.get(n))
        return thermal_spec(n, label, sab.get(n), light if awr(n) <= 1.0 else None)

    specs = [spec_of(n, label) for n, label in keys]
    specs = [s if energy_min < s.free_top else None for s in specs]
    thermal = [s for s in specs if s is not None]
    for name, spec in separable.items():
        if specs[keys.index((name, spec.reference))] is not None and name not in thermal_top:
            raise ValueError(f"separable {name} scatters as free gas: fix its top in thermal_top")
    needed = np.concatenate(
        [
            fission_nodes(keys, top, energy_min),
            np.asarray(required, dtype=float),
            *[thermal_required(s, energy_min) for s in thermal],
            urr_required(keys) if bands else np.empty(0),
        ]
    )
    needed = needed[(needed > energy_min) & (needed < top)]
    if grid is None:
        # A separable nuclide's grid also holds its curves' nodes and its thermal rows' reach at
        # the training range's ends. Hats are sized on the largest kT (thermal_grid_settings), so
        # the coldest label's narrower kernel gets fewer hats per width.
        extra = [(n, s.labels[i]) for n, s in separable.items() for i in (0, -1)]
        ends = [spec_of(n, label) for n, label in extra if n in thermal_top]
        settings = thermal + [s for s in ends if energy_min < s.free_top]
        energy, coarse = transport_grid(
            keys + [k for k in extra if k not in keys],
            rtol,
            atol,
            top,
            energy_min,
            subdivide,
            required=needed,
            thermal=thermal_grid_settings(settings) if settings else None,
            curves=curves,
            densities=composition[0] if curves == "macroscopic" else None,
        )
    else:
        energy, coarse = (np.asarray(g, dtype=float) for g in grid)
        missing = needed[~np.isin(needed, energy)]
        if missing.shape[0]:
            raise ValueError(f"the grid lacks {missing.shape[0]} required nodes, from {missing[0]}")
    terms = [load_term(n, label, energy) for n, label in keys]
    terms = [
        t if s is None else apply_thermal(t, s, energy) for t, s in zip(terms, specs, strict=True)
    ]
    # Curve modes of separable nuclides ("m"), after the base and ordinary terms.
    modes, mode_fission, fission_keys, other = {}, {}, list(keys), {}
    for name, spec in separable.items():
        b = keys.index((name, spec.reference))
        modes[name] = curve_modes(name, spec, energy)
        free_top = specs[b].free_top if specs[b] is not None else 0.0
        made, other[name] = mode_terms(modes[name], terms[b], free_top)
        if other[name] > OTHER_TOLERANCE:
            warnings.warn(
                f"separable {name}: reactions other than elastic, capture and fission change "
                f"by {other[name]:.1e} of the total over temperature and stay at the reference",
                stacklevel=2,
            )
        for r, (term, factor) in enumerate(zip(made, fission_factors(modes[name]), strict=True)):
            terms.append(term)
            keys.append((name, spec.reference, f"m{r + 1}"))
            specs.append(None)
            fission_keys.append((name, spec.reference, factor) if factor.any() else None)
            if factor.any():
                mode_fission[len(keys) - 1] = modes[name].delta[r, 3].copy()
    terms = [replace(t, angle=thin_angle(t.angle, angle_tolerance)) for t in terms]
    # Order rows first, while the process is small: forked workers copy what they touch.
    names = [k[0] for k in keys]
    order_rows = _order_rows(names, terms, energy, coarse, orders) if orders else None
    inelastic = [(k[0], k[1], awr(k[0])) if len(k) == 2 else None for k in keys]
    kernels = build_inelastic(inelastic, energy, coarse, cache=cache, workers=workers)
    if thermal:
        kernels = build_thermal(specs, energy, kernels, cache=cache, workers=workers)
    # Thermal pseudo-terms of separable free gas nuclides, last, with rows built here: each curve
    # mode's elastic change below the top through the base term's rows per neutron ("e"), and
    # the kernel modes ("t"); zerog.energy.separable.
    kernel_modes, entries = {}, []

    def pseudo(name, spec, tag, curve, rows_r):
        zero = np.zeros(energy.shape[0])
        base = terms[keys.index((name, spec.reference))]
        terms.append(TermData(name, f"{spec.reference}~{tag}", base.alpha, zero, zero, zero, None))
        keys.append((name, spec.reference, tag))
        specs.append(None)
        fission_keys.append(None)
        entries.append((curve, rows_r))

    for name, spec in separable.items():
        b = keys.index((name, spec.reference))
        if specs[b] is None:
            continue
        reference = thermal_rows((name, spec.reference, specs[b].free_top, energy, coarse))
        for r, curve in enumerate(thermal_emission(modes[name], specs[b].free_top)):
            pseudo(name, spec, f"e{r + 1}", curve, reference[0])
        if spec.thermal_modes:
            kernel_modes[name] = thermal_modes(
                name, spec, specs[b].free_top, energy, coarse, reference, workers=workers
            )
            for r, rows_r in enumerate(kernel_modes[name].rows):
                pseudo(name, spec, f"t{r + 1}", kernel_modes[name].curve, rows_r)
    if entries:
        kernels = append_kernels(kernels, entries)
    if order_rows is not None and entries:
        empty = [(SparseRows(*[np.zeros(coarse.shape[0], dtype=np.int64)] * 3, np.empty(0)),
                  np.zeros(coarse.shape[0]))] * orders  # fmt: skip
        order_rows = order_rows + [empty] * len(entries)
    # Densities of the mode terms: N a_r(T) at each material's label; "e" shares "m"'s.
    if separable:
        composition = np.hstack(
            [composition, np.zeros((len(rows), len(keys) - composition.shape[1]))]
        )
        column = {k: i for i, k in enumerate(keys)}
        for m, name, label, value in placed:
            t = kelvin(name, label)
            ref = separable[name].reference
            for r, a in enumerate(mode_coefficients(modes[name], t)):
                for tag in ("m", "e"):
                    if (name, ref, f"{tag}{r + 1}") in column:
                        composition[m, column[(name, ref, f"{tag}{r + 1}")]] += value * a
            if name in kernel_modes:
                for r, a in enumerate(kernel_modes[name].at(t)):
                    composition[m, column[(name, ref, f"t{r + 1}")]] += value * a
    fission = build_fission(fission_keys, energy, coarse, top)
    ops = build_operators(
        energy,
        np.array([t.total for t in terms]),
        np.array([t.elastic for t in terms]),
        [t.alpha for t in terms],
        [t.angle for t in terms],
        kernels,
        build_urr(keys, energy, bands) if bands else None,
        order_rows,
        legendre,
    )
    return Problem(
        keys,
        list(materials),
        composition,
        energy,
        coarse,
        top,
        energy_min,
        terms,
        specs,
        ops,
        fission,
        mode_fission=mode_fission,
        separable={n: (modes[n], kernel_modes.get(n), other[n]) for n in separable},
    )


def _one_term_rows(term, a, energy, coarse, orders):
    from zerog.energy.moments import elastic_order_rows

    return elastic_order_rows(term.angle, a, energy, term.elastic, coarse, orders)


def _order_rows(names, terms, energy, coarse, orders):
    """Each term's elastic rows for orders 1 .. orders, a process per term where fork exists."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    work = [(t, awr(n), energy, coarse, orders) for n, t in zip(names, terms, strict=True)]
    # Compile the kernels here first, on a three-node coarse grid, so workers don't all compile.
    small = np.array([coarse[0], coarse[0] * 0.5, coarse[0] * 0.25])
    _one_term_rows(terms[0], awr(names[0]), energy, small, orders)
    if "fork" not in multiprocessing.get_all_start_methods():
        return [_one_term_rows(*w) for w in work]
    context = multiprocessing.get_context("fork")
    # Forked workers grow as they touch the parent's pages: twelve forked after the kernels were
    # built ran a 31 GB machine out of memory.
    with ProcessPoolExecutor(min(len(work), ORDER_WORKERS), mp_context=context) as pool:
        return list(pool.map(_one_term_rows, *zip(*work, strict=True)))
