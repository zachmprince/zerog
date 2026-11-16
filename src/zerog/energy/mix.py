"""Mixes and problems assembled for the energy subproblem.

A mix is one infinite homogeneous material at one library temperature; a problem is several
materials, each at its own temperature, on one union grid, as Phase 2's 1D reference takes them.

Each holds the grid, each term's curves, inelastic, thermal and fission kernels, and the
operators, from a composition. Densities here are the physical ones; the subproblem takes
effective densities per term separately.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from zerog.data.neutron import MT_FISSION, MT_PARTIAL_FISSION, read_reactions
from zerog.energy.elastic import thin_angle
from zerog.energy.fission import build_fission, data_top, fission_nodes
from zerog.energy.grid import interpolate
from zerog.energy.inelastic import build_inelastic
from zerog.energy.subproblem import build_operators
from zerog.energy.terms import (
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

    def material(self, name):
        """A material's densities by term."""
        return self.composition[self.materials.index(name)]

    def fission_xs(self, t):
        """Term t's fission cross section on the grid, partial reactions included."""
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
):
    """Assemble materials {material: (label, {name: atoms/b-cm})} on one union grid.

    Each distinct (nuclide, label) is one term, in order of first appearance, so a nuclide at two
    temperatures is two terms. sab maps a nuclide to its S(alpha, beta) table, taken at each of its
    terms' labels. The other arguments are as for build_mix. The macroscopic grid (curves =
    "macroscopic") holds one composition only, so it takes a single material. workers caps the
    inelastic and thermal kernel builds' process pools (by default up to the CPU count): forked
    workers grow as they touch the parent's pages, and a build over many nuclides peaked at 29 GB.
    """
    keys, rows = [], []
    for label, densities in materials.values():
        row = {}
        for name, value in densities.items():
            key = (name, label)
            if key not in keys:
                keys.append(key)
            row[key] = row.get(key, 0.0) + float(value)
        rows.append(row)
    composition = np.array([[row.get(k, 0.0) for k in keys] for row in rows])
    if curves == "macroscopic" and len(rows) > 1:
        raise ValueError("a macroscopic grid holds one composition: give one material")
    energy_min = LIBRARY_BOTTOM if energy_min is None else energy_min
    sab = sab or {}
    top = data_top(keys)
    specs = [
        thermal_spec(n, label, sab.get(n), light if awr(n) <= 1.0 else None) for n, label in keys
    ]
    specs = [s if energy_min < s.free_top else None for s in specs]
    thermal = [s for s in specs if s is not None]
    needed = np.concatenate(
        [
            fission_nodes(keys, top, energy_min),
            np.asarray(required, dtype=float),
            *[thermal_required(s, energy_min) for s in thermal],
            urr_required(keys) if bands else np.empty(0),
        ]
    )
    energy, coarse = transport_grid(
        keys,
        rtol,
        atol,
        top,
        energy_min,
        subdivide,
        required=needed[(needed > energy_min) & (needed < top)],
        thermal=thermal_grid_settings(thermal) if thermal else None,
        curves=curves,
        densities=composition[0] if curves == "macroscopic" else None,
    )
    terms = [load_term(n, label, energy) for n, label in keys]
    terms = [
        t if s is None else apply_thermal(t, s, energy) for t, s in zip(terms, specs, strict=True)
    ]
    terms = [replace(t, angle=thin_angle(t.angle, angle_tolerance)) for t in terms]
    # Order rows first, while the process is small: forked workers copy what they touch.
    names = [n for n, _ in keys]
    order_rows = _order_rows(names, terms, energy, coarse, orders) if orders else None
    inelastic = [(n, label, awr(n)) for n, label in keys]
    kernels = build_inelastic(inelastic, energy, coarse, cache=cache, workers=workers)
    if thermal:
        kernels = build_thermal(specs, energy, kernels, cache=cache, workers=workers)
    fission = build_fission(keys, energy, coarse, top)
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
