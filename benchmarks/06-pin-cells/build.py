"""OpenMC twins of study 09: the pin cells of ZeroG's 1D full-order reference.

Usage: build.py <case> <particles per batch> <active batches>. Geometry and materials are read from
study 09's cases.py; every ZeroG cell is its own OpenMC cell so that per-cell tallies line up.
Cylinders are concentric z-cylinders with a white outer boundary, infinite in z; the slab is
x-planes from 0 to the half-pitch, reflective at both ends and effectively infinite in y and z.
Probability tables are off, every material is at the case's temperature (nearest, 1 K tolerance)
and neutrons are killed below the case's energy_min, if it has one, as ZeroG's grid ends there.
Statepoints go to results/<case>/, gitignored apart from the small summary in <case>.json.
"""

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import openmc

HERE = Path(__file__).parent
STUDY = HERE.parents[1] / "studies" / "09-reference-twins" / "scripts"
sys.path.insert(0, str(STUDY))
from cases import CASES, FLUX_BINS_PER_LETHARGY, LIBRARY_BOTTOM, cells  # noqa: E402

SEED = 20261107
INACTIVE = 20
ENERGY_MAX = 2.0e7  # eV, the lowest top of the library's grids for these nuclides
FAR = 1.0e3  # cm, the slab's reflective y and z planes
SCORES = ["(n,gamma)", "fission", "nu-fission", "absorption"]


def _materials(spec):
    materials = {}
    for name, densities in spec["materials"].items():
        material = openmc.Material(name=name)
        for nuclide, density in densities.items():
            material.add_nuclide(nuclide, density)
        material.set_density("atom/b-cm", sum(densities.values()))
        material.temperature = spec["temperature"]
        for nuclide, table in spec["sab"].items():
            if nuclide in densities:
                material.add_s_alpha_beta(table)
        materials[name] = material
    return materials


def _cells(spec, names, edges, materials):
    """One OpenMC cell per ZeroG cell, in ZeroG's order."""
    outer = len(edges) - 1
    result = []
    if spec["geometry"] == "cylinder":
        top = openmc.ZPlane(FAR, boundary_type="reflective")
        bottom = openmc.ZPlane(-FAR, boundary_type="reflective")
        surfaces = [
            openmc.ZCylinder(r=r, boundary_type=spec["boundary"] if i == outer else "transmission")
            for i, r in enumerate(edges)
        ]
        for i, name in enumerate(names):
            region = -surfaces[i] & +bottom & -top
            if i > 0:
                region &= +surfaces[i - 1]
            result.append(openmc.Cell(fill=materials[name], region=region))
    else:
        planes = [openmc.XPlane(0.0, boundary_type="reflective")]
        planes += [
            openmc.XPlane(x, boundary_type=spec["boundary"] if i == outer else "transmission")
            for i, x in enumerate(edges)
        ]
        yz = (
            +openmc.YPlane(-FAR, boundary_type="reflective")
            & -openmc.YPlane(FAR, boundary_type="reflective")
            & +openmc.ZPlane(-FAR, boundary_type="reflective")
            & -openmc.ZPlane(FAR, boundary_type="reflective")
        )
        for i, name in enumerate(names):
            region = +planes[i] & -planes[i + 1] & yz
            result.append(openmc.Cell(fill=materials[name], region=region))
    return result


def build(name, particles, active):
    spec = CASES[name]
    names, edges = cells(name)
    materials = _materials(spec)
    geometry_cells = _cells(spec, names, edges, materials)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = particles
    settings.batches = INACTIVE + active
    settings.inactive = INACTIVE
    settings.seed = SEED
    settings.photon_transport = False
    settings.ptables = False
    settings.temperature = {"method": "nearest", "tolerance": 1.0}
    energy_min = spec["energy_min"]
    if energy_min is not None:
        settings.cutoff = {"energy_neutron": energy_min}
    # Watt neutrons spread uniformly over a box around the fuel, kept only in fissionable cells.
    fuel_edge = max(e for m, e in zip(names, edges, strict=True) if m == "fuel")
    if spec["geometry"] == "cylinder":
        box = openmc.stats.Box((-fuel_edge, -fuel_edge, -1.0), (fuel_edge, fuel_edge, 1.0))
    else:
        box = openmc.stats.Box((0.0, -1.0, -1.0), (fuel_edge, 1.0, 1.0))
    settings.source = openmc.IndependentSource(
        space=box, energy=openmc.stats.Watt(), constraints={"fissionable": True}
    )

    # k is OpenMC's combined estimator, from the statepoint; the tallies are rates and flux.
    tallies = []
    for material_name in materials:
        mine = [c for c, m in zip(geometry_cells, names, strict=True) if m == material_name]
        rates = openmc.Tally(name=f"rates-{material_name}")
        rates.filters = [openmc.CellFilter(mine)]
        rates.nuclides = list(spec["materials"][material_name])
        rates.scores = SCORES
        rates.estimator = "tracklength"
        tallies.append(rates)

    bottom = LIBRARY_BOTTOM if energy_min is None else energy_min
    n_bins = int(np.log(ENERGY_MAX / bottom) * FLUX_BINS_PER_LETHARGY)
    edges_e = np.geomspace(bottom, ENERGY_MAX, n_bins + 1)
    flux = openmc.Tally(name="flux")
    flux.filters = [openmc.MaterialFilter(list(materials.values())), openmc.EnergyFilter(edges_e)]
    flux.scores = ["flux"]
    flux.estimator = "tracklength"
    tallies.append(flux)

    model = openmc.Model(
        openmc.Geometry(geometry_cells),
        openmc.Materials(materials.values()),
        settings,
        openmc.Tallies(tallies),
    )
    return model, names, edges, geometry_cells, materials


def main():
    name, particles, active = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    spec = CASES[name]
    work = HERE / "results" / name
    work.mkdir(parents=True, exist_ok=True)
    for old in work.glob("statepoint.*.h5"):
        old.unlink()
    model, names, edges, geometry_cells, materials = build(name, particles, active)
    statepoint = model.run(cwd=work, output=False)
    for extra in ("summary.h5", "tallies.out"):
        (work / extra).unlink(missing_ok=True)
    for xml in work.glob("*.xml"):
        xml.unlink()

    cell_index = {c.id: i for i, c in enumerate(geometry_cells)}
    with openmc.StatePoint(statepoint) as sp:
        cell_rates = [
            {
                "cell": i,
                "material": names[i],
                "outer_edge": edges[i],
                "rates": [],
            }
            for i in range(len(names))
        ]
        for material_name in materials:
            tally = sp.get_tally(name=f"rates-{material_name}")
            for row in tally.get_pandas_dataframe().to_dict("records"):
                cell_rates[cell_index[int(row["cell"])]]["rates"].append(
                    {k: row[k] for k in ("nuclide", "score", "mean", "std. dev.")}
                )

        flux = sp.get_tally(name="flux")
        energy = flux.find_filter(openmc.EnergyFilter).bins
        n_e = energy.shape[0]
        mean = flux.mean.reshape(len(materials), n_e)
        std = flux.std_dev.reshape(len(materials), n_e)
        regions = {
            material_name: {"flux": mean[j].tolist(), "flux_std": std[j].tolist()}
            for j, material_name in enumerate(materials)
        }
        summary = {
            "case": name,
            "provenance": {
                "inputs_sha256": hashlib.sha256(
                    (STUDY / "cases.py").read_bytes() + Path(__file__).read_bytes()
                ).hexdigest(),
                "openmc_version": openmc.__version__,
                "library": "ENDF/B-VIII.0 HDF5, endfb-viii.0-hdf5",
                "seed": SEED,
                "particles": particles,
                "batches": INACTIVE + active,
                "inactive": INACTIVE,
                "cutoff": spec["energy_min"],
                "ptables": False,
                "date": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            "geometry": spec["geometry"],
            "boundary": spec["boundary"],
            "temperature": spec["temperature"],
            "k": sp.keff.nominal_value,
            "k_std": sp.keff.std_dev,
            # Tallies are per source neutron: OpenMC normalizes each batch to one starting neutron.
            "cells": cell_rates,
            "edges_low": energy[:, 0].tolist(),
            "edges_high": energy[:, 1].tolist(),
            "regions": regions,
        }
    (HERE / f"{name}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
