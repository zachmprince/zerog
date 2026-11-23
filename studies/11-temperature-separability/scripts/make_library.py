"""Build study 11's fine-temperature HDF5 library from ENDF/B-VIII.0 ENDF-6 files with NJOY.

Decision 016 sets the nuclides, temperatures and NJOY settings: OpenMC's defaults (reconstruction
tolerance 0.001), with HEATR, GASPR and PURR off. NJOY runs at most CHUNK temperatures per call,
and the chunks' ACE tables are merged into one IncidentNeutron per nuclide, as
openmc.data.IncidentNeutron.from_njoy does for one call (0 K elastic from the PENDF, fission
energy release from the evaluation).

    pixi run python -u make_library.py [--workers 16] [--only U238 O16]

Inputs from ~/data/endfb80-endf/ENDF-B-VIII.0_neutrons, output to ~/data/endfb80-fine/ with its
own cross_sections.xml. A nuclide whose .h5 already exists is skipped.
"""

import argparse
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
from pathlib import Path

import numpy as np
import openmc.data
from openmc.data.endf import Evaluation, get_head_record, get_tab1_record

ENDF = Path.home() / "data/endfb80-endf/ENDF-B-VIII.0_neutrons"
OUT = Path.home() / "data/endfb80-fine"
CHUNK = 10  # temperatures per NJOY run

# The official library's temperatures, kept in every grid so the libraries can be compared.
SHARED = (250.0, 293.6, 600.0, 900.0, 1200.0)
FUEL_GRID = np.arange(250.0, 2000.0 + 1.0, 25.0)
COOLANT_GRID = np.arange(500.0, 950.0 + 1.0, 10.0)

FUEL = [
    "U235",
    "U236",
    "U238",
    "Pu239",
    "Pu240",
    "Pu241",
    "Pu242",
    "Am241",
    "Gd152",
    "Gd154",
    "Gd155",
    "Gd156",
    "Gd157",
    "Gd158",
    "Gd160",
    "Xe135",
    "Sm149",
    "Rh103",
    "Tc99",
    "Cs133",
    "Nd143",
    "O16",
]
COOLANT = ["H1", "Zr90", "Na23", "Fe56", "Cr52", "Ni58"]


def temperatures(name):
    grid = FUEL_GRID if name in FUEL else COOLANT_GRID
    return sorted(set(np.round(grid, 1).tolist()) | set(SHARED))


def endf_file(name):
    symbol = name.rstrip("0123456789")
    mass = int(name[len(symbol) :])
    z = openmc.data.ATOMIC_NUMBER[symbol]
    return ENDF / f"n-{z:03d}_{symbol}_{mass:03d}.endf"


def build(name):
    """Run NJOY in chunks of temperatures and write name.h5; returns (name, seconds, MB)."""
    start = time.time()
    target = OUT / "neutron" / f"{name}.h5"
    filename = str(endf_file(name))
    temps = temperatures(name)
    data = None
    with tempfile.TemporaryDirectory(dir=OUT / "tmp") as tmp:
        for c in range(0, len(temps), CHUNK):
            chunk = temps[c : c + CHUNK]
            out = Path(tmp) / f"chunk{c}"
            out.mkdir()
            kwargs = {
                "output_dir": str(out),
                "acer": str(out / "acer"),
                "pendf": str(out / "pendf"),
                "broadr": str(out / "broadr"),
                "heatr": False,
                "gaspr": False,
                "purr": False,
            }
            openmc.data.njoy.make_ace(filename, chunk, stdout=False, **kwargs)
            lib = openmc.data.ace.Library(kwargs["acer"])
            for table in lib.tables:
                if data is None:
                    data = openmc.data.IncidentNeutron.from_ace(table)
                else:
                    data.add_temperature_from_ace(table)
            if c == 0:
                pendf = Evaluation(kwargs["pendf"])
                file_obj = StringIO(pendf.section[3, 2])
                get_head_record(file_obj)
                _, xs = get_tab1_record(file_obj)
        ev = Evaluation(filename)
        data.name = ev.gnds_name
        if "0K" not in data.energy:
            data.energy["0K"] = xs.x
            data[2].xs["0K"] = xs
        if (1, 458) in ev.section:
            data.fission_energy = openmc.data.FissionEnergyRelease.from_endf(ev, data)
        partial = target.with_suffix(".partial")
        data.export_to_hdf5(partial, "w")
        partial.rename(target)
    return name, time.time() - start, target.stat().st_size / 1e6


OFFICIAL_THERMAL = Path.home() / "data/endfb80/endfb-viii.0-hdf5/thermal/c_H_in_H2O.h5"


def write_index():
    """Index the built nuclides, plus a link to the official H in H2O table: until M5, both
    libraries share the same S(alpha, beta) data."""
    library = openmc.data.DataLibrary()
    for path in sorted((OUT / "neutron").glob("*.h5")):
        library.register_file(path)
    thermal = OUT / "thermal" / OFFICIAL_THERMAL.name
    thermal.parent.mkdir(exist_ok=True)
    if not thermal.exists():
        thermal.symlink_to(OFFICIAL_THERMAL)
    library.register_file(thermal)
    library.export_to_xml(OUT / "cross_sections.xml")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--index", action="store_true", help="only rewrite cross_sections.xml")
    args = parser.parse_args()
    if args.index:
        write_index()
        return
    if shutil.which("njoy") is None:
        raise SystemExit("njoy is not on PATH; run inside pixi")
    (OUT / "neutron").mkdir(parents=True, exist_ok=True)
    (OUT / "tmp").mkdir(exist_ok=True)
    names = args.only or FUEL + COOLANT
    todo = [n for n in names if not (OUT / "neutron" / f"{n}.h5").exists()]
    # Largest evaluations first, so the long ones start early.
    todo.sort(key=lambda n: -endf_file(n).stat().st_size)
    print(f"{len(todo)} nuclides to build, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(build, n): n for n in todo}
        for future in as_completed(futures):
            try:
                name, seconds, mb = future.result()
                print(
                    f"{name}: {len(temperatures(name))} T, {seconds:.0f} s, {mb:.0f} MB", flush=True
                )
            except Exception as error:  # report and carry on with the rest
                print(f"{futures[future]}: FAILED {error!r}", flush=True)
    write_index()
    total = sum(p.stat().st_size for p in (OUT / "neutron").glob("*.h5")) / 1e9
    print(f"library: {OUT / 'cross_sections.xml'}, {total:.1f} GB", flush=True)
    if not any((OUT / "tmp").iterdir()):
        os.rmdir(OUT / "tmp")


if __name__ == "__main__":
    main()
