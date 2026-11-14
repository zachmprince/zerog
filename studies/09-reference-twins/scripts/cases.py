"""Study 09's pin cells, shared by ZeroG's 1D reference and its OpenMC twins.

Each case is a list of regions from the centre outward: (material, outer radius or half-width in
cm, cells). Densities are atoms/b-cm; every material is at the case's library temperature.

- pwr-cylinder: a UO2 pin (3.1 wt% U235, 10.257 g/cm3, radius 0.41 cm), a Zr90 clad to 0.475 cm
  (6.55 g/cm3, all Zr90 as in study 03) and water at 0.70 g/cm3 out to the Wigner-Seitz radius of
  a 1.26 cm square pitch, with a white boundary. No gap, no boron.
- pwr-slab: the same materials in a reflected slab whose half-width is half the pitch, 0.63 cm,
  with the cylinder's fuel, clad and water volume fractions.
- sfr-cylinder: study 03's SFR materials unmixed (its MOX, sodium and steel at their own
  densities: the homogenized densities over their volume fractions 0.35, 0.40 and 0.25), as a MOX
  pin of radius 0.47 cm in a steel clad to 0.54 cm and sodium to the Wigner-Seitz radius of a
  1.1 cm hexagonal pitch, with a white boundary.
"""

import math

UO2 = {"U235": 7.1813e-4, "U238": 2.21639e-2, "O16": 4.57640e-2}
ZR = {"Zr90": 4.38743e-2}
WATER = {"H1": 4.67991e-2, "O16": 2.33996e-2}

MOX = {
    "U235": 4.6229e-5,
    "U238": 1.84429e-2,
    "Pu239": 2.63486e-3,
    "Pu240": 1.15571e-3,
    "Pu241": 4.6229e-4,
    "Pu242": 2.77343e-4,
    "Am241": 9.2457e-5,
    "O16": 4.62229e-2,
}
SODIUM = {"Na23": 2.22675e-2}
STEEL = {"Fe56": 5.5368e-2, "Cr52": 1.5552e-2, "Ni58": 9.728e-3}

PWR_PITCH = 1.26
PWR_RADIUS = PWR_PITCH / math.sqrt(math.pi)  # 0.71088 cm
SFR_RADIUS = math.sqrt(math.sqrt(3.0) / 2.0 * 1.1**2 / math.pi)  # 0.57754 cm


def _slab_widths():
    """Half-widths with the cylinder's volume fractions over a half-pitch of 0.63 cm."""
    area = math.pi * PWR_RADIUS**2
    fuel = math.pi * 0.41**2 / area
    clad = math.pi * (0.475**2 - 0.41**2) / area
    half = PWR_PITCH / 2.0
    return fuel * half, (fuel + clad) * half, half


FUEL_EDGE, CLAD_EDGE, HALF_PITCH = _slab_widths()

CASES = {
    "pwr-cylinder": {
        "geometry": "cylinder",
        "label": "600K",
        "temperature": 600.0,
        "energy_min": None,
        "sab": {"H1": "c_H_in_H2O"},
        "materials": {"fuel": UO2, "clad": ZR, "water": WATER},
        "regions": [("fuel", 0.41, 5), ("clad", 0.475, 1), ("water", PWR_RADIUS, 3)],
        "boundary": "white",
    },
    "pwr-slab": {
        "geometry": "slab",
        "label": "600K",
        "temperature": 600.0,
        "energy_min": None,
        "sab": {"H1": "c_H_in_H2O"},
        "materials": {"fuel": UO2, "clad": ZR, "water": WATER},
        "regions": [("fuel", FUEL_EDGE, 8), ("clad", CLAD_EDGE, 2), ("water", HALF_PITCH, 6)],
        "boundary": "reflective",
    },
    "sfr-cylinder": {
        "geometry": "cylinder",
        "label": "900K",
        "temperature": 900.0,
        # Above OpenMC's free gas threshold of 400 kT, 31 eV at 900 K, as in study 03.
        "energy_min": 50.0,
        "sab": {},
        "materials": {"fuel": MOX, "clad": STEEL, "sodium": SODIUM},
        "regions": [("fuel", 0.47, 5), ("clad", 0.54, 1), ("sodium", SFR_RADIUS, 2)],
        "boundary": "white",
    },
}
LIBRARY_BOTTOM = 1.0e-5  # eV
FLUX_BINS_PER_LETHARGY = 20


def cells(case):
    """The case's cells: (material per cell, outer edge per cell). Cylinder rings within a region
    have equal areas; slab cells within a region equal widths."""
    spec = CASES[case]
    materials, edges = [], []
    inner = 0.0
    for name, outer, n in spec["regions"]:
        for j in range(1, n + 1):
            if spec["geometry"] == "cylinder":
                edges.append(math.sqrt(inner**2 + (outer**2 - inner**2) * j / n))
            else:
                edges.append(inner + (outer - inner) * j / n)
            materials.append(name)
        inner = outer
    return materials, edges
