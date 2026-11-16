"""Study 10's cases: study 09's pin cells, extended with the rank ladder's.

Study 09's run.py reads the module named cases, so this one stands in for study 09's: it loads
that file under another name, keeps every case and helper, and adds the ladder's cases to CASES.
"""

import importlib.util
from pathlib import Path

_path = Path(__file__).parents[2] / "09-reference-twins" / "scripts" / "cases.py"
_spec = importlib.util.spec_from_file_location("study09_cases", _path)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

CASES = _base.CASES
cells = _base.cells
LIBRARY_BOTTOM = _base.LIBRARY_BOTTOM
FLUX_BINS_PER_LETHARGY = _base.FLUX_BINS_PER_LETHARGY
UO2, ZR, WATER = _base.UO2, _base.ZR, _base.WATER
MOX, SODIUM, STEEL = _base.MOX, _base.SODIUM, _base.STEEL


def _scaled(material, factor):
    return {n: d * factor for n, d in material.items()}


def _merge(*materials):
    out = {}
    for m in materials:
        for n, d in m.items():
            out[n] = out.get(n, 0.0) + d
    return out


# PWR MOX: 8% of the heavy metal is Pu (60/25/10/5 Pu239/240/241/242) in depleted U (0.25%).
_HM = UO2["U235"] + UO2["U238"]
PWR_MOX = {
    "U235": 0.0025 * 0.92 * _HM,
    "U238": 0.9975 * 0.92 * _HM,
    "Pu239": 0.60 * 0.08 * _HM,
    "Pu240": 0.25 * 0.08 * _HM,
    "Pu241": 0.10 * 0.08 * _HM,
    "Pu242": 0.05 * 0.08 * _HM,
    "O16": UO2["O16"],
}
# Gadolinia: 8 wt% Gd2O3 in UO2 at 10.0 g/cm3, natural Gd: 2.659e-3 Gd and 3.989e-3 O atoms/b-cm
# from Gd2O3, and the UO2 at 9.2 g/cm3.
_GD = {
    "Gd152": 0.0020,
    "Gd154": 0.0218,
    "Gd155": 0.1480,
    "Gd156": 0.2047,
    "Gd157": 0.1565,
    "Gd158": 0.2484,
    "Gd160": 0.2186,
}
GADOLINIA = _merge(
    _scaled(UO2, 9.2 / 10.257),
    {n: 2.659e-3 * f for n, f in _GD.items()},
    {"O16": 3.989e-3},
)
# Burned-fuel-like, near 30 GWd/t: less U235, U236 and Pu, and lumped fission products.
BURNED = {
    "U235": 3.0e-4,
    "U236": 1.0e-4,
    "U238": UO2["U238"] * 0.985,
    "Pu239": 1.3e-4,
    "Pu240": 5.0e-5,
    "Pu241": 3.0e-5,
    "Xe135": 1.0e-8,
    "Sm149": 1.0e-7,
    "Rh103": 4.0e-5,
    "Tc99": 5.0e-5,
    "Cs133": 5.0e-5,
    "Nd143": 4.0e-5,
    "O16": UO2["O16"],
}
# A second enrichment, 4.5 wt%.
UO2_45 = {"U235": 1.0425e-3, "U238": 2.18413e-2, "O16": UO2["O16"]}

PIN = [("fuel", 0.41, 5), ("clad", 0.475, 1), ("water", _base.PWR_RADIUS, 3)]


def _pwr_pin(fuel, label="600K"):
    return {
        "geometry": "cylinder",
        "label": "600K",
        "temperature": 600.0,
        "energy_min": None,
        "sab": {"H1": "c_H_in_H2O"},
        "materials": {"fuel": (label, fuel), "clad": ZR, "water": WATER},
        "regions": list(PIN),
        "boundary": "white",
    }


CASES["uo2-profile"] = {
    **_pwr_pin(UO2),
    "materials": {
        "fuel-hot": ("1200K", UO2),
        "fuel-mid": ("900K", UO2),
        "fuel-rim": ("600K", UO2),
        "clad": ZR,
        "water": WATER,
    },
    "regions": [
        ("fuel-hot", 0.41 * (2 / 5) ** 0.5, 2),
        ("fuel-mid", 0.41 * (4 / 5) ** 0.5, 2),
        ("fuel-rim", 0.41, 1),
        ("clad", 0.475, 1),
        ("water", _base.PWR_RADIUS, 3),
    ],
}
CASES["mox"] = _pwr_pin(PWR_MOX)
CASES["gd"] = {**_pwr_pin(GADOLINIA), "regions": [("fuel", 0.41, 10), *PIN[1:]]}
CASES["burned"] = _pwr_pin(BURNED)

# Slab lattices: six pins in a reflected slab, each pin cell as study 09's slab mirrored about its
# centre (water, clad, fuel, clad, water), 2 cells per half fuel, 1 clad and 3 per half water.
PIN_TYPES = {"a": UO2, "b": UO2_45, "c": PWR_MOX, "d": GADOLINIA, "e": BURNED, "f": UO2}
PIN_LABELS = {"f": "900K"}  # pin f is pin a at 900 K


def _slab_lattice(types, reflector=0.0):
    fuel, clad, half = _base.FUEL_EDGE, _base.CLAD_EDGE, _base.HALF_PITCH
    materials = {"clad": ZR, "water": WATER}
    regions, x = [], 0.0
    for kind in types:
        name = f"fuel-{kind}"
        materials[name] = (PIN_LABELS.get(kind, "600K"), PIN_TYPES[kind])
        for material, width, n in (
            ("water", half - clad, 3),
            ("clad", clad - fuel, 1),
            (name, 2 * fuel, 4),
            ("clad", clad - fuel, 1),
            ("water", half - clad, 3),
        ):
            x += width
            regions.append((material, x, n))
    if reflector:
        regions.append(("water", x + reflector, 20))
    return {
        "geometry": "slab",
        "label": "600K",
        "temperature": 600.0,
        "energy_min": None,
        "sab": {"H1": "c_H_in_H2O"},
        "materials": materials,
        "regions": regions,
        "boundary": "vacuum" if reflector else "reflective",
    }


for _types in ("aaaaaa", "aaabbb", "aabbcc", "aabbcd", "abcdef"):
    CASES[f"lattice-{_types}"] = _slab_lattice(_types)
CASES["reflector"] = _slab_lattice("aaa", reflector=10.0)

# SFR traverses (M8): homogenized core and blanket or reflector in a slab, reflected at the
# core's centre and vacuum outside. Core is study 03's SFR mix; the blanket swaps its MOX for
# depleted UO2; the reflector is 70% steel and 30% sodium by volume.
_CORE_FRACTIONS = (0.35, 0.40, 0.25)  # fuel, sodium, steel
DEPLETED_UO2 = {"U235": 0.0025 * 2.288e-2, "U238": 0.9975 * 2.288e-2, "O16": 4.576e-2}


def _homogenize(parts):
    return _merge(*[_scaled(m, f) for m, f in parts])


SFR_CORE = _homogenize(zip((MOX, SODIUM, STEEL), _CORE_FRACTIONS, strict=True))
SFR_BLANKET = _homogenize(zip((DEPLETED_UO2, SODIUM, STEEL), _CORE_FRACTIONS, strict=True))
SFR_REFLECTOR = _homogenize([(STEEL, 0.7), (SODIUM, 0.3)])


def _traverse(outer):
    return {
        "geometry": "slab",
        "label": "900K",
        "temperature": 900.0,
        "energy_min": 50.0,
        "sab": {},
        "materials": {"core": SFR_CORE, "outer": outer},
        "regions": [("core", 30.0, 30), ("outer", 50.0, 20)],
        "boundary": "vacuum",
    }


CASES["sfr-blanket"] = _traverse(SFR_BLANKET)
CASES["sfr-reflector"] = _traverse(SFR_REFLECTOR)
