"""Materials at 77 K (LN2).  SI units.  Directions: theta = hoop = fibre direction, r = radial, z = axial (E_z = E_r).

All values live in the CSV database coilsim/data/*.csv (with a source per row, details in data/SOURCES.txt); this file only reads them.
  * stiffness   E_theta, E_r, nu, G_rz                          -> FE (fem.py)
  * strengths   X_t (fibre direction), Y_t, Y_c (transverse)     -> safety factors (safety.py)
  * conductor   multilinear (or bilinear) hoop law, break strain -> yielding copper (fem.py), SF_Cu (safety.py)
                resistivity (293 K), rho77/rho293, density, c_p  -> circuit (circuit.py): pulse, copper heating
  * contraction 293 K -> 77 K (hoop / across)                    -> cool-down (prestress.py), only if switched on

Fibre composites (fibres wound in the hoop direction) are built from fibre + Stycast 1266 (Composite.to_material):
  E_1  = vf E_f1 + (1 - vf) E_m                          rule of mixtures along the fibres (parallel)
  E_2  = E_m (1 + 2 eta vf) / (1 - eta vf),  eta = (E_f2/E_m - 1) / (E_f2/E_m + 2)      Halpin-Tsai across the fibres
  G_23 = G_m / (1 - sqrt(vf) (1 - G_m / G_f23))          Chamis: transverse shear = G_rz of a hoop-wound part
  nu   = vf nu_f12 + (1 - vf) nu_m,   X_t = eta_t vf sigma_f
  Y_t, Y_c, contraction: measured / estimated values of the UD composite (taken as given)
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Material:
    """linear-elastic material; isotropic if E_r is None"""
    name: str
    E_theta: float                       # Pa, hoop (fibre) modulus
    nu: float                            # Poisson ratio nu_theta_r
    E_r: Optional[float] = None          # Pa, transverse modulus (r and z); None -> isotropic
    strength_t: Optional[float] = None   # Pa, X_t along theta (fibre composites)
    Y_t: Optional[float] = None          # Pa, transverse tensile strength
    Y_c: Optional[float] = None          # Pa, transverse compressive strength
    G_rz: Optional[float] = None         # Pa, r-z shear modulus (None -> E_r / (2 (1 + nu_rz)))
    yield_t: Optional[float] = None      # Pa, yield stress (conductor)
    hardening: Optional[float] = None    # Pa, slope after yield (bilinear law)
    yield_points: Optional[tuple] = None # Pa, multilinear law: stresses where the slope changes
    slopes: Optional[tuple] = None       # Pa, slope after each yield point
    elong_break: Optional[float] = None  # strain at break (conductor)
    density: float = 0.0                 # kg/m^3
    resistivity: float = math.inf        # Ohm m at 293 K
    alpha: float = 0.0                   # 1/K, rho(T) = rho_293 (1 + alpha (T - 293 K))
    cp: float = 0.0                      # J/(kg K) at 293 K
    contraction: float = 0.0             # thermal contraction 293 -> 77 K, hoop direction (> 0 = shrinks)
    contraction_r: Optional[float] = None    # the same across (r, z); None -> = contraction

    @property
    def Er(self) -> float:
        return self.E_theta if self.E_r is None else self.E_r

    @property
    def Xt(self):
        return self.strength_t

    @property
    def Yt(self):
        return self.Y_t

    @property
    def Yc(self):
        return self.Y_c

    @property
    def Sy(self):
        return self.yield_t

    @property
    def c_t(self) -> float:
        return float(self.contraction)

    @property
    def c_r(self) -> float:
        return float(self.contraction if self.contraction_r is None else self.contraction_r)

    @property
    def isotropic(self) -> bool:
        return self.E_r is None

    def stress_strain(self):
        """(strains, stresses) knots of the hoop law, last slope beyond the last knot; multilinear or bilinear"""
        E = self.E_theta
        if self.yield_points:
            e, s = [0.0, self.yield_points[0] / E], [0.0, self.yield_points[0]]
            for k in range(len(self.yield_points) - 1):
                e.append(e[-1] + (self.yield_points[k + 1] - self.yield_points[k]) / self.slopes[k]); s.append(self.yield_points[k + 1])
            return e, s, self.slopes[-1]
        H = self.hardening if self.hardening is not None else 0.01 * E
        return [0.0, self.yield_t / E], [0.0, self.yield_t], H


@dataclass(frozen=True)
class Fiber:
    name: str
    E1: float
    E2: float
    nu12: float
    strength_t: float
    G23: float


@dataclass(frozen=True)
class Composite:
    """unidirectional fibre / matrix composite, fibres in the hoop direction"""
    name: str
    fiber: Fiber
    matrix: Material
    vf: float
    eta_t: float
    Yt: float
    Yc: float
    contraction_1: float = 0.0
    contraction_2: float = 0.0

    def to_material(self) -> Material:
        f, m, v = self.fiber, self.matrix, self.vf
        E1 = v * f.E1 + (1 - v) * m.E_theta                                    # rule of mixtures
        ratio = f.E2 / m.E_theta
        eta = (ratio - 1.0) / (ratio + 2.0)
        E2 = m.E_theta * (1 + 2.0 * eta * v) / (1 - eta * v)                   # Halpin-Tsai, xi = 2
        G_m = m.E_theta / (2.0 * (1.0 + m.nu))
        G23 = G_m / (1.0 - math.sqrt(v) * (1.0 - G_m / f.G23))                # Chamis
        return Material(name=f"{self.name} (vf={v:.2f})", E_theta=E1, E_r=E2, nu=v * f.nu12 + (1 - v) * m.nu,
                        strength_t=self.eta_t * v * f.strength_t, Y_t=self.Yt, Y_c=self.Yc, G_rz=G23,
                        contraction=self.contraction_1, contraction_r=self.contraction_2)


def as_material(m) -> Material:
    return m.to_material() if isinstance(m, Composite) else m


# ---- database ------------------------------------------------------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")          # shipped values (read-only)
USER_DATA_DIR = os.environ.get("COILSIM_DATA", os.path.join(os.path.expanduser("~"), "coilsim_data"))   # the user's own values
TABLES = ("conductors.csv", "fibres.csv", "other.csv", "wires.csv")
T77 = 77.0


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
                for row in csv.DictReader(f) if (row.get("key") or "").strip()]


def merged_rows(table: str, folders=None):
    """rows of one table: the shipped file first, then the user's file; a user row with the same key replaces the shipped one,
    a new key adds a material"""
    folders = folders or (DATA_DIR, USER_DATA_DIR)
    out = {}
    for folder in folders:
        path = os.path.join(folder, table)
        if folder and os.path.exists(path):
            for r in _rows(path):
                out[r["key"]] = r
    return list(out.values())


def _num(row, col, scale=1.0, default=None):
    v = row.get(col, "")
    return default if v == "" else float(v) * scale


def load_database(folders=None):
    """read the CSV files (shipped + user folder, see merged_rows) -> CONDUCTORS, FIBERS, _UD, MATRICES, INSULATIONS, SHELLS, WIRES"""
    global CONDUCTORS, FIBERS, _UD, MATRICES, INSULATIONS, SHELLS, STYCAST, KAPTON, WIRES
    CONDUCTORS = {}
    for r in merged_rows("conductors.csv", folders):
        pts = tuple(float(x) * 1e6 for x in r.get("yield_points_MPa", "").split())
        slp = tuple(float(x) * 1e9 for x in r.get("slopes_GPa", "").split())
        if len(pts) != len(slp):
            raise ValueError(f"conductors.csv, {r['key']}: yield_points_MPa and slopes_GPa need the same number of values")
        ratio = _num(r, "rho77_over_rho293")
        CONDUCTORS[r["key"]] = Material(
            r["name"], E_theta=_num(r, "E_GPa", 1e9), nu=_num(r, "nu"),
            yield_t=pts[0] if pts else _num(r, "yield_MPa", 1e6), hardening=_num(r, "hardening_GPa", 1e9),
            yield_points=pts or None, slopes=slp or None, elong_break=_num(r, "elong_break_pct", 1e-2),
            density=_num(r, "density_kg_m3"), resistivity=_num(r, "rho293_nOhm_m", 1e-9),
            alpha=(ratio - 1.0) / (T77 - 293.15), cp=_num(r, "cp293_J_kgK"), contraction=_num(r, "contraction_pct", 1e-2, 0.0))
    FIBERS, _UD = {}, {}
    for r in merged_rows("fibres.csv", folders):
        FIBERS[r["key"]] = Fiber(r["name"], E1=_num(r, "E1_GPa", 1e9), E2=_num(r, "E2_GPa", 1e9), nu12=_num(r, "nu12"),
                                 strength_t=_num(r, "strength_GPa", 1e9), G23=_num(r, "G23_GPa", 1e9))
        _UD[r["key"]] = (_num(r, "eta_t"), _num(r, "Yt_MPa", 1e6), _num(r, "Yc_MPa", 1e6),
                         _num(r, "contraction_along_pct", 1e-2, 0.0), _num(r, "contraction_across_pct", 1e-2, 0.0))
    MATRICES, INSULATIONS, SHELLS = {}, {}, {}
    for r in merged_rows("other.csv", folders):
        m = Material(r["name"], E_theta=_num(r, "E_GPa", 1e9), nu=_num(r, "nu"), contraction=_num(r, "contraction_pct", 1e-2, 0.0),
                     contraction_r=_num(r, "contraction_across_pct", 1e-2))
        {"matrix": MATRICES, "insulation": INSULATIONS, "shell": SHELLS}[r["role"]][r["key"]] = m
    STYCAST, KAPTON = MATRICES.get("stycast1266"), INSULATIONS.get("kapton")
    WIRES = {}
    if True:
        for r in merged_rows("wires.csv", folders):
            WIRES[r["key"]] = dict(wire_shape=r["shape"], wire_w=_num(r, "width_mm", 1e-3), wire_h=_num(r, "height_mm", 1e-3),
                                   wire_edge_r=_num(r, "edge_radius_mm", 1e-3), t_ins=_num(r, "t_ins_um", 1e-6, 0.0))


def reinforcement(key: str, vf: float, matrix: str = "stycast1266") -> Composite:
    """fibre / resin composite of the interlayers, the sleeve, the liner and the floss"""
    eta_t, Yt, Yc, c1, c2 = _UD[key]
    mat = MATRICES[matrix]
    return Composite(f"{FIBERS[key].name} / {mat.name.split()[0]}", FIBERS[key], mat, vf=vf, eta_t=eta_t, Yt=Yt, Yc=Yc,
                     contraction_1=c1, contraction_2=c2)


load_database()
