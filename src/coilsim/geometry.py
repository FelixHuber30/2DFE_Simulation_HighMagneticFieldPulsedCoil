"""Coil geometry: design parameters -> radii of every layer and axial position of every turn.

Cross-section (r outward, z along the axis, coil centred at z = 0):

    bore | liner | layer 1 | IL | layer 2 | IL | ... | layer n | sleeve | shell
        liner      optional inner reinforcement (fibre composite, with an optional Kapton film on its bore side)
        layer      n_turns wires (insulated size d_r radially x d_z axially); the turns of all layers at the same z (aligned),
                   between neighbouring turns an axial gap t_floss filled with fibre floss / resin
        IL         interlayer: one thickness for all, or one value per interlayer (tuple, n_layers - 1 values)

Wire cross-sections (bare conductor; the insulation t_ins on every side):
    round   diameter wire_d
    rect    square of side wire_d
    flat    wire_w along z (wide side) x wire_h along r; long sides flat, short sides circular arcs of radius wire_edge_r
            (>= wire_h / 2); a wire of wires.csv is chosen by its key: Design(wire="flat_153x085")

Every turn is a current ring at (r_layer, z_turn) (field.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np

from . import materials as M


@dataclass(frozen=True)
class Design:
    """design parameters; the defaults are the LAB COIL (6 x 10, MR24, bore 5.5 mm)"""
    n_layers: int = 6
    n_turns: int = 10
    wire_shape: str = "round"          # "round" | "rect" | "flat"
    wire_d: float = 1.25e-3            # bare wire, round / rect
    t_ins: float = 25e-6               # insulation per side
    wire_w: Optional[float] = None     # flat: width along z
    wire_h: Optional[float] = None     # flat: height along r
    wire_edge_r: Optional[float] = None    # flat: radius of the curved short sides (None -> wire_h)
    wire: Optional[str] = None         # key of data/wires.csv: sets shape, t_ins and the sizes not given here
    t_floss: float = 3e-3 / 11         # axial gap between neighbouring turns
    t_interlayer: Union[float, Tuple[float, ...]] = 0.09e-3   # every interlayer, or one value per interlayer
    t_liner: float = 0.0               # inner reinforcement between bore and layer 1 (fibre composite), incl. t_liner_kapton
    t_liner_kapton: float = 0.0        # Kapton film on the bore side of the liner
    t_sleeve: float = 2.0e-3           # outer fibre sleeve
    t_shell: float = 2.5e-3            # steel shell, glued to the sleeve
    bore_d: float = 5.5e-3             # bore diameter
    vf: float = 0.70                   # fibre volume fraction of all composites
    reinforcement: Union[str, M.Material, M.Composite] = "zylon"   # interlayers, sleeve, liner (and floss if floss is None)
    floss: Union[None, str, M.Material, M.Composite] = None
    conductor: Union[str, M.Material] = "cu_nbti"
    shell_mat: Union[str, M.Material] = "steel304"
    insulation: Union[str, M.Material] = "kapton"
    matrix: str = "stycast1266"        # resin of all fibre composites (key of other.csv, role matrix)

    def __post_init__(self):
        if self.wire is not None:
            row = M.WIRES[self.wire]
            object.__setattr__(self, "wire_shape", row["wire_shape"])
            object.__setattr__(self, "t_ins", row["t_ins"])
            if row["wire_shape"] in ("round", "rect"):
                object.__setattr__(self, "wire_d", row["wire_w"])
            for k in ("wire_w", "wire_h", "wire_edge_r"):
                if getattr(self, k) is None and row[k] is not None:
                    object.__setattr__(self, k, row[k])
        if self.wire_shape == "flat":
            if self.wire_w is None or self.wire_h is None:
                raise ValueError("flat wire: set wire_w (along z) and wire_h (along r)")
            if self.wire_edge_r is None:
                object.__setattr__(self, "wire_edge_r", self.wire_h)
            if self.wire_edge_r < 0.5 * self.wire_h * (1 - 1e-9):
                raise ValueError("flat wire: wire_edge_r must be >= wire_h / 2")
        elif self.wire_shape in ("round", "rect"):
            object.__setattr__(self, "wire_w", self.wire_d)
            object.__setattr__(self, "wire_h", self.wire_d)
        else:
            raise ValueError("wire_shape must be 'round', 'rect' or 'flat'")
        n_il = int(self.n_layers) - 1
        if not isinstance(self.t_interlayer, (int, float)) and len(self.t_interlayer) != n_il:
            raise ValueError(f"t_interlayer: give one value or {n_il} values (one per interlayer)")

    def interlayers(self) -> Tuple[float, ...]:
        n = int(self.n_layers) - 1
        return tuple([float(self.t_interlayer)] * n) if isinstance(self.t_interlayer, (int, float)) else tuple(self.t_interlayer)

    def materials(self) -> dict:
        fib = lambda x: M.as_material(M.reinforcement(x, self.vf, self.matrix) if isinstance(x, str) else x)
        pick = lambda x, table: table[x] if isinstance(x, str) else x
        reinf = fib(self.reinforcement)
        fl = fib(self.floss if self.floss is not None else self.reinforcement)
        return {"conductor": pick(self.conductor, M.CONDUCTORS), "insulation": pick(self.insulation, M.INSULATIONS),
                "potting": fl, "floss": fl, "interlayer": reinf, "sleeve": reinf, "liner": reinf,
                "shell": pick(self.shell_mat, M.SHELLS)}

    def label(self) -> str:
        nm = lambda x: x if isinstance(x, str) else x.name
        w = (f"flat {self.wire_w*1e3:.2f}x{self.wire_h*1e3:.2f}" if self.wire_shape == "flat"
             else f"{self.wire_shape} {self.wire_d*1e3:.2f}")
        ils = self.interlayers()
        il = "-" if not ils else f"{ils[0]*1e3:.2f}" if len(set(ils)) <= 1 else "/".join(f"{t*1e3:.3g}" for t in ils)
        fl = f", floss {nm(self.floss)}" if self.floss is not None and self.floss != self.reinforcement else ""
        ln = f", liner {self.t_liner*1e3:.3g}" if self.t_liner else ""
        return (f"{self.n_layers}x{self.n_turns} {w}, bore {self.bore_d*1e3:.2f}{ln}, floss {self.t_floss*1e3:.3g}, IL {il}, "
                f"sleeve {self.t_sleeve*1e3:.2f}, shell {self.t_shell*1e3:.2f} mm, vf {self.vf:.2f}, {nm(self.reinforcement)}{fl}, "
                f"{nm(self.conductor)}")


@dataclass
class Layout:
    d_tot: float            # insulated wire size along r = radial thickness of a layer (d_r)
    pitch: float            # axial turn spacing = d_z + t_floss
    r_wi: float             # bore radius
    r_wo: float             # winding outer radius
    r_sleeve: float         # outer radius of the sleeve
    r_out: float            # outer radius of the shell
    length: float           # winding length = n_turns * pitch
    layer_in: np.ndarray
    layer_out: np.ndarray
    r_layer: np.ndarray     # centre radius of every layer = radius of its current rings
    z: np.ndarray           # axial position of every turn
    n_layers: int
    n_turns: int
    cu_area: float
    wire_length: float
    d_z: float = 0.0
    a_eq: float = 0.0       # equivalent wire radius for the self inductance / self force of a ring
    r_w1: float = 0.0       # inner radius of layer 1 (= bore + liner)


def wire_area(d: Design) -> float:
    if d.wire_shape == "round":
        return math.pi * (0.5 * d.wire_d) ** 2
    if d.wire_shape == "rect":
        return d.wire_d ** 2
    w, h, R = d.wire_w, d.wire_h, d.wire_edge_r
    xc = 0.5 * w - R
    F = 0.5 * h * math.sqrt(R * R - 0.25 * h * h) + R * R * math.asin(0.5 * h / R)
    return 2 * xc * h + 2 * F


def build_layout(d: Design) -> Layout:
    n_l, n_t = int(d.n_layers), int(d.n_turns)
    d_r = d.wire_h + 2.0 * d.t_ins
    d_z = d.wire_w + 2.0 * d.t_ins
    pitch = d_z + d.t_floss
    r_wi = 0.5 * d.bore_d
    r_w1 = r_wi + d.t_liner
    ils = d.interlayers()
    layer_in = r_w1 + np.arange(n_l) * d_r + np.concatenate([[0.0], np.cumsum(ils)])
    layer_out = layer_in + d_r
    r_layer = layer_in + 0.5 * d_r
    z = (np.arange(n_t) - 0.5 * (n_t - 1)) * pitch
    r_wo = float(layer_out[-1])
    r_sleeve = r_wo + d.t_sleeve
    a_eq = 0.5 * d.wire_d if d.wire_shape == "round" else 0.2235 * (d.wire_w + d.wire_h) * math.exp(0.25)
    return Layout(d_tot=d_r, pitch=pitch, r_wi=r_wi, r_wo=r_wo, r_sleeve=r_sleeve, r_out=r_sleeve + d.t_shell,
                  length=n_t * pitch, layer_in=layer_in, layer_out=layer_out, r_layer=r_layer, z=z, n_layers=n_l, n_turns=n_t,
                  cu_area=wire_area(d), wire_length=float(np.sum(2.0 * math.pi * r_layer) * n_t), d_z=d_z, a_eq=a_eq, r_w1=r_w1)
