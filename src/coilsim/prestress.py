"""Prestress of the coil before the pulse (all optional, all OFF by default):

    cooldown      thermal contraction of every part from 293 K to 77 K
    shrink_fit    radial interference delta [m] of the steel shell on the sleeve
    F_interlayer  hoop (ring) force [N] with which every interlayer is wound (one value, or one per interlayer):
                  sigma_0 = F / (t_IL * length)
    F_sleeve      the same for the sleeve
    F_axial       bolt preload [N] of the two end plates at assembly (room temperature), see Frame

All enter the FE as eigenstrains e0; the axial preload acts through the bolted frame (plate force follows the coil length:
F = F0 + K (2 (u_end - u_end,0) + d_thermal) >= 0).
"""
from __future__ import annotations

import math


def np_any(x) -> bool:
    return bool(x) if isinstance(x, (int, float)) else any(bool(v) for v in x)
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Frame:
    n_bolts: int = 8
    bolt_As: float = 20.1e-6
    bolt_E: float = 200e9
    bolt_contraction: float = 0.0028
    bolt_circle: float = 0.030
    plate_t: float = 0.020
    plate_E: float = 25e9
    plate_G: float = 6e9
    plate_nu: float = 0.3
    plate_contraction: float = 0.0071
    blocks_t: float = 11e-3
    blocks_E: float = 4.5e9
    blocks_contraction: float = 0.01035

    def stiffness(self, r_in: float, r_press: float, length: float) -> float:
        D = self.plate_E * self.plate_t ** 3 / (12 * (1 - self.plate_nu ** 2))
        a = self.bolt_circle
        w_plate = (a ** 2 * (3 + self.plate_nu) / (16 * math.pi * D * (1 + self.plate_nu))
                   + math.log(a / r_press) / (2 * math.pi * 5 / 6 * self.plate_G * self.plate_t))
        L_clamp = 2 * self.plate_t + self.blocks_t + length
        k_bolts = self.n_bolts * self.bolt_E * self.bolt_As / L_clamp
        w_blocks = self.blocks_t / (self.blocks_E * math.pi * (r_press ** 2 - r_in ** 2)) if self.blocks_t > 0 else 0.0
        return 1.0 / (2 * w_plate + w_blocks + 1.0 / k_bolts)

    def thermal_stretch(self, length: float) -> float:
        L_clamp = 2 * self.plate_t + self.blocks_t + length
        return self.bolt_contraction * L_clamp - 2 * self.plate_t * self.plate_contraction - self.blocks_t * self.blocks_contraction


@dataclass(frozen=True)
class Prestress:
    cooldown: bool = False
    shrink_fit: float = 0.0
    F_interlayer: object = 0.0          # N, hoop force of every interlayer; or one value per interlayer (tuple, inside -> out)
    F_sleeve: float = 0.0
    F_axial: float = 0.0
    frame: Optional[Frame] = Frame()

    @property
    def active(self) -> bool:
        return bool(self.cooldown or self.shrink_fit or np_any(self.F_interlayer) or self.F_sleeve or self.F_axial)

    def label(self) -> str:
        p = []
        if self.cooldown:
            p.append("cool-down 293->77 K")
        if self.shrink_fit:
            p.append(f"shrink fit {self.shrink_fit*1e6:.0f} um")
        if np_any(self.F_interlayer):
            F = self.F_interlayer
            p.append(f"IL tension {F:.0f} N" if isinstance(F, (int, float)) else "IL tension " + "/".join(f"{x:.0f}" for x in F) + " N")
        if self.F_sleeve:
            p.append(f"sleeve tension {self.F_sleeve:.0f} N")
        if self.F_axial:
            p.append(f"axial preload {self.F_axial/1e3:.1f} kN" + (" (bolted frame)" if self.frame else " (constant)"))
        return ", ".join(p) if p else "no prestress"
