"""Progressive damage of the fibre-composite parts (option fem.solve(damage=Damage()) / evaluate(..., damage=...)).

Without this option the composites are linear-elastic and bonded: a part whose stress exceeds its strength keeps its full stiffness
and carries its full load.  With it, every composite element is checked against its strengths after each solution, failed
elements lose stiffness in the failed direction, and the model is solved again until nothing changes any more.  The load then
moves to the neighbouring parts, and a failure can spread (or stop).

PARTS     interlayers, floss gaps (the gap bands between the turns), sleeve, liner.  NOT the fibre/resin fill in the corners of
          the turn cells: those elements are mixtures with copper and keep their elastic constants.

MODES (maximum-stress criterion, the same strengths as the safety factors; r and z are both transverse to the hoop fibres)
  transverse tension   sigma_r > Y_t or sigma_z > Y_t  ->  matrix crack parallel to the fibres: the modulus in that direction and
                       the shear modulus drop to d_tension x their value.  A crack is permanent; it carries compression again when
                       it is closed (unilateral: the reduction acts only while the strain in that direction is tensile).
  transverse crushing  sigma_r < -Y_c or sigma_z < -Y_c  ->  the composite crushes: in that direction the stress stays at the
                       plateau crush_plateau x Y_c while the element is compressed further (secant modulus), until the compressive
                       strain reaches crush_lock: the crushed material is then compacted and stiffens again (the modulus stops
                       dropping).  In a series load path (a floss gap carries the whole axial force of the turns above it) the
                       stress cannot fall below the force divided by the area, so a crushed gap keeps closing: its closure is the
                       quantity to look at (FEResult.damage["gap_closure"]).
  fibre fracture       sigma_theta > X_t  ->  fibre break: the hoop modulus drops to d_fibre x its value (permanent).

The Poisson ratios are reduced with the moduli (nu_theta_r, nu_theta_z with the hoop factor, nu_rz with the radial factor), which
keeps the compliance matrix positive definite.

LIMITS  small strains (a closure of more than about 30 % of a gap is only an indication); no shear failure (no shear strength in the
        database); no flow of crushed material into the corners between the round wires; no contact between the turns: the model
        does not decide when two turns touch, it reports how far each gap has closed.  Damage is evaluated element by element,
        so its extent depends on the mesh (check with two meshes).

    Damage()                                  database strengths
    Damage(scale_Yc=2.4)                      transverse compressive strengths x 2.4 (e.g. for a back-calculation)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

PARTS = ("interlayer", "floss", "sleeve", "liner")


@dataclass(frozen=True)
class Damage:
    d_tension: float = 0.01        # residual stiffness (fraction) across a transverse crack, and of the shear modulus
    d_fibre: float = 0.01          # residual hoop stiffness after fibre fracture
    crush_plateau: float = 1.0     # crushing plateau stress / Y_c
    crush_lock: float = 0.25       # compressive strain at which crushed composite is compacted (the modulus stops dropping)
    scale_Yt: float = 1.0          # factors on the database strengths
    scale_Yc: float = 1.0
    scale_Xt: float = 1.0
    parts: tuple = PARTS
    max_iter: int = 250
    tol: float = 0.02              # convergence: crushed elements within 2 % of the plateau stress (or of the lock strain)
    relax: float = 0.8             # secant update of the crush factors: new = old (target/old)^relax (smaller after 20 iterations)
    freeze_after: int = 12         # cracks whose opening keeps switching after this many iterations stay open (soft, safe side)
    share_open: float = 0.005      # converged when no new damage and at most this share of the crushed elements is off its law

    def label(self) -> str:
        sc = [f"{n} x {v:g}" for n, v in (("Y_t", self.scale_Yt), ("Y_c", self.scale_Yc), ("X_t", self.scale_Xt)) if v != 1.0]
        return ("progressive damage of the composites (" + ", ".join(sc + [f"crack {self.d_tension:g}", f"plateau {self.crush_plateau:g} Y_c",
                f"lock {self.crush_lock*100:g} %"]) + ")")


class DamageState:
    """per-element damage of one FE model; arrays of shape (nr, nz)"""

    def __init__(self, dm: Damage, mats, kind, layer, zkind, shape, old: Optional[dict] = None):
        nr, nz = shape
        k, lyr = np.asarray(kind)[:, None], np.asarray(layer)[:, None]
        gap, full = (np.asarray(zkind) == "gap")[None, :], np.ones((1, nz), bool)
        masks = {"interlayer": (k == "interlayer") & full, "floss": (k == "winding") & gap, "sleeve": (k == "sleeve") & full,
                 "liner": (k == "liner") & (lyr == -1) & full}
        self.dm = dm
        self.mask = np.zeros(shape, bool)
        self.Yt, self.Yc, self.Xt = np.full(shape, np.inf), np.full(shape, np.inf), np.full(shape, np.inf)
        for part in dm.parts:
            m = np.broadcast_to(masks[part], shape)
            mat = mats[part]
            if not m.any() or mat.Yt is None:
                continue
            self.mask |= m
            self.Yt[m], self.Yc[m] = mat.Yt * dm.scale_Yt, mat.Yc * dm.scale_Yc
            self.Xt[m] = (mat.Xt or np.inf) * dm.scale_Xt
        z = lambda: np.zeros(shape, bool)
        o = lambda: np.ones(shape)
        if old is not None:
            self.crack_r, self.crack_z, self.fibre = old["crack_r"].copy(), old["crack_z"].copy(), old["fibre"].copy()
            self.crushed_r, self.crushed_z = old["crushed_r"].copy(), old["crushed_z"].copy()
            self.fc_r, self.fc_z = old["fc_r"].copy(), old["fc_z"].copy()
        else:
            self.crack_r, self.crack_z, self.fibre, self.crushed_r, self.crushed_z = z(), z(), z(), z(), z()
            self.fc_r, self.fc_z = o(), o()
        self.open_r, self.open_z = z(), z()          # crack open (tensile strain) in the last iteration
        self.stuck_r, self.stuck_z = z(), z()        # cracks frozen open
        self.iterations, self.converged = 0, True
        self.n_off, self.n_crushed = 0, 0

    @property
    def active(self) -> bool:
        return bool(self.mask.any())

    def apply(self, P):
        """element constants (Et, Er, Ez, nu, nu_rz, G) with the damage applied"""
        if not self.active:
            return P
        P = P.copy()
        dt = self.dm.d_tension
        f_t = np.where(self.fibre, self.dm.d_fibre, 1.0)
        f_r = np.where(self.crack_r & self.open_r, dt, 1.0) * self.fc_r
        f_z = np.where(self.crack_z & self.open_z, dt, 1.0) * self.fc_z
        g = np.where(self.crack_r | self.crack_z, dt, 1.0)
        m = self.mask
        P[0] = np.where(m, P[0] * f_t, P[0])
        P[1] = np.where(m, P[1] * f_r, P[1])
        P[2] = np.where(m, P[2] * f_z, P[2])
        P[3] = np.where(m, P[3] * f_t, P[3])
        P[4] = np.where(m, P[4] * f_r, P[4])
        P[5] = np.where(m, P[5] * g, P[5])
        return P

    def update(self, sig, em, P0) -> bool:
        """new damage from the stresses sig and mechanical strains em (nr, nz, 4) of the last solution; P0 = undamaged constants.
        Returns True if anything changed (not converged yet)."""
        if not self.active:
            return False
        self.iterations += 1
        m, dm = self.mask, self.dm
        changed = False
        s_r, s_t, s_z = sig[..., 0], sig[..., 1], sig[..., 2]
        e_r, e_z = em[..., 0], em[..., 2]
        for crack, s in ((self.crack_r, s_r), (self.crack_z, s_z)):
            new = m & ~crack & (s > self.Yt)
            if new.any():
                crack |= new
                changed = True
        new = m & ~self.fibre & (s_t > self.Xt)
        if new.any():
            self.fibre |= new
            changed = True
        o_r, o_z = (e_r > 0) | self.stuck_r, (e_z > 0) | self.stuck_z
        flip_r, flip_z = (o_r != self.open_r) & self.crack_r, (o_z != self.open_z) & self.crack_z
        if self.iterations > dm.freeze_after:
            self.stuck_r |= flip_r; self.stuck_z |= flip_z
            o_r, o_z = o_r | flip_r, o_z | flip_z
        if flip_r.any() or flip_z.any():
            changed = True
        self.open_r, self.open_z = o_r, o_z
        plateau = dm.crush_plateau * self.Yc
        n_off, n_crushed = 0, 0
        for crushed, fc, s, e in ((self.crushed_r, self.fc_r, s_r, e_r), (self.crushed_z, self.fc_z, s_z, e_z)):
            new = m & ~crushed & (s < -self.Yc)
            if new.any():
                crushed |= new
                changed = True
            c = crushed
            if not c.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio_s = np.where(s < 0, plateau / np.maximum(-s, 1.0), np.inf)          # factor that brings the stress to the plateau
                ratio_l = np.where(e < 0, -e / dm.crush_lock, 0.0)                     # factor below which the strain passes the lock
            target = np.clip(fc * np.maximum(ratio_s, ratio_l), 1e-4, 1.0)
            # residual: a crushed element is in equilibrium with its law if its stress is at the plateau, or if it is compacted
            # (strain at the lock) and stressed above the plateau, or if it is uncrushed again (factor 1) and below the plateau
            r = np.where(s < 0, -s / np.maximum(plateau, 1.0) - 1.0, -1.0)
            q = -e / dm.crush_lock - 1.0                                               # strain beyond the lock
            free = fc >= 1.0 - 1e-9
            ok = np.where(q > dm.tol, free,                                            # beyond the lock: only if no softening left
                 np.where(r > dm.tol, np.abs(q) <= dm.tol,                             # above the plateau: only at the lock
                 np.where(r < -dm.tol, free, True)))                                   # below the plateau: only if uncrushed again
            n_off += int(np.sum(c & ~ok)); n_crushed += int(np.sum(c))
            a = dm.relax if self.iterations <= 20 else 0.75 * dm.relax
            new_fc = np.where(c & ~ok, fc * (target / fc) ** a, fc)                    # damped (in log) secant update
            fc[...] = new_fc
        self.n_off, self.n_crushed = n_off, n_crushed
        if n_off > max(2, dm.share_open * n_crushed):
            changed = True
        return changed

    def as_state(self) -> dict:
        return dict(crack_r=self.crack_r, crack_z=self.crack_z, fibre=self.fibre, crushed_r=self.crushed_r,
                    crushed_z=self.crushed_z, fc_r=self.fc_r, fc_z=self.fc_z)


def gap_closure(d, lay, fe) -> np.ndarray:
    """closure of every floss gap at the wire-centre line of every layer [m]: (n_layers, n_gaps), gap 0 = midplane gap (full gap,
    from the half model: twice the half), positive = the gap became thinner.  Includes the thermal contraction (rest state)."""
    jg = np.where(fe.zkind == "gap")[0]
    groups = np.split(jg, np.where(np.diff(jg) > 1)[0] + 1)
    out = np.zeros((lay.n_layers, len(groups)))
    for l in range(lay.n_layers):
        i = int(np.argmin(np.abs(fe.rn - lay.r_layer[l])))
        for g, cols in enumerate(groups):
            j0, j1 = cols[0], cols[-1] + 1
            uz0, uz1 = fe.u[i, j0, 1], fe.u[i, j1, 1]
            cl = uz0 - uz1
            out[l, g] = 2 * cl if abs(fe.zn[j0]) < 1e-12 else cl
    return out


def summary(d, lay, fe) -> Dict:
    """what failed where: element counts and length fractions per part, gap closures"""
    ds = fe.damage
    k, lyr = np.asarray(fe.kind), np.asarray(fe.layer)
    hz = np.diff(fe.zn)[None, :]
    out = dict(iterations=ds["iterations"], converged=ds["converged"])
    il = []
    for i in range(lay.n_layers - 1):
        rows = (k == "interlayer") & (lyr == i)
        if not rows.any():
            il.append(None)
            continue
        frac = lambda a: float(np.sum(np.any(a[rows], axis=0) * hz[0]) / np.sum(hz))     # share of the length (any element across)
        il.append(dict(crack_r=frac(ds["crack_r"]), crushed_r=frac(ds["crushed_r"]), fibre=frac(ds["fibre"]),
                       crack_z=frac(ds["crack_z"]), crushed_z=frac(ds["crushed_z"])))
    out["interlayers"] = il
    gap_el = (k[:, None] == "winding") & (fe.zkind == "gap")[None, :]
    out["gaps_crushed_z"] = int(np.sum(ds["crushed_z"] & gap_el))
    out["gaps_crack_z"] = int(np.sum(ds["crack_z"] & gap_el))
    out["gap_elements"] = int(np.sum(gap_el))
    for part in ("sleeve", "liner"):
        rows = k == part
        out[f"{part}_fibre"] = float(np.sum(ds["fibre"][rows]) / max(np.sum(rows) * len(fe.zn[1:]), 1)) if rows.any() else 0.0
    out["fibre_elements"] = int(np.sum(ds["fibre"]))
    gc = gap_closure(d, lay, fe)
    out["gap_closure"] = gc
    out["gap_closure_rel"] = gc / d.t_floss if d.t_floss > 0 else gc * np.nan
    return out


def summary_text(d, lay, fe) -> str:
    s = summary(d, lay, fe)
    t = (f"  progressive damage: {s['iterations']} iterations" + ("" if s["converged"] else " (NOT CONVERGED)")
         + f"; floss-gap elements crushed axially {s['gaps_crushed_z']} of {s['gap_elements']}, cracked axially {s['gaps_crack_z']}; "
         f"elements with broken fibres {s['fibre_elements']}")
    for i, x in enumerate(s["interlayers"]):
        if x is None:
            continue
        parts = [f"{n} {x[key]*100:.0f} %" for n, key in (("radial crack", "crack_r"), ("crushed radially", "crushed_r"),
                                                          ("fibres broken", "fibre"), ("axial crack", "crack_z"),
                                                          ("crushed axially", "crushed_z")) if x[key] > 0]
        if parts:
            t += f"\n    interlayer {i+1}|{i+2}: " + ", ".join(parts) + " of its length"
    if s["sleeve_fibre"] > 0:
        t += f"\n    sleeve: fibres broken in {s['sleeve_fibre']*100:.0f} % of its elements"
    gc, gr = s["gap_closure"], s["gap_closure_rel"]
    t += "\n    closure of the floss gaps at the wire-centre line, layers 1-3 (gap 1 = midplane), um and % of the gap:"
    for l in range(min(3, lay.n_layers)):
        t += f"\n      layer {l+1}: " + "  ".join(f"{a*1e6:5.1f} ({b*100:3.0f} %)" for a, b in zip(gc[l], gr[l]))
    return t
