"""Load history of a coil: a series of shots with the plastic deformation of the copper carried from shot to shot.

    assembly (293 K, bolt preload)  ->  rest at 77 K  ->  shot 1 peak  ->  rest  ->  shot 2 peak  ->  rest  ->  ...

Every state is solved with fem.solve(plasticity="history"): incremental plasticity of the copper in the hoop direction with
isotropic hardening; the plastic strain and the accumulated plastic strain of every element are the starting point of the next
state.  After a shot the elastic fibres spring back and compress the stretched copper (reverse yielding); the next shot starts
from this residual state.  The composite parts stay linear-elastic and bonded: a gap or interlayer that has exceeded its strength
still carries its full load, so the stresses of a shot do not depend on the strength values; with damage=Damage() the cracks,
crushing and fibre breaks of every shot are carried to the next one (damage.py; crushing leaves no permanent shortening).

The Lorentz forces of a shot follow from its peak current: F = pattern * I^2.  The pattern is that of uniform current in every
wire, or, with a Circuit with skin_effect=True, that of the current distribution at the peak of a reference pulse (V_ref).

    run_history(design, currents, ...) -> list of records, one per shot (safety factors, stresses of every floss gap, ...)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from . import fem, field, safety, skin
from .circuit import Circuit
from .geometry import Design, build_layout
from .prestress import Prestress


def force_pattern(d: Design, lay, circ: Optional[Circuit] = None, V_ref: float = 1850.0):
    """(Fr, Fz, sub) per A^2: forces of every turn for I = 1 A (sub: distribution inside the wires, or None)"""
    if circ is not None and circ.skin_effect:
        cu = d.materials()["conductor"]
        R20 = cu.resistivity * lay.wire_length / lay.cu_area
        p, sk = skin.run_pulse(d, lay, V_ref, circ, R20, cu.alpha, cu.cp * circ.heat_scale, cu.density)
        s = 1.0 / p.I_peak ** 2
        return sk.Fr * s, sk.Fz * s, (sk.Fr_sub * s, sk.Fz_sub * s)
    f = field.loop_forces(lay.r_layer, lay.z, lay.a_eq, 1.0)
    return f["Fr"], f["Fz"], None


def gap_table(d: Design, fe) -> np.ndarray:
    """axial stress of every floss gap: array (n_layers, n_gaps, 2) with [most compressed element, mean over the layer width];
    gap 0 = at the midplane (or the first gap above the midplane turn), last = the gap at the end of the winding"""
    k, lyr = np.asarray(fe.kind), np.asarray(fe.layer)
    jg = np.where(fe.zkind == "gap")[0]
    groups = np.split(jg, np.where(np.diff(jg) > 1)[0] + 1)
    out = np.zeros((int(d.n_layers), len(groups), 2))
    for l in range(int(d.n_layers)):
        rows = np.where((k == "winding") & (lyr == l))[0]
        w = (fe.r_mid[rows] * np.diff(fe.rn)[rows])[:, None]
        for g, cols in enumerate(groups):
            sz = fe.sig[np.ix_(rows, cols)][..., 2]
            out[l, g] = sz.min(), float(np.sum(sz * w) / (np.sum(w) * len(cols)))
    return out


def _record(d: Design, fe, I: float) -> Dict:
    k, lyr = np.asarray(fe.kind), np.asarray(fe.layer)
    il = k == "interlayer"
    cu = fe.cu_frac > 0
    e_cu = fe.eps[..., 1] - fe.info.get("e0_cu", 0.0)
    extra = {}
    if fe.damage is not None:
        from . import damage as _dm
        lay = build_layout(d)
        extra = dict(damage=_dm.summary(d, lay, fe), damage_text=_dm.summary_text(d, lay, fe))
    return dict(extra, I=I, sf=safety.safety_factors(d, fe), gaps=gap_table(d, fe),
                il_tension=[float(fe.sig[il & (lyr == i)][..., 0].max()) for i in range(int(d.n_layers) - 1)],
                il_crushing=[float(-fe.sig[il & (lyr == i)][..., 0].min()) for i in range(int(d.n_layers) - 1)],
                hoop_il=float(fe.sig[il][..., 1].max()) if il.any() else 0.0,
                sf_fields={n: float(np.nanmin(v)) if np.any(np.isfinite(v)) else np.inf for n, v in safety.sf_fields(d, fe).items()},
                cu_strain=float(e_cu[cu].max()), cu_stress=float(fe.sig[..., 1][fe.cu_frac > 0.99].max()),
                ep_max=float(np.abs(fe.state["ep"]).max()), alpha_max=float(fe.state["alpha"].max()),
                F_plate=fe.info["F_plate"], iterations=fe.info["iterations"], converged=fe.info["converged"], u_end=fe.info["u_end"])


def run_history(d: Design, currents: Sequence[float], mesh="medium", ps: Prestress = Prestress(), circ: Optional[Circuit] = None,
                V_ref: float = 1850.0, log=print, damage=None) -> List[Dict]:
    """currents: peak currents [A] of the shots in their order.  Returns one record per shot with the state at its peak
    (key "rest": the state after the shot)."""
    lay = build_layout(d)
    Fr1, Fz1, sub1 = force_pattern(d, lay, circ, V_ref)
    zero = np.zeros_like(Fr1)
    kw = dict(mesh=mesh, plasticity="history", ps=ps, damage=damage)
    state, frame_state, F_const = None, None, 0.0
    if ps.F_axial and ps.frame is not None:
        fa = fem.solve(d, lay, zero, zero, cold=False, F_axial=ps.F_axial, **kw)                 # assembly at room temperature
        frame_state = dict(F0=ps.F_axial, K=ps.frame.stiffness(lay.r_wi, lay.r_sleeve, lay.length), u0=fa.info["u_end"],
                           dth=ps.frame.thermal_stretch(lay.length) if ps.cooldown else 0.0)
        state = fa.state
    elif ps.F_axial:
        F_const = ps.F_axial
    kw.update(cold=True, F_axial=F_const, frame_state=frame_state)
    rest = fem.solve(d, lay, zero, zero, state=state, **kw)                                      # at 77 K before the first shot
    state = rest.state
    rec0 = _record(d, rest, 0.0)
    if log:
        log(f"rest before the first shot: plate force {rec0['F_plate']/1e3:.1f} kN, axial gap SF {rec0['sf']['axial gap']:.3f}")
    out = []
    for n, I in enumerate(currents):
        s = float(I) ** 2
        fe = fem.solve(d, lay, Fr1 * s, Fz1 * s, sub=None if sub1 is None else (sub1[0] * s, sub1[1] * s), state=state, **kw)
        rec = _record(d, fe, float(I))
        fr = fem.solve(d, lay, zero, zero, state=fe.state, **kw)
        rec["rest"] = _record(d, fr, 0.0)
        rec["rest0"] = rec0
        state = fr.state
        out.append(rec)
        if log:
            log(f"shot {n+1:2d}: I {I/1e3:6.2f} kA  SF " + ", ".join(f"{k} {v:.3f}" for k, v in rec["sf"].items() if k != "Cu yield")
                + f"  | plate {rec['F_plate']/1e3:.1f} kN, acc. plastic strain {rec['alpha_max']*100:.2f} %"
                + (f"  | largest gap closure {rec['damage']['gap_closure_rel'].max()*100:.0f} %" if "damage" in rec else "")
                + ("" if rec["converged"] and rec["rest"]["converged"] else "  (NOT CONVERGED)"))
    return out
