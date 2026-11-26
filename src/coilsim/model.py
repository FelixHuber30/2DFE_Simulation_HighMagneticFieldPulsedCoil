"""One design -> everything: geometry -> operating point (field or charging voltage) -> Lorentz forces -> FE stresses ->
safety factors, plus the pulse of the circuit (current, field, copper temperature and resistance over time).

    r = evaluate(Design(), B=45.0)        # judged at 45 T (the voltage for 45 T is solved from the circuit)
    r = evaluate(Design(), V=1850.0)      # judged at the peak of the 1850 V pulse
The mechanics is quasi-static at the PEAK current.  Always bonded, yielding copper; prestress optional.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from . import circuit, fem, field, safety, skin
from .circuit import Circuit
from .geometry import Design, build_layout
from .prestress import Prestress

B_TARGET = 45.0


def evaluate(d: Design, mesh: str = "fine", B: Optional[float] = None, V: Optional[float] = None, circ: Circuit = Circuit(),
             circuit_on: bool = True, plastic: bool = True, F_axial: float = 0.0, ps: Prestress = Prestress(),
             I_mech: Optional[float] = None, plasticity: str = "mises", damage=None) -> Dict:
    if B is not None and V is not None:
        raise ValueError("give either B or V, not both")
    if B is None and V is None:
        B = B_TARGET
    lay = build_layout(d)
    cu = d.materials()["conductor"]
    T_after = circuit.end_temperature_measured(circ, cu.alpha)
    T0_from_R = circ.R_before is not None and circ.R_ref is not None
    circ = circuit.with_measured_start(circ, cu.alpha)                 # T0 from the resistance measured before the shot

    # 1) field per ampere, inductance, resistance and heat capacity of the conductor (measured values if given)
    kB = field.axis_field_per_amp(lay.r_layer, lay.z)
    a_wire = lay.a_eq
    L_calc = field.total_inductance(lay.r_layer, lay.z, a_wire)
    L = circ.L_coil if circ.L_coil else L_calc
    R20_calc = cu.resistivity * lay.wire_length / lay.cu_area
    R20 = circuit.coil_R293(circ, R20_calc, cu.alpha)
    heat_cap = cu.density * lay.cu_area * lay.wire_length * cu.cp * circ.heat_scale
    out = dict(design=d, layout=lay, kB=kB, L=L, L_calc=L_calc, R20=R20, R20_calc=R20_calc, r_out=lay.r_out, length=lay.length,
               T0=circ.T0, T0_from_R=T0_from_R, T_after_meas=T_after)

    # 2) operating point
    sk = None
    if circuit_on or V is not None:
        c = circ
        sh = circuit.shell_rings(lay, d.t_shell, c)
        mr = circuit.mr_turns(lay) if c.magnetoresistance else None
        if c.skin_effect:
            # current diffusion in the wires (skin.py): the pulse, the centre field and the forces come from the filament currents
            fil = skin.build_filaments(d, lay, c)
            run = lambda v: skin.run_pulse(d, lay, v, c, R20, cu.alpha, cu.cp * c.heat_scale, cu.density, L_scale=L / L_calc, fil=fil)
            if V is None:
                V, (p, sk) = skin.voltage_for_field(B, circuit.voltage_for_current(B / kB, L, R20, cu.alpha, heat_cap, c, sh, mr), run)
            else:
                p, sk = run(V)
            I = p.I_peak
            out.update(skin=sk, kB_peak=sk.kB_peak)
        else:
            if V is None:
                V = circuit.voltage_for_current(B / kB, L, R20, cu.alpha, heat_cap, c, sh, mr)
            p = circuit.run_pulse(L, R20, cu.alpha, heat_cap, V, c, sh, mr)
            I = p.I_peak if B is None else B / kB
        out.update(V=V, pulse=p, circuit=c, T_end=p.T_end, T_peak=p.T_peak)
    else:
        I = B / kB
    scale = 1.0
    if I_mech is not None:
        scale = (float(I_mech) / I) ** 2
        I = float(I_mech)
    out.update(I=I, B=(sk.kB_peak if sk is not None else kB) * I)

    # 3) Lorentz forces at the peak current
    forces = field.loop_forces(lay.r_layer, lay.z, a_wire, I)
    sub = None
    if sk is not None:                                  # forces of the real current distribution (incl. the field of the shell currents)
        forces = dict(forces, Fr=sk.Fr * scale, Fz=sk.Fz * scale, Fr_uniform=forces["Fr"], Fz_uniform=forces["Fz"])
        sub = (sk.Fr_sub * scale, sk.Fz_sub * scale)

    # 4) stresses and 5) safety factors
    if ps.active:
        zero = np.zeros_like(forces["Fr"])
        kw = dict(mesh=mesh, plastic=plastic, ps=ps, plasticity=plasticity, damage=damage)
        frame_state = None
        if ps.F_axial and ps.frame is not None:
            fa = fem.solve(d, lay, zero, zero, cold=False, F_axial=ps.F_axial, **kw)
            K = ps.frame.stiffness(lay.r_wi, lay.r_sleeve, lay.length)
            frame_state = dict(F0=ps.F_axial, K=K, u0=fa.info["u_end"], dth=ps.frame.thermal_stretch(lay.length) if ps.cooldown else 0.0)
            out.update(K_frame=K)
        F_const = ps.F_axial if frame_state is None else 0.0
        fr = fem.solve(d, lay, zero, zero, cold=True, F_axial=F_const, frame_state=frame_state, **kw)
        fe = fem.solve(d, lay, forces["Fr"], forces["Fz"], cold=True, F_axial=F_const, frame_state=frame_state, sub=sub,
                       state=fr.state if damage is not None else None, **kw)
        out.update(fe_rest=fr, sf_rest=safety.safety_factors(d, fr), F_plate_rest=fr.info["F_plate"], F_plate=fe.info["F_plate"])
    else:
        fe = fem.solve(d, lay, forces["Fr"], forces["Fz"], mesh=mesh, plastic=plastic, F_axial=F_axial, sub=sub, plasticity=plasticity,
                       damage=damage)
    sf = safety.safety_factors(d, fe)
    if damage is not None and fe.damage is not None:
        from . import damage as _dm
        out.update(damage=damage, damage_summary=_dm.summary(d, lay, fe), damage_text=_dm.summary_text(d, lay, fe))
        if "fe_rest" in out and out["fe_rest"].damage is not None:
            out.update(damage_text_rest=_dm.summary_text(d, lay, out["fe_rest"]))
    out.update(prestress=ps, forces=forces, fe=fe, sf=sf, per_il=safety.per_interlayer(d, fe), eps_p=float(fe.eps_p.max()),
               plasticity=plasticity if plastic else "elastic", B_fail=failure_fields(out["B"], sf, out.get("sf_rest")) if damage is None else {})
    return out


def failure_fields(B: float, sf: Dict, sf_rest: Optional[Dict] = None) -> Dict:
    """field at which each safety factor would reach one, B_fail = B sqrt(SF): the Lorentz stresses grow with B^2.  An ESTIMATE:
    exact for a linear model without rest state; the yielding copper shifts load to the fibres, and a rest state adds stresses that
    do not scale with B (with a rest state the pulse part is scaled: 1/SF = 1/SF_rest + (1/SF - 1/SF_rest) (B_fail/B)^2)."""
    res = {}
    for k, v in sf.items():
        if k == "Cu yield":
            continue
        if not np.isfinite(v) or v <= 0:
            res[k] = float("inf") if v > 0 else 0.0
            continue
        d0 = 0.0
        if sf_rest is not None and np.isfinite(sf_rest.get(k, np.inf)) and sf_rest[k] > 0:
            d0 = 1.0 / sf_rest[k]
        dp = 1.0 / v - d0                                # demand of the pulse (per unit capacity) at the field B
        if d0 >= 1.0:
            res[k] = 0.0                                 # exceeded already before the pulse
        elif dp <= 0:
            res[k] = float("inf")                        # the pulse relieves this mode
        else:
            res[k] = float(B * np.sqrt((1.0 - d0) / dp))
    return res


def summary(r: Dict) -> str:
    Lm = " (measured)" if r["L"] != r["L_calc"] else ""
    Rm = f" (from the measurement; computed {r['R20_calc']*1e3:.1f})" if r["R20"] != r["R20_calc"] else ""
    s = (f"{r['design'].label()}\n"
         f"  B/I {r['kB']*1e3:.3f} mT/A, L {r['L']*1e6:.2f} uH{Lm} (computed {r['L_calc']*1e6:.2f}), R(293 K) {r['R20']*1e3:.1f} mOhm{Rm}, "
         f"r_out {r['r_out']*1e3:.2f} mm, length {r['length']*1e3:.2f} mm\n  operating point: I {r['I']/1e3:.2f} kA, B {r['B']:.2f} T")
    if "pulse" in r:
        p, c = r["pulse"], r["circuit"]
        s += (f", V {r['V']:.0f} V\n  pulse: peak at {p.t_peak*1e3:.3f} ms, ends at {p.t[-1]*1e3:.3f} ms, copper "
              f"{c.T0:.0f} -> {p.T_peak:.0f} K (peak) -> {p.T_end:.0f} K (end), R {p.R[0]*1e3:.1f} -> {p.R[-1]*1e3:.1f} mOhm"
              f"  [L_ext {c.L_ext*1e6:.2f} uH, R_ext {c.R_ext*1e3:.1f} mOhm, magnetoresistance {'on' if c.magnetoresistance else 'off'}, "
              f"shell eddy currents {'on' if c.shell_eddy else 'off'}, skin effect {'on' if c.skin_effect else 'off'}]")
        if r.get("T0_from_R") or r.get("T_after_meas") is not None:
            s += "\n  measured resistance:"
            if r.get("T0_from_R"):
                s += (f" before the shot {c.R_before*1e3:.2f} mOhm -> start temperature {c.T0:.1f} K"
                      f" (reference {c.R_ref*1e3:.2f} mOhm at {c.T_ref:.0f} K, leads {c.R_lead*1e3:.2f} mOhm)")
            if r.get("T_after_meas") is not None:
                s += ((";" if r.get("T0_from_R") else "") + f" after the shot {c.R_after*1e3:.2f} mOhm -> {r['T_after_meas']:.1f} K, "
                      f"model {p.T_end:.1f} K at the end of the pulse (difference {p.T_end - r['T_after_meas']:+.1f} K; a measurement taken "
                      "some time after the pulse reads lower because the coil cools in the nitrogen)")
        sk = r.get("skin")
        if sk is not None:
            hot_turn = float(np.nanmax(np.nanmean(sk.T_sub, axis=(2, 3))))
            s += (f"\n  skin effect ({sk.fil.ns_r} x {sk.fil.ns_z} filaments per wire): current density at the peak up to "
                  f"{sk.J_ratio:.2f} x the mean; B/I at the peak {sk.kB_peak*1e3:.3f} mT/A (uniform current, no shell currents: "
                  f"{sk.kB_uniform*1e3:.3f}); copper at the end: mean {p.T_end:.0f} K, hottest turn {hot_turn:.0f} K, hottest "
                  f"filament {float(np.nanmax(sk.T_sub)):.0f} K (adiabatic, upper bound); heat in the conductor {sk.E_coil:.0f} J, of which "
                  f"{max(sk.E_coil - sk.E_dc, 0.0):.0f} J from eddy currents in the wires; heat in the shell {sk.E_shell:.0f} J")
    ps = r.get("prestress")
    if ps is not None and ps.active:
        s += f"\n  prestress: {ps.label()}"
        if ps.F_axial:
            k = f", K_frame {r['K_frame']/1e6:.1f} N/um" if "K_frame" in r else " (constant)"
            lift = lambda F: " -> plates LIFTED OFF" if F <= 0 else ""
            s += (f"\n  end plates{k}: assembly {ps.F_axial/1e3:.2f} kN -> rest {r['F_plate_rest']/1e3:.2f} kN{lift(r['F_plate_rest'])}"
                  f" -> pulse {r['F_plate']/1e3:.2f} kN{lift(r['F_plate'])}")
        s += "\n  SF rest  (before the pulse): " + ", ".join(f"{k} {v:.3f}" for k, v in r["sf_rest"].items())
    s += (f"\n  max plastic strain {r['eps_p']*100:.2f} %" + ("  [von Mises yielding]" if r.get("plasticity") == "mises" else "")
          + "\n  SF pulse (at the peak):      " + ", ".join(f"{k} {v:.3f}" for k, v in r["sf"].items()))
    if r.get("damage") is not None:
        s += "\n  " + r["damage"].label()
        if r.get("damage_text_rest"):
            s += "\n  BEFORE THE PULSE:\n" + r["damage_text_rest"].replace("\n", "\n  ")
        s += "\n" + ("  AT THE PEAK:\n" if r.get("damage_text_rest") else "") + r["damage_text"]
        s += ("\n  (with damage, a safety factor is the stress of the elements as they are after the damage: failed elements carry the "
              "plateau stress or nothing; read the damage list above)")
    if "B_fail" in r and r.get("damage") is None:
        fb = lambda v: "already at rest" if v == 0 else "-" if not np.isfinite(v) else f"{v:.1f} T"
        s += ("\n  field at which SF = 1 (estimate, stress ~ B^2): " + ", ".join(f"{k} {fb(v)}" for k, v in r["B_fail"].items()))
    return s
