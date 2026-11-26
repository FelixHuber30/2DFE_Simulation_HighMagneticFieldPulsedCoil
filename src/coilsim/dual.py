"""Two nested coils: an outer coil around the inner one, each driven by its own capacitor bank.

    inner coil     any Design (e.g. the laboratory coil)
    outer coil     any Design; its bore follows from the inner coil: bore_d = outer diameter of the inner coil + 2 x clearance
    circuits       two banks (Circuit each), coupled through the mutual inductance of the coils and through the eddy currents in
                   both steel shells:
                       [L1+Lx1  M12     M1s ] d/dt [I1 ]   [Vc1 - (R1(T1, B) + Rx1) I1]
                       [M12     L2+Lx2  M2s ]      [I2 ] = [Vc2 - (R2(T2, B) + Rx2) I2]
                       [M1s^T   M2s^T   Ls  ]      [i_s]   [- R_s i_s                 ]
                   C dVc/dt = -(I - crowbar current);  m c_p dT/dt = I^2 R  (adiabatic, every coil for itself);
                   magnetoresistance of every turn in the field of BOTH coils (Kohler, as in circuit.py)
    switches       every bank fires at its own trigger time; its switch conducts forward only, so a current that returns to zero
                   ends that pulse (as in the single-coil model).  The outer coil is fired at t = 0, the inner one at t = delay
                   (a negative delay fires the inner coil first).
    delay          "align": the delay that gives the largest total centre field (the maxima of the two coils overlap), found by
                   a scan and a bounded search; or a given number.
    mechanics      quasi-static at the time of the largest total centre field: the Lorentz force of every turn of each coil in
                   the field of both coils at that instant; each coil in its own FE model (the coils are not bonded to each other:
                   the clearance is checked afterwards).  All options of the single coil (rest state, plasticity, damage) apply
                   to both coils.  No skin effect in the two-coil model.

    r = evaluate_dual(Design(), outer, V_in=1850, V_out=2000, circ_in=Circuit(), circ_out=Circuit(C=10e-3), delay="align")

Limits: the inner coil's force from the outer field and the outer coil's force from the inner field are included; the field of the
shell eddy currents acts on the circuits but not on the forces; the coils are centred on the same midplane (no net axial force between
them).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Union

import numpy as np
from scipy.optimize import minimize_scalar

from . import fem, field, safety
from .circuit import T_REF, _CP_CU, _CP_T, Circuit, kohler_cu
from .geometry import Design, build_layout
from .prestress import Prestress

MU0 = field.MU0


def outer_design(inner: Design, outer: Design, clearance: float = 0.5e-3) -> Design:
    """the outer coil with its bore set by the inner coil: bore_d = 2 (r_out(inner) + clearance)"""
    lay = build_layout(inner)
    return replace(outer, bore_d=2.0 * (lay.r_out + clearance))


def _rings(lay):
    return np.repeat(lay.r_layer, lay.n_turns), np.tile(lay.z, lay.n_layers)


def _shell(lay, d: Design, circ: Circuit, nr=3, nz=28):
    """shell eddy-current rings: radii, heights, self inductance matrix, resistances"""
    if d.t_shell <= 0 or not circ.shell_eddy:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    length = circ.shell_length or lay.length
    dr, dz = d.t_shell / nr, length / nz
    rs = lay.r_sleeve + (np.arange(nr) + 0.5) * dr
    zs = (np.arange(nz) + 0.5) * dz - 0.5 * length
    Rs, Zs = (x.ravel() for x in np.meshgrid(rs, zs, indexing="ij"))
    return Rs, Zs, circ.rho_shell * 2 * np.pi * Rs / (dr * dz), np.sqrt(dr * dz / np.pi)


@dataclass
class DualPulse:
    t: np.ndarray
    I1: np.ndarray
    I2: np.ndarray
    B0: np.ndarray            # total centre field (coils + shell eddy currents)
    B1: np.ndarray            # centre field of the inner coil alone
    B2: np.ndarray            # centre field of the outer coil alone
    T1: np.ndarray
    T2: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    k_peak: int
    delay: float
    V1: float
    V2: float
    E_shell: float
    V1_end: float
    V2_end: float

    @property
    def t_peak(self):
        return float(self.t[self.k_peak])

    @property
    def B_peak(self):
        return float(self.B0[self.k_peak])


class DualSystem:
    """everything that does not depend on the charging voltages and the delay"""

    def __init__(self, d1: Design, d2: Design, c1: Circuit, c2: Circuit):
        self.d1, self.d2, self.c1, self.c2 = d1, d2, c1, c2
        self.l1, self.l2 = build_layout(d1), build_layout(d2)
        l1, l2 = self.l1, self.l2
        if l2.r_wi < l1.r_out - 1e-12:
            raise ValueError(f"the outer coil (bore radius {l2.r_wi*1e3:.2f} mm) overlaps the inner coil (outer radius {l1.r_out*1e3:.2f} mm)")
        self.cu1, self.cu2 = d1.materials()["conductor"], d2.materials()["conductor"]
        R1, Z1 = _rings(l1)
        R2, Z2 = _rings(l2)
        self.L1c = field.total_inductance(l1.r_layer, l1.z, l1.a_eq)
        self.L2c = field.total_inductance(l2.r_layer, l2.z, l2.a_eq)
        self.L1 = c1.L_coil or self.L1c
        self.L2 = c2.L_coil or self.L2c
        self.M12 = float(field.mutual_inductance(R1[:, None], R2[None, :], Z1[:, None] - Z2[None, :]).sum())
        self.kB1 = field.axis_field_per_amp(l1.r_layer, l1.z)
        self.kB2 = field.axis_field_per_amp(l2.r_layer, l2.z)
        # passive shell rings of both coils
        rs, zs, Rs, a = [], [], [], []
        for lay, d, c in ((l1, d1, c1), (l2, d2, c2)):
            sh = _shell(lay, d, c)
            if len(sh[0]):
                rs.append(sh[0]); zs.append(sh[1]); Rs.append(sh[2]); a.append(np.full(len(sh[0]), sh[3]))
        self.rs = np.concatenate(rs) if rs else np.zeros(0)
        self.zs = np.concatenate(zs) if zs else np.zeros(0)
        self.Rs = np.concatenate(Rs) if Rs else np.zeros(0)
        ns = len(self.rs)
        n = 2 + ns
        L = np.zeros((n, n))
        L[0, 0], L[1, 1] = self.L1 + c1.L_ext, self.L2 + c2.L_ext
        L[0, 1] = L[1, 0] = self.M12
        if ns:
            a_s = np.concatenate(a)
            Ms = field.mutual_inductance(self.rs[:, None], self.rs[None, :], self.zs[:, None] - self.zs[None, :])
            np.fill_diagonal(Ms, field.self_inductance(self.rs, a_s))
            L[2:, 2:] = Ms
            for k, (R, Z) in enumerate(((R1, Z1), (R2, Z2))):
                m = field.mutual_inductance(self.rs[:, None], R[None, :], self.zs[:, None] - Z[None, :]).sum(axis=1)
                L[0 + k, 2:] = L[2:, 0 + k] = m
        self.L = L
        self.b0s = MU0 * self.rs ** 2 / (2.0 * (self.rs ** 2 + self.zs ** 2) ** 1.5) if ns else np.zeros(0)
        # resistance, heat capacity, magnetoresistance weights
        self.R20 = [cu.resistivity * lay.wire_length / lay.cu_area for cu, lay in ((self.cu1, l1), (self.cu2, l2))]
        if c1.R_coil_300:
            self.R20[0] = c1.R_coil_300 / (1 + self.cu1.alpha * (300.0 - T_REF))
        if c2.R_coil_300:
            self.R20[1] = c2.R_coil_300 / (1 + self.cu2.alpha * (300.0 - T_REF))
        self.hc = [cu.density * lay.cu_area * lay.wire_length * cu.cp * c.heat_scale for cu, lay, c in ((self.cu1, l1, self.c1), (self.cu2, l2, self.c2))]
        # field per ampere at every turn: from its own coil (other rings) and from the other coil
        self.own, self.cross, self.w = [], [], []
        for lay, (Ro, Zo) in ((l1, (R2, Z2)), (l2, (R1, Z1))):
            br, bz = field.fields_at_loops(lay.r_layer, lay.z)
            self.own.append((br.ravel(), bz.ravel()))
            R, Z = _rings(lay)
            cr, cz = field.field_at_points(R, Z, *(_layer_turn_from(Ro, Zo)), 1.0)
            self.cross.append((cr, cz))
            wl = np.repeat(lay.r_layer[:, None], lay.n_turns, axis=1).ravel()
            self.w.append(wl / wl.sum())
        # force patterns: own field per A^2 (incl. the self force of the ring), field of the other coil per A
        self.f_own = [field.loop_forces(lay.r_layer, lay.z, lay.a_eq, 1.0) for lay in (l1, l2)]

    def _R(self, k, T, I1, I2):
        """coil resistance [Ohm] of coil k at its temperature T and the currents of both coils"""
        cu, c = (self.cu1, self.c1) if k == 0 else (self.cu2, self.c2)
        f = max(1.0 + cu.alpha * (T - T_REF), 0.02)
        if not c.magnetoresistance:
            return self.R20[k] * f
        Ik, Io = (I1, I2) if k == 0 else (I2, I1)
        br = self.own[k][0] * Ik + self.cross[k][0] * Io
        bz = self.own[k][1] * Ik + self.cross[k][1] * Io
        S = (1.0 + cu.alpha * (273.15 - T_REF)) / f
        return self.R20[k] * f * float(self.w[k] @ (1.0 + c.mr_scale * kohler_cu(np.hypot(br, bz) * S)))

    def pulse(self, V1: float, V2: float, delay: float, t_max: Optional[float] = None, steps_per_tosc: int = 300) -> DualPulse:
        """outer bank fired at t = 0, inner bank at t = delay (negative: inner first)"""
        c1, c2 = self.c1, self.c2
        t1, t2 = max(delay, 0.0), max(-delay, 0.0)                       # trigger times (inner, outer)
        tosc1 = np.sqrt(self.L[0, 0] * c1.C)
        tosc2 = np.sqrt(self.L[1, 1] * c2.C)
        dt = min(tosc1, tosc2) / steps_per_tosc
        t_max = t_max or (max(t1 + 4.5 * tosc1, t2 + 4.5 * tosc2) * 1.2)
        n, ns = self.L.shape[0], len(self.rs)
        Rs = self.Rs
        x, x_old = np.zeros(n), np.zeros(n)
        q, q_old = np.zeros(2), np.zeros(2)
        T = np.array([c1.T0, c2.T0], float)
        state = ["wait", "wait"]                                         # wait -> on -> done
        trig = (t1, t2)
        C = np.array([c1.C, c2.C]); V0 = np.array([V1, V2], float)
        Rx = np.array([c1.R_ext, c2.R_ext]); Rcb = np.array([c1.R_crowbar, c2.R_crowbar])
        out = dict(t=[0.0], I1=[0.0], I2=[0.0], B0=[0.0], B1=[0.0], B2=[0.0], T1=[T[0]], T2=[T[1]], R1=[self._R(0, T[0], 0, 0)],
                   R2=[self._R(1, T[1], 0, 0)])
        E_shell, t, k = 0.0, 0.0, 0
        first = True
        while t < t_max:
            t_new = t + dt
            for i in range(2):
                if state[i] == "wait" and t_new >= trig[i] - 1e-15:
                    state[i] = "on"
            Rc = np.array([self._R(0, T[0], x[0], x[1]), self._R(1, T[1], x[0], x[1])])
            # BDF2 (first step backward Euler); capacitors implicit: q_new = (4 q - q_old)/3 + (2 dt / 3) I_new
            if first:
                a, hist, qh, cq = 1.0 / dt, x / dt, q.copy(), dt
            else:
                a, hist, qh, cq = 1.5 / dt, (2.0 * x - 0.5 * x_old) / dt, (4.0 * q - q_old) / 3.0, 2.0 * dt / 3.0
            A = a * self.L
            b = self.L @ hist
            for i in range(2):
                A[i, i] += Rc[i] + Rx[i] + cq / C[i]
                b[i] += V0[i] - qh[i] / C[i]
            if ns:
                A[2:, 2:] += np.diag(Rs)
            act = [i for i in range(2) if state[i] == "on"] + list(range(2, n))
            x_new = np.zeros(n)
            if act:
                x_new[act] = np.linalg.solve(A[np.ix_(act, act)], b[act])
            ended = []
            for i in range(2):                                           # the switch conducts forward only
                if state[i] == "on" and x[i] > 0 and x_new[i] <= 0:
                    state[i] = "done"; x_new[i] = 0.0; ended.append(i)
                elif state[i] != "on":
                    x_new[i] = 0.0
            q_new = q.copy()
            for i in range(2):
                if state[i] in ("on",) or i in ended:
                    q_new[i] = qh[i] + cq * x_new[i] - dt * max(-(V0[i] - q[i] / C[i]), 0.0) / Rcb[i]
            hc = np.array([self.hc[i] * np.interp(T[i], _CP_T, _CP_CU) / 385.0 for i in range(2)])
            T = T + dt * Rc * (0.5 * (x[:2] ** 2 + x_new[:2] ** 2)) / hc
            if ns:
                E_shell += dt * float(np.sum(Rs * 0.5 * (x[2:] ** 2 + x_new[2:] ** 2)))
            x_old, x = x, x_new
            for i in ended:
                x_old[i] = 0.0
            q_old, q = q, q_new
            t, k, first = t_new, k + 1, False
            B1, B2 = self.kB1 * x[0], self.kB2 * x[1]
            out["t"].append(t); out["I1"].append(x[0]); out["I2"].append(x[1]); out["B1"].append(B1); out["B2"].append(B2)
            out["B0"].append(B1 + B2 + (float(self.b0s @ x[2:]) if ns else 0.0))
            out["T1"].append(T[0]); out["T2"].append(T[1]); out["R1"].append(Rc[0]); out["R2"].append(Rc[1])
            if state[0] == "done" and state[1] == "done":
                break
        o = {key: np.asarray(v) for key, v in out.items()}
        return DualPulse(**o, k_peak=int(np.argmax(o["B0"])), delay=delay, V1=V1, V2=V2, E_shell=E_shell,
                         V1_end=float(V0[0] - q[0] / C[0]), V2_end=float(V0[1] - q[1] / C[1]))

    def align(self, V1: float, V2: float, n_scan: int = 25):
        """delay that gives the largest total centre field: scan, then a bounded search around the best scan point"""
        tosc1 = np.sqrt(self.L[0, 0] * self.c1.C)
        tosc2 = np.sqrt(self.L[1, 1] * self.c2.C)
        lo, hi = -1.6 * tosc1, 1.6 * tosc2 + 0.2 * tosc1
        f = lambda dl: -self.pulse(V1, V2, dl, steps_per_tosc=120).B_peak
        grid = np.linspace(lo, hi, n_scan)
        vals = np.array([f(g) for g in grid])
        i = int(np.argmin(vals))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, n_scan - 1)]
        res = minimize_scalar(f, bounds=(a, b), method="bounded", options=dict(xatol=1e-3 * min(tosc1, tosc2)))
        return float(res.x)


def _layer_turn_from(R, Z):
    """ring list -> (r_layer, z_turns) for field.field_at_points (all coils here have aligned turns)"""
    return np.unique(R), np.unique(Z)


def forces(sys: DualSystem, I1: float, I2: float):
    """Lorentz force of every turn of both coils at the currents I1, I2: [dict inner, dict outer], arrays (n_layers, n_turns)"""
    out = []
    for k, (lay, Ik, Io) in enumerate(((sys.l1, I1, I2), (sys.l2, I2, I1))):
        f1 = sys.f_own[k]
        shape = (lay.n_layers, lay.n_turns)
        Rr = np.repeat(lay.r_layer[:, None], lay.n_turns, axis=1)
        Bz_o = sys.cross[k][1].reshape(shape) * Io
        Br_o = sys.cross[k][0].reshape(shape) * Io
        Fr_own, Fz_own = f1["Fr"] * Ik * Ik, f1["Fz"] * Ik * Ik
        out.append(dict(Fr=Fr_own + 2 * np.pi * Rr * Ik * Bz_o, Fz=Fz_own - 2 * np.pi * Rr * Ik * Br_o,
                        Br=f1["Br"] * Ik + Br_o, Bz=f1["Bz"] * Ik + Bz_o, Fr_own=Fr_own, Fz_own=Fz_own))
    return out


def evaluate_dual(inner: Design, outer: Design, V_in: float, V_out: float, circ_in: Circuit = Circuit(),
                  circ_out: Circuit = Circuit(), delay: Union[str, float] = "align", clearance: Optional[float] = 0.5e-3,
                  mesh: str = "fine", ps_in: Prestress = Prestress(), ps_out: Prestress = Prestress(), plasticity: str = "mises",
                  damage=None, B_target: Optional[float] = None, at: str = "load") -> Dict:
    """both coils: coupled pulse, total field, forces and stresses at the time of the largest total centre field.
    clearance: radial gap between the coils (the bore of the outer coil follows from it; None = keep outer.bore_d).
    B_target: scale both charging voltages together (same ratio V_out / V_in) to reach this total centre field.
    at = "load": the stresses of each coil at the instant of its own largest load (largest radial force of a turn; default);
    at = "field": both coils at the instant of the largest total centre field."""
    if circ_in.skin_effect or circ_out.skin_effect:
        raise ValueError("the two-coil model has no skin effect: switch it off in both circuits")
    d2 = outer_design(inner, outer, clearance) if clearance is not None else outer
    sysm = DualSystem(inner, d2, circ_in, circ_out)
    dl = sysm.align(V_in, V_out) if delay == "align" else float(delay)
    p = sysm.pulse(V_in, V_out, dl)
    if B_target is not None:
        for _ in range(6):
            s = B_target / p.B_peak
            if abs(s - 1) < 2e-4:
                break
            V_in, V_out = V_in * s, V_out * s
            if delay == "align":
                dl = sysm.align(V_in, V_out)
            p = sysm.pulse(V_in, V_out, dl)
    k = p.k_peak
    I1, I2 = float(p.I1[k]), float(p.I2[k])
    # the instant of the largest load of each coil (largest radial force of a turn): it can differ from the field peak
    st = max(len(p.t) // 2000, 1)
    idx = np.arange(0, len(p.t), st)
    fl = [forces(sysm, p.I1[j], p.I2[j]) for j in idx]
    Fr_in = np.array([x[0]["Fr"].max() for x in fl])
    Fr_out = np.array([x[1]["Fr"].max() for x in fl])
    k_in = int(idx[np.argmax(Fr_in)]) if at == "load" else k
    k_out = int(idx[np.argmax(Fr_out)]) if at == "load" else k
    res = []
    for kk, (d, lay, ps, c) in ((k_in, (inner, sysm.l1, ps_in, circ_in)), (k_out, (d2, sysm.l2, ps_out, circ_out))):
        a, b = float(p.I1[kk]), float(p.I2[kk])
        f = forces(sysm, a, b)[0 if d is inner else 1]
        I = a if d is inner else b
        if ps.active:
            zero = np.zeros_like(f["Fr"])
            kw = dict(mesh=mesh, ps=ps, plasticity=plasticity, damage=damage)
            frame_state = None
            if ps.F_axial and ps.frame is not None:
                fa = fem.solve(d, lay, zero, zero, cold=False, F_axial=ps.F_axial, **kw)
                frame_state = dict(F0=ps.F_axial, K=ps.frame.stiffness(lay.r_wi, lay.r_sleeve, lay.length), u0=fa.info["u_end"],
                                   dth=ps.frame.thermal_stretch(lay.length) if ps.cooldown else 0.0)
            F_const = ps.F_axial if frame_state is None else 0.0
            fr = fem.solve(d, lay, zero, zero, cold=True, F_axial=F_const, frame_state=frame_state, **kw)
            fe = fem.solve(d, lay, f["Fr"], f["Fz"], cold=True, F_axial=F_const, frame_state=frame_state,
                           state=fr.state if damage is not None else None, **kw)
            sf_rest = safety.safety_factors(d, fr)
        else:
            fe = fem.solve(d, lay, f["Fr"], f["Fz"], mesh=mesh, plasticity=plasticity, damage=damage)
            sf_rest = None
        r = dict(design=d, layout=lay, fe=fe, forces=f, I=I, B=p.B_peak, V=V_in if d is inner else V_out, prestress=ps,
                 sf=safety.safety_factors(d, fe), sf_rest=sf_rest, per_il=safety.per_interlayer(d, fe), eps_p=float(fe.eps_p.max()),
                 kB=sysm.kB1 if d is inner else sysm.kB2, circuit=c, damage=damage,
                 t_mech=float(p.t[kk]), I_in=a, I_out=b, B_mech=float(p.B0[kk]),
                 state=f"mechanics at t = {p.t[kk]*1e3:.3f} ms (" + ("largest load of this coil" if at == "load" else "largest total field")
                       + f"): B centre {p.B0[kk]:.1f} T, I_inner {a/1e3:.2f} kA, I_outer {b/1e3:.2f} kA")
        if damage is not None and fe.damage is not None:
            from . import damage as _dm
            r.update(damage_summary=_dm.summary(d, lay, fe), damage_text=_dm.summary_text(d, lay, fe))
        res.append(r)
    # load of each coil over time: is the instant of the largest field also the instant of the largest load?
    fpk = forces(sysm, I1, I2)
    # clearance check: radial displacement of the inner shell surface vs the bore of the outer coil (each coil at its own
    # instant of mechanics: the sum is an upper bound of the closure)
    u_in = float(res[0]["fe"].u[-1, :, 0].max())
    u_out = float(res[1]["fe"].u[0, :, 0].min())
    gap0 = sysm.l2.r_wi - sysm.l1.r_out
    return dict(inner=res[0], outer=res[1], system=sysm, pulse=p, delay=dl, V_in=V_in, V_out=V_out, I_in=I1, I_out=I2,
                B=p.B_peak, M12=sysm.M12, Fr_in_ratio=float(Fr_in.max() / max(fpk[0]["Fr"].max(), 1e-9)),
                Fr_out_ratio=float(Fr_out.max() / max(fpk[1]["Fr"].max(), 1e-9)), at=at,
                clearance=gap0, clearance_peak=gap0 + u_out - u_in, u_inner_surface=u_in, u_outer_bore=u_out)


def summary_dual(r: Dict) -> str:
    p, sysm = r["pulse"], r["system"]
    l1, l2 = sysm.l1, sysm.l2
    c1, c2 = sysm.c1, sysm.c2
    E1, E2 = 0.5 * c1.C * r["V_in"] ** 2, 0.5 * c2.C * r["V_out"] ** 2
    s = (f"INNER COIL  {r['inner']['design'].label()}\n"
         f"OUTER COIL  {r['outer']['design'].label()}\n"
         f"  outer coil: bore {2*l2.r_wi*1e3:.2f} mm (inner coil outer diameter {2*l1.r_out*1e3:.2f} mm, radial clearance "
         f"{r['clearance']*1e3:.2f} mm), outer diameter {2*l2.r_out*1e3:.1f} mm, length {l2.length*1e3:.1f} mm, {l2.n_layers*l2.n_turns} turns\n"
         f"  field per ampere at the centre: inner {sysm.kB1*1e3:.3f} mT/A, outer {sysm.kB2*1e3:.3f} mT/A; inductance inner "
         f"{sysm.L1*1e6:.2f} uH, outer {sysm.L2*1e6:.2f} uH, mutual {sysm.M12*1e6:.2f} uH (coupling {sysm.M12/np.sqrt(sysm.L1*sysm.L2):.3f})\n"
         f"  banks: inner {c1.C*1e6:.0f} uF at {r['V_in']:.0f} V ({E1/1e3:.2f} kJ), outer {c2.C*1e6:.0f} uF at {r['V_out']:.0f} V "
         f"({E2/1e3:.2f} kJ); inner bank fired {r['delay']*1e3:+.3f} ms after the outer bank\n"
         f"  largest total centre field {p.B_peak:.2f} T at t = {p.t_peak*1e3:.3f} ms: inner coil {p.B1[p.k_peak]:.2f} T "
         f"(I {r['I_in']/1e3:.2f} kA), outer coil {p.B2[p.k_peak]:.2f} T (I {r['I_out']/1e3:.2f} kA), shell eddy currents "
         f"{p.B_peak - p.B1[p.k_peak] - p.B2[p.k_peak]:+.2f} T\n"
         f"  peaks alone: inner {p.I1.max()/1e3:.2f} kA at {p.t[np.argmax(p.I1)]*1e3:.3f} ms, outer {p.I2.max()/1e3:.2f} kA at "
         f"{p.t[np.argmax(p.I2)]*1e3:.3f} ms; copper at the end: inner {p.T1[-1]:.0f} K, outer {p.T2[-1]:.0f} K; heat in the shells "
         f"{p.E_shell:.0f} J\n"
         f"  largest radial force per turn over the pulse / at the field peak: inner {r['Fr_in_ratio']:.3f}, outer {r['Fr_out_ratio']:.3f}"
         + ("   (> 1: the coil is loaded more at another time than at the field peak" + ("; its stresses below are at that time)" if r["at"] == "load" else ")")
            if max(r['Fr_in_ratio'], r['Fr_out_ratio']) > 1.005 else "")
         + f"\n  radial clearance at the field peak {r['clearance_peak']*1e6:.0f} um (inner coil outer surface +{r['u_inner_surface']*1e6:.1f} um, "
         f"outer coil bore {r['u_outer_bore']*1e6:+.1f} um)" + ("  -> THE COILS TOUCH" if r["clearance_peak"] <= 0 else ""))
    for name in ("inner", "outer"):
        x = r[name]
        f = x["forces"]
        lay = x["layout"]
        s += (f"\n  {name.upper()} COIL, {x['state']}:\n    largest force per turn Fr {f['Fr'].max()/1e3:.2f} kN (own field alone "
              f"{f['Fr_own'].max()/1e3:.2f}), |Fz| {np.abs(f['Fz']).max()/1e3:.2f} kN; axial force per half {-f['Fz'][:, lay.z > 0].sum()/1e3:.1f} kN; "
              f"max plastic strain {x['eps_p']*100:.2f} %\n    SF: " + ", ".join(f"{k} {v:.3f}" for k, v in x["sf"].items()))
        if x.get("damage_text"):
            s += "\n" + x["damage_text"]
    return s


# ---- plots ---------------------------------------------------------------------------------------------------------------------------
def plot_dual_pulse(r: Dict, prefix: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = r["pulse"]
    t = p.t * 1e3
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), layout="constrained")
    a = ax[0]
    a.plot(t, p.I1 / 1e3, color="#104281", lw=1.8, label="inner coil")
    a.plot(t, p.I2 / 1e3, color="#e07b00", lw=1.8, label="outer coil")
    a.axvline(p.t_peak * 1e3, color="0.5", lw=0.8, ls=":")
    a.set_xlabel("t (ms)"); a.set_ylabel("current (kA)"); a.grid(alpha=0.3); a.legend(fontsize=8, frameon=False)
    a.set_title(f"currents; inner bank fired {r['delay']*1e3:+.3f} ms after the outer bank", fontsize=10)
    b = ax[1]
    b.plot(t, p.B0, color="k", lw=2.0, label=f"total (max {p.B_peak:.1f} T at {p.t_peak*1e3:.3f} ms)")
    b.plot(t, p.B1, color="#104281", lw=1.3, ls="--", label="inner coil")
    b.plot(t, p.B2, color="#e07b00", lw=1.3, ls="--", label="outer coil")
    b.plot(t, p.B0 - p.B1 - p.B2, color="0.5", lw=1.0, ls=":", label="shell eddy currents")
    b.axvline(p.t_peak * 1e3, color="0.5", lw=0.8, ls=":")
    b.set_xlabel("t (ms)"); b.set_ylabel("centre field (T)"); b.grid(alpha=0.3); b.legend(fontsize=8, frameon=False)
    b.set_title("centre field", fontsize=10)
    c = ax[2]
    c.plot(t, p.T1, color="#104281", lw=1.8, label="inner coil")
    c.plot(t, p.T2, color="#e07b00", lw=1.8, label="outer coil")
    c.set_xlabel("t (ms)"); c.set_ylabel("copper temperature (K), adiabatic mean"); c.grid(alpha=0.3); c.legend(fontsize=8, frameon=False)
    c.set_title(f"heating: inner {p.T1[-1]:.0f} K, outer {p.T2[-1]:.0f} K at the end", fontsize=10)
    fig.savefig(f"{prefix}_dual_pulse.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_dual_field(r: Dict, prefix: str, nr: int = 130, nz: int = 150):
    """|B| and B_z on the cross-section of both coils at the instant of the largest total field, and B_z on the axis"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sysm, p = r["system"], r["pulse"]
    l1, l2 = sysm.l1, sysm.l2
    I1, I2 = r["I_in"], r["I_out"]
    rmax, zmax = 1.15 * l2.r_out, 0.8 * max(l1.length, l2.length) + 0.5 * l2.r_out
    rr, zz = np.linspace(1e-6, rmax, nr), np.linspace(-zmax, zmax, nz)
    Rg, Zg = np.meshgrid(rr, zz, indexing="ij")
    Br, Bz = np.zeros(Rg.size), np.zeros(Rg.size)
    for lay, I in ((l1, I1), (l2, I2)):
        a, b = field.field_at_points(Rg.ravel(), Zg.ravel(), lay.r_layer, lay.z, I)
        Br += a; Bz += b
    Br, Bz = Br.reshape(Rg.shape), Bz.reshape(Rg.shape)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    for a, V, lbl, cm in ((ax[0], np.hypot(Br, Bz), "|B| (T)", "viridis"), (ax[1], Bz, "B_z (T)", "RdBu_r")):
        vmax = np.percentile(np.abs(V), 99.5)
        m = a.pcolormesh(zz * 1e3, rr * 1e3, V, cmap=cm, shading="auto", vmin=(-vmax if cm == "RdBu_r" else 0), vmax=vmax)
        fig.colorbar(m, ax=a, label=lbl)
        for lay, col in ((l1, "w"), (l2, "w")):
            zl = 0.5 * lay.length * 1e3
            for r0, r1 in ((lay.r_w1, lay.r_wo), (lay.r_wo, lay.r_sleeve), (lay.r_sleeve, lay.r_out)):
                a.add_patch(plt.Rectangle((-zl, r0 * 1e3), 2 * zl, (r1 - r0) * 1e3, fill=False, ec=col, lw=0.6))
        a.set_xlabel("z (mm)"); a.set_ylabel("r (mm)"); a.set_title(f"{lbl} at t = {p.t_peak*1e3:.3f} ms", fontsize=10)
        a.set_aspect("equal")
    c = ax[2]
    za = np.linspace(-zmax, zmax, 400)
    b1 = field.field_at_points(np.zeros_like(za), za, l1.r_layer, l1.z, I1)[1]
    b2 = field.field_at_points(np.zeros_like(za), za, l2.r_layer, l2.z, I2)[1]
    c.plot(za * 1e3, b1 + b2, "k", lw=2, label="total"); c.plot(za * 1e3, b1, color="#104281", ls="--", label="inner coil")
    c.plot(za * 1e3, b2, color="#e07b00", ls="--", label="outer coil")
    c.set_xlabel("z on the axis (mm)"); c.set_ylabel("B_z (T)"); c.grid(alpha=0.3); c.legend(fontsize=8, frameon=False)
    c.set_title("field on the axis at the field peak (without the shell currents)", fontsize=10)
    fig.savefig(f"{prefix}_dual_field.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_dual_all(r: Dict, prefix: str):
    """the two system plots plus, for each coil, the stress, displacement (and damage) plots of the single-coil model"""
    import os
    from . import plots
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    plot_dual_pulse(r, prefix)
    plot_dual_field(r, prefix)
    for name in ("inner", "outer"):
        x = r[name]
        fs = [plots.plot_forces, plots.plot_z, plots.plot_r, plots.plot_interlayers, plots.plot_gaps, plots.plot_displacement,
              plots.plot_deformation, plots.plot_displacement_lines]
        if x["fe"].damage is not None:
            fs.insert(0, plots.plot_damage)
        for f in fs:
            f(x, f"{prefix}_{name}")
