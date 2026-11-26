"""Comparison of the circuit model with measured shots, and fits.

    fit_circuit        least-squares fit of L_ext, R_ext (and optionally one start temperature) to measured current traces
    resistance_check   resistance after each shot vs the model; detects readings that were taken too late
    compare_effects    every combination of model switches (skin effect, magnetoresistance, shell eddy currents, coil L)
    calibrate          general fit of model parameters (CAL_PARAMS) to traces and resistances after the shots

fit_circuit:

The coil is fixed (computed from the design, or the measured L_coil / R_coil_300 of the Circuit); only L_ext and R_ext of the
bank and the leads are varied.  The fit minimises the difference of model and measured current over all shots together
(time 0 ... end of the measured pulse, every shot normalised by its own peak).  The fitted values absorb what the model gets
slightly wrong (coil inductance, R(T), ...): they belong to the switches used for the fit (magnetoresistance, shell eddy currents,
rho77/rho293 of the conductor, L_coil / R_coil_300).

Start temperature:
  * a shot with a measured resistance before the shot (Shot.R_before) starts at the temperature that follows from it
    (circuit.temperature_from_resistance, with R_ref / T_ref / R_lead of the Circuit); the other shots start at Circuit.T0;
  * fit_T0=True: the start temperature is a third fit parameter, one value for all shots (it replaces the temperatures from
    R_before; the result can then be compared with them).
A shot with a resistance measured after the shot (Shot.R_after) is compared with the model's end temperature.
"""
from __future__ import annotations

from dataclasses import replace
from typing import List

import numpy as np
from scipy.optimize import least_squares

from . import circuit, field
from .circuit import Circuit
from .geometry import Design, build_layout
from .measured import Shot


def coil_parameters(d: Design, circ: Circuit) -> dict:
    """inductance, R(293 K), alpha, heat capacity, shell rings and MR weights of the coil, as in model.evaluate"""
    lay = build_layout(d)
    cu = d.materials()["conductor"]
    L_calc = field.total_inductance(lay.r_layer, lay.z, lay.a_eq)
    R20_calc = cu.resistivity * lay.wire_length / lay.cu_area
    from . import skin
    return dict(lay=lay, d=d, cu=cu, fil=skin.build_filaments(d, lay, circ) if circ.skin_effect else None,
                L=circ.L_coil or L_calc, L_calc=L_calc,
                R20=circuit.coil_R293(circ, R20_calc, cu.alpha), R20_calc=R20_calc,
                alpha=cu.alpha, heat_cap=cu.density * lay.cu_area * lay.wire_length * cu.cp * circ.heat_scale,
                shell=circuit.shell_rings(lay, d.t_shell, circ), mr=circuit.mr_turns(lay) if circ.magnetoresistance else None,
                kB=field.axis_field_per_amp(lay.r_layer, lay.z))


def pulse(cp: dict, circ: Circuit, V0: float):
    if circ.skin_effect:
        from . import skin
        cu = cp["cu"]
        return skin.run_pulse(cp["d"], cp["lay"], V0, circ, cp["R20"], cu.alpha, cu.cp * circ.heat_scale, cu.density, L_scale=cp["L"] / cp["L_calc"],
                              fil=cp["fil"])[0]
    return circuit.run_pulse(cp["L"], cp["R20"], cp["alpha"], cp["heat_cap"], V0, circ, cp["shell"], cp["mr"])


def shot_circuit(circ: Circuit, shot, alpha: float, T0_fit=None) -> Circuit:
    """the circuit of one shot: its own R_before / R_after, T0 from R_before (or the fitted common T0)"""
    c = replace(circ, R_before=getattr(shot, "R_before", None), R_after=getattr(shot, "R_after", None))
    if T0_fit is not None:
        return replace(c, T0=float(T0_fit))
    return circuit.with_measured_start(c, alpha)


def _residuals(cp, circ, shots, n_pts=200, T0_fit=None):
    res = []
    for s in shots:
        p = pulse(cp, shot_circuit(circ, s, cp["alpha"], T0_fit), s.V0)
        tt = np.linspace(0.0, s.t_end, n_pts)
        Im = np.interp(tt, s.t, s.I)
        Ip = np.interp(tt, p.t, p.I, right=0.0)
        res.append((Ip - Im) / s.I_peak)
    return np.concatenate(res)


def fit_circuit(d: Design, shots: List[Shot], circ: Circuit = Circuit(), x0=None, log=print, fit_T0: bool = False,
                fit_R_ext: bool = False, fit_L_ext: bool = True, T0_bounds=(60.0, 200.0)) -> dict:
    """least-squares fit of L_ext [H] and R_ext [Ohm] (and with fit_T0 one common start temperature [K]); returns the fitted
    Circuit, the values and the comparison per shot (peak, timing, rms, start temperature, end temperature vs R_after).
    By default R_ext is NOT fitted: it keeps the value of the Circuit (the measured bank + cable resistance, 13.7 mOhm);
    fit_R_ext=True fits it too.  NOTE: the start temperature and R_ext
    are almost interchangeable for the current trace (a colder coil with more external resistance gives nearly the same pulse), so
    fit T0 only with R_ext fixed, or better determine T0 from the measured resistance before the shot."""
    cp = coil_parameters(d, circ)
    alpha = cp["alpha"]
    names, x, lo, hi, sc = [], [], [], [], []
    if fit_L_ext:
        names.append("L_ext"); x.append(circ.L_ext * 1e6); lo.append(0.0); hi.append(100.0); sc.append(1.0)
    if fit_R_ext:
        names.append("R_ext"); x.append(circ.R_ext * 1e3); lo.append(0.0); hi.append(500.0); sc.append(1.0)
    if fit_T0:
        T_meas = [shot_circuit(circ, s, alpha).T0 for s in shots]
        names.append("T0"); x.append(float(np.clip(np.mean(T_meas), T0_bounds[0] + 1, T0_bounds[1] - 1)))
        lo.append(T0_bounds[0]); hi.append(T0_bounds[1]); sc.append(10.0)
    if not names:
        raise ValueError("nothing to fit")
    if x0 is not None:
        x = list(x0)

    def unpack(v):
        kv = dict(zip(names, v))
        c = replace(circ, L_ext=kv.get("L_ext", circ.L_ext * 1e6) * 1e-6, R_ext=kv.get("R_ext", circ.R_ext * 1e3) * 1e-3)
        return c, kv.get("T0")

    def fun(v):
        c, T0 = unpack(v)
        return _residuals(cp, c, shots, T0_fit=T0)

    r = least_squares(fun, x, bounds=(lo, hi), diff_step=1e-3, x_scale=sc)
    fitted, T0_fit = unpack(r.x)
    if T0_fit is not None:
        fitted = replace(fitted, T0=T0_fit)
    at_bound = [n for n, v, a, b in zip(names, r.x, lo, hi) if v <= a + 1e-6 * max(1, abs(a)) or v >= b - 1e-6 * max(1, abs(b))]
    per_shot = []
    for s in shots:
        cs = shot_circuit(fitted, s, alpha, T0_fit)
        p = pulse(cp, cs, s.V0)
        tt = np.linspace(0.0, s.t_end, 400)
        Im, Ip = np.interp(tt, s.t, s.I), np.interp(tt, p.t, p.I, right=0.0)
        per_shot.append(dict(name=s.name, V0=s.V0, rms=float(np.sqrt(np.mean((Ip - Im) ** 2)) / s.I_peak),
                             I_peak_meas=s.I_peak, I_peak_model=p.I_peak, t_peak_meas=s.t_peak, t_peak_model=p.t_peak,
                             t_end_meas=s.t_end, t_end_model=float(p.t[-1]), pulse=p, T0=cs.T0,
                             T0_from_R=(None if s.R_before is None or circ.R_ref is None else
                                        circuit.temperature_from_resistance(s.R_before, circ.R_ref, circ.T_ref, alpha, circ.R_lead)),
                             T_end_model=p.T_end, T_after_meas=circuit.end_temperature_measured(cs, alpha),
                             R_end_model=(None if circ.R_ref is None else
                                          circuit.resistance_at(p.T_end, circ.R_ref, circ.T_ref, alpha, circ.R_lead)),
                             R_before=s.R_before, R_after=s.R_after))
    out = dict(circuit=fitted, L_ext=fitted.L_ext, R_ext=fitted.R_ext, T0=T0_fit, fit_T0=fit_T0, fitted=names, at_bound=at_bound,
               per_shot=per_shot, coil=cp,
               success=r.success, rms_total=float(np.sqrt(np.mean(r.fun ** 2))))
    if log:
        log(fit_text(out))
    return out


def fit_text(f: dict) -> str:
    c, cp = f["circuit"], f["coil"]
    fx = f.get("fitted", ["L_ext", "R_ext"])
    s = (f"fitted: L_ext = {f['L_ext']*1e6:.3f} uH" + ("" if "L_ext" in fx else " (fixed)") + f", R_ext = {f['R_ext']*1e3:.2f} mOhm"
         + ("" if "R_ext" in fx else " (fixed)")
         + (f", start temperature T0 = {f['T0']:.1f} K (common to all shots)" if f.get("fit_T0") else "")
         + f"   (total rms {f['rms_total']*100:.2f} % of the peaks)\n"
         + (f"  WARNING: {', '.join(f['at_bound'])} at the bound of the fit range: the fit is not determined (T0 and R_ext trade "
            "against each other; fix R_ext or use the resistance measured before the shot)\n" if f.get("at_bound") else "")
         + f"  coil: L {cp['L']*1e6:.2f} uH ({'measured' if c.L_coil else 'computed'}), R(293 K) {cp['R20']*1e3:.2f} mOhm "
         f"({'from R_ref' if c.R_from_ref and c.R_ref else 'measured' if c.R_coil_300 else 'computed'}); C {c.C*1e6:.0f} uF, crowbar {c.R_crowbar:.0f} Ohm, T0 {c.T0:.0f} K, "
         f"magnetoresistance {'on' if c.magnetoresistance else 'off'}, shell eddy currents {'on' if c.shell_eddy else 'off'}, "
         f"skin effect {'on' if c.skin_effect else 'off'}")
    for r in f["per_shot"]:
        s += (f"\n  {r['name']}: V0 {r['V0']:.0f} V, peak {r['I_peak_meas']/1e3:.2f} (meas) vs {r['I_peak_model']/1e3:.2f} kA (fit), "
              f"peak time {r['t_peak_meas']*1e3:.3f} vs {r['t_peak_model']*1e3:.3f} ms, end {r['t_end_meas']*1e3:.3f} vs "
              f"{r['t_end_model']*1e3:.3f} ms, rms {r['rms']*100:.2f} %")
        s += f"\n      start {r['T0']:.1f} K"
        if r.get("T0_from_R") is not None:
            s += f" (from R_before {r['R_before']*1e3:.2f} mOhm: {r['T0_from_R']:.1f} K)"
        s += f"; end of the pulse {r['T_end_model']:.1f} K (model)"
        if r.get("T_after_meas") is not None:
            s += (f", from R_after {r['R_after']*1e3:.2f} mOhm: {r['T_after_meas']:.1f} K (model would read "
                  f"{r['R_end_model']*1e3:.2f} mOhm right after the pulse)")
    return s


# ---- measured resistances before / after the shots --------------------------------------------------------------------
def resistance_check(d: Design, shots: List[Shot], circ: Circuit = Circuit(), thr_min: float = 0.05, break_dR: float = 1.0e-3) -> dict:
    """compare the resistance measured after every shot with the end of the pulse computed from the MEASURED current
    (adiabatic heating from the start temperature given by the resistance before the shot, with magnetoresistance).

    A reading taken some time after the pulse is too low: the coil has already cooled in the nitrogen.  The relative difference
    d = R_after / R_end(model) - 1 is computed for every shot; its trend over V0 is the upper (75 %) quantile line within each series
    of shots between two re-coolings (a late reading can only be too low, so the upper part is the reference).  Shots with d more than thr_min below the trend
    are marked 'late' and get the corrected value R_after_used = R_end(model) (1 + trend), the reading that fits the neighbours.
    Readings more than 2 thr_min above the trend are marked 'high' and kept.  The start temperature implied by
    R_after (the T0 for which the computed end temperature equals the measured one) is listed too: for good readings it should
    agree with the T0 from R_before."""
    from scipy.optimize import brentq
    from .measured import heating
    cp = coil_parameters(d, circ)
    a, R20, hc, mr = cp["alpha"], cp["R20"], cp["heat_cap"], cp["mr"]
    if circ.R_ref is None:
        raise ValueError("resistance_check needs Circuit.R_ref (reference resistance at T_ref)")
    rows = []
    for s in shots:
        cs = shot_circuit(circ, s, a)
        k = max(int(np.searchsorted(s.t, s.t_end)) - 1, 1)
        T_end = lambda T0: float(heating(s.t[:k + 1], s.I[:k + 1], R20, a, hc, T0, mr, circ.mr_scale)[-1])
        Te = T_end(cs.T0)
        Re = circuit.resistance_at(Te, circ.R_ref, circ.T_ref, a, circ.R_lead)
        row = dict(name=s.name, V0=s.V0, R_before=s.R_before, R_after=s.R_after, T0=cs.T0, T0_from_R=s.R_before is not None,
                   T_end=Te, R_end=Re, d=None, T_after=None, T0_from_after=None)
        if s.R_after is not None:
            Ta = circuit.temperature_from_resistance(s.R_after, circ.R_ref, circ.T_ref, a, circ.R_lead)
            row.update(d=s.R_after / Re - 1.0, T_after=Ta)
            try:
                row["T0_from_after"] = brentq(lambda T0: T_end(T0) - Ta, 30.0, max(Ta, 31.0), xtol=0.05)
            except ValueError:
                row["T0_from_after"] = None
        rows.append(row)
    # A late reading can only be too LOW.  The shots are split into series where the coil was re-cooled (R_before drops by more than
    # break_dR); in every series the trend of d over V0 is the upper quantile line (linear quantile regression, q = 0.75), so the
    # late readings do not pull it down.  Readings more than thr_min below the trend are 'late'.
    from scipy.optimize import linprog
    idx = [i for i, r in enumerate(rows) if r["d"] is not None]
    ds = np.array([rows[i]["d"] for i in idx])
    med = float(np.median(ds)) if len(ds) else 0.0
    series, cur = [], []
    for i in idx:
        if cur and rows[i]["R_before"] is not None and rows[cur[-1]]["R_before"] is not None \
                and rows[cur[-1]]["R_before"] - rows[i]["R_before"] > break_dR:
            series.append(cur); cur = []
        cur.append(i)
    if cur:
        series.append(cur)
    for k, ser in enumerate(series):
        x = np.array([rows[i]["V0"] for i in ser], float); y = np.array([rows[i]["d"] for i in ser])
        xm = x - x.mean()
        A = np.c_[np.ones_like(x), xm] if len(ser) >= 5 else np.ones((len(ser), 1))
        n, m = A.shape
        # min sum q u + (1-q) v  with  A beta + u - v = y,  u, v >= 0
        q = 0.75
        res = linprog(np.r_[np.zeros(m), q * np.ones(n), (1 - q) * np.ones(n)], A_eq=np.c_[A, np.eye(n), -np.eye(n)], b_eq=y,
                      bounds=[(None, None)] * m + [(0, None)] * 2 * n, method="highs")
        tr = A @ res.x[:m]
        for i, t in zip(ser, tr):
            r = rows[i]
            r["trend"], r["series"] = float(t), k + 1
            if r["d"] < t - thr_min:
                r["status"], r["R_after_used"] = "late", r["R_end"] * (1.0 + t)
            elif r["d"] > t + 2 * thr_min:
                r["status"], r["R_after_used"] = "high", r["R_after"]
            else:
                r["status"], r["R_after_used"] = "ok", r["R_after"]
    thr = thr_min
    for r in rows:
        r.setdefault("status", "-"); r.setdefault("R_after_used", r["R_after"]); r.setdefault("trend", None); r.setdefault("series", None)
    return dict(rows=rows, median=med, threshold=thr, circuit=circ, R20=R20)


def resistance_text(c: dict) -> str:
    circ = c["circuit"]
    s = (f"resistance check: reference {circ.R_ref*1e3:.2f} mOhm at {circ.T_ref:.0f} K, leads {circ.R_lead*1e3:.2f} mOhm, coil R(293 K) in "
         f"the heating {c['R20']*1e3:.2f} mOhm; end of the pulse computed from the MEASURED current (adiabatic, magnetoresistance)\n"
         f"  diff = R_after / R_end(model) - 1 (median {c['median']*100:+.1f} %); trend = upper quantile line of diff over V0 per series of shots "
         f"(new series where R before drops); readings more than {c['threshold']*100:.1f} % below the trend are taken as late (the coil had "
         "already cooled) and replaced by the trend value\n"
         "    V0 | R before -> T0      | model end: T, R        | R after   (diff)   trend  status | T0 implied by R after | R after used")
    for r in c["rows"]:
        rb = f"{r['R_before']*1e3:5.2f} mOhm" if r["R_before"] is not None else "   -      "
        ra = f"{r['R_after']*1e3:5.2f} mOhm ({r['d']*100:+5.1f} %)" if r["R_after"] is not None else "   -                "
        t0a = f"{r['T0_from_after']:6.1f} K" if r.get("T0_from_after") is not None else "    -   "
        used = f"{r['R_after_used']*1e3:5.2f} mOhm" if r["R_after_used"] is not None else "-"
        tr = f"{r['trend']*100:+5.1f} %" if r.get("trend") is not None else "   -   "
        s += (f"\n  {r['V0']:5.0f} | {rb} -> {r['T0']:5.1f} K | {r['T_end']:5.1f} K, {r['R_end']*1e3:5.2f} mOhm | {ra} {tr} {r['status']:5s} | "
              f"{t0a:>8s}              | {used}")
    return s


# ---- calibration of the whole model to the measured shots -----------------------------------------------------------
CAL_PARAMS = {   # name: (unit factor for the report, unit, lower, upper)
    "L_ext": (1e6, "uH", 0.0, 20e-6), "R_ext": (1e3, "mOhm", 0.0, 40e-3),
    "L_coil_scale": (1.0, "x computed", 0.5, 2.0), "rho_shell_scale": (1.0, "x 304 at 77 K", 0.05, 1000.0),
    "mr_scale": (1.0, "x NIST Kohler Cu", 0.0, 20.0), "R_lead": (1e3, "mOhm", 0.0, 3e-3),
    "t_shift": (1e6, "us", -20e-6, 20e-6),   # the measured trace starts t_shift after the true start of the pulse (trigger level)
    "V_offset": (1.0, "V", -200.0, 200.0), "C_scale": (1.0, "x C", 0.8, 1.2),
    "heat_scale": (1.0, "x c_p(Cu) of the whole wire", 0.3, 3.0),
    "eddy_scale": (1.0, "x conductivity of the 304 shell (0 = no eddy currents)", 0.0, 5.0)}   # true charging voltage V0 + V_offset; capacitance   # the measured trace starts t_shift after the true start of the pulse (trigger level)


def _cal_circuit(circ: Circuit, names, x) -> Circuit:
    c = circ
    for n, v in zip(names, x):
        if n == "C_scale":
            c = replace(c, C=circ.C * v)
            continue
        if n == "eddy_scale":
            c = replace(c, shell_eddy=v > 1e-4, rho_shell=circ.rho_shell / max(v, 1e-4))
            continue
        if n in ("L_coil_scale", "t_shift", "V_offset"):
            continue                                                         # applied to the coil parameters in calibrate
        if n == "rho_shell_scale":
            c = replace(c, rho_shell=circ.rho_shell * v)
        else:
            c = replace(c, **{n: v})
    return c


_CAL = {}


def _cal_pulse(i):
    s, c, cp = _CAL["shots"][i], _CAL["c"], _CAL["cp"]
    cs = shot_circuit(c, s, cp["alpha"])
    p = pulse(cp, cs, s.V0 + _CAL["dV"])
    if hasattr(p, "R"):                     # keep only what is needed (smaller to send back from the worker)
        p = circuit.PulseResult(V0=p.V0, t=p.t, I=p.I, T=p.T, R=p.R, I_peak=p.I_peak, t_peak=p.t_peak, T_peak=p.T_peak, T_end=p.T_end)
    return cs.T0, p


def calibrate(d: Design, shots: List[Shot], circ: Circuit, names=("L_ext", "R_ext"), x0=None, w_R: float = 0.3, log=print,
              n_pts: int = 150, n_jobs: int = 1) -> dict:
    """fit the named model parameters (CAL_PARAMS) to the measured current traces AND the resistances measured after the shots.

    Every shot starts at the temperature from its R_before (Circuit.R_ref needed).  Residuals: the current trace (model - measured)
    / I_peak at n_pts times, and (R_end(model) / R_after - 1) / w_R for every shot with a reading after it (w_R = 0.3: a 1 % error of
    R_after weighs like a 0.3 % error of the whole trace ... set w_R = None to fit the traces only).  Use only R_after readings
    that were not taken late (resistance_check).  All model switches of circ are used (skin effect, eddy currents, MR)."""
    from scipy.optimize import least_squares
    names = list(names)
    lo = np.array([CAL_PARAMS[n][2] for n in names]); hi = np.array([CAL_PARAMS[n][3] for n in names])
    base = dict(L_ext=circ.L_ext, R_ext=circ.R_ext, L_coil_scale=1.0, rho_shell_scale=1.0, mr_scale=circ.mr_scale, R_lead=circ.R_lead,
                t_shift=3e-6, V_offset=0.0, C_scale=1.0, heat_scale=circ.heat_scale, eddy_scale=1.0 if circ.shell_eddy else 0.0)
    x0 = np.array([base[n] for n in names] if x0 is None else x0, float)
    sc = np.array([abs(v) if abs(v) > 0 else {"t_shift": 1e-6, "V_offset": 10.0}.get(n, 1.0) for n, v in zip(names, x0)])
    cp0 = coil_parameters(d, circ)
    hist = []

    def run(x):
        c = _cal_circuit(circ, names, x)
        cp = coil_parameters(d, c) if any(n in names for n in ("R_lead", "rho_shell_scale", "eddy_scale", "heat_scale")) else dict(cp0)
        if "rho_shell_scale" in names and not c.skin_effect:
            cp["shell"] = circuit.shell_rings(cp["lay"], d.t_shell, c)
        if "L_coil_scale" in names:
            cp["L"] = cp["L_calc"] * x[names.index("L_coil_scale")]
        ts = x[names.index("t_shift")] if "t_shift" in names else 0.0
        dV = x[names.index("V_offset")] if "V_offset" in names else 0.0
        _CAL.update(cp=cp, c=c, shots=shots, dV=dV)
        if n_jobs > 1 and len(shots) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(n_jobs, len(shots))) as pool:
                pulses = pool.map(_cal_pulse, range(len(shots)))
        else:
            pulses = [_cal_pulse(i) for i in range(len(shots))]
        out = []
        for s, (T0, p) in zip(shots, pulses):
            tt = np.linspace(0.0, s.t_end, n_pts)
            Re = None if c.R_ref is None else circuit.resistance_at(p.T_end, c.R_ref, c.T_ref, cp["alpha"], c.R_lead)
            out.append(dict(s=s, p=p, T0=T0, tr=(np.interp(tt + ts, p.t, p.I, right=0.0) - np.interp(tt, s.t, s.I)) / s.I_peak, ts=ts,
                            R_end=Re, dR=None if (Re is None or s.R_after is None) else Re / s.R_after - 1.0))
        return out, cp

    def res(xs):
        x = xs * sc
        out, _ = run(x)
        r = [o["tr"] for o in out]
        if w_R:
            r.append(np.array([o["dR"] / w_R for o in out if o["dR"] is not None]))
        r = np.concatenate(r)
        hist.append((x.copy(), float(np.sqrt(np.mean(r ** 2)))))
        if log:
            log("  " + ", ".join(f"{n} {v*CAL_PARAMS[n][0]:.4g}" for n, v in zip(names, x)) + f"  -> rms {hist[-1][1]*100:.3f} %")
        return r

    r = least_squares(res, x0 / sc, bounds=(lo / sc, hi / sc), diff_step=1e-3, x_scale="jac", xtol=1e-4, ftol=1e-5)
    x = r.x * sc
    out, cp = run(x)
    J = r.jac / sc[None, :]
    dof = max(len(r.fun) - len(x), 1)
    try:
        cov = np.linalg.inv(J.T @ J) * float(r.fun @ r.fun) / dof
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(len(x), np.nan)
    tr = np.concatenate([o["tr"] for o in out])
    dR = np.array([o["dR"] for o in out if o["dR"] is not None])
    return dict(names=names, x=x, err=err, out=out, cp=cp, circuit=_cal_circuit(circ, names, x), rms_trace=float(np.sqrt(np.mean(tr ** 2))),
                rms_R=float(np.sqrt(np.mean(dR ** 2))) if len(dR) else None, n_eval=len(hist), w_R=w_R)


def calibrate_text(c: dict, title: str = "") -> str:
    circ, cp = c["circuit"], c["cp"]
    s = f"{title}\n" if title else ""
    s += ("  model: " + ", ".join(k for k, v in (("skin effect", circ.skin_effect), ("shell eddy currents", circ.shell_eddy),
                                                ("magnetoresistance", circ.magnetoresistance)) if v) +
          f"; coil R from the measured R_ref {circ.R_ref*1e3:.2f} mOhm at {circ.T_ref:.0f} K" if circ.R_from_ref and circ.R_ref else "")
    s += "\n  fitted:"
    for n, v, e in zip(c["names"], c["x"], c["err"]):
        f, u = CAL_PARAMS[n][0], CAL_PARAMS[n][1]
        s += f"\n    {n:16s} {v*f:9.4g} +- {e*f:.2g} {u}"
    s += (f"\n  circuit: C {circ.C*1e3:.3f} mF, L_ext {circ.L_ext*1e6:.3f} uH, R_ext {circ.R_ext*1e3:.2f} mOhm, coil L {cp['L']*1e6:.3f} uH "
          f"(computed {cp['L_calc']*1e6:.3f}), coil R(293 K) {cp['R20']*1e3:.2f} mOhm, rho_shell {circ.rho_shell*1e9:.0f} nOhm m, "
          f"MR x{circ.mr_scale:.2f}, R_lead {circ.R_lead*1e3:.2f} mOhm, heat capacity x{circ.heat_scale:.3f}, "
          f"shell eddy currents {'on' if circ.shell_eddy else 'off'}")
    s += f"\n  rms deviation of the current traces {c['rms_trace']*100:.2f} % of I_peak"
    if c["rms_R"] is not None:
        s += f", of R after {c['rms_R']*100:.2f} %"
    s += ("\n  (measured times counted from the true start of the pulse: + t_shift)" if "t_shift" in c["names"] else "")
    s += "\n     V0 |  T0     T_end | I_peak model / meas      | t_peak model / meas | R after model / meas | trace rms"
    for o in c["out"]:
        sh, p = o["s"], o["p"]
        ra = f"{o['R_end']*1e3:6.2f} / {sh.R_after*1e3:6.2f} mOhm" if (o["R_end"] is not None and sh.R_after is not None) else "   -"
        s += (f"\n  {sh.V0:5.0f} | {o['T0']:5.1f} {p.T_end:6.1f} K | {p.I_peak/1e3:6.3f} / {sh.I_peak/1e3:6.3f} kA ({(p.I_peak/sh.I_peak-1)*100:+5.2f} %) | "
              f"{p.t_peak*1e6:4.0f} / {(sh.t[np.argmax(sh.I)] + o['ts'])*1e6:4.0f} us        | {ra} | {np.sqrt(np.mean(o['tr']**2))*100:5.2f} %")
    return s


def compare_effects(d: Design, shots: List[Shot], circ: Circuit, variants: dict, n_pts: int = 150, log=print) -> list:
    """run the measured shots with every model variant (name -> dict of Circuit fields, e.g. skin_effect, magnetoresistance,
    shell_eddy, L_coil) without fitting the circuit; only the trigger offset t_shift (start of the measured trace after the true
    start of the pulse) is optimised, by shifting the computed trace.  Returns per variant: rms of the traces, peak errors, t_peak
    errors and R_end(model)/R_after - 1."""
    from scipy.optimize import minimize_scalar
    rows = []
    for name, kw in variants.items():
        c = replace(circ, **kw)
        cp = coil_parameters(d, c)
        ps = []
        for s in shots:
            cs = shot_circuit(c, s, cp["alpha"])
            ps.append((s, cs, pulse(cp, cs, s.V0)))

        def rms(ts):
            r = []
            for s, cs, p in ps:
                tt = np.linspace(0.0, s.t_end, n_pts)
                r.append((np.interp(tt + ts, p.t, p.I, right=0.0) - np.interp(tt, s.t, s.I)) / s.I_peak)
            return float(np.sqrt(np.mean(np.concatenate(r) ** 2)))
        ts = float(minimize_scalar(rms, bounds=(-20e-6, 20e-6), method="bounded", options=dict(xatol=1e-8)).x)
        per = []
        for s, cs, p in ps:
            Re = None if c.R_ref is None else circuit.resistance_at(p.T_end, c.R_ref, c.T_ref, cp["alpha"], c.R_lead)
            per.append(dict(V0=s.V0, T0=cs.T0, T_end=p.T_end, dI=p.I_peak / s.I_peak - 1.0,
                            dt=p.t_peak - (s.t[np.argmax(s.I)] + ts), dR=None if (Re is None or s.R_after is None) else Re / s.R_after - 1.0))
        dR = [q["dR"] for q in per if q["dR"] is not None]
        row = dict(name=name, kw=kw, L_coil=cp["L"], t_shift=ts, rms=rms(ts), per=per,
                   rms_peak=float(np.sqrt(np.mean([q["dI"] ** 2 for q in per]))),
                   rms_R=float(np.sqrt(np.mean(np.square(dR)))) if dR else None)
        rows.append(row)
        if log:
            log(f"  {name:40s} trace rms {row['rms']*100:5.2f} %, peak rms {row['rms_peak']*100:5.2f} %, R after rms "
                f"{(row['rms_R'] or 0)*100:5.2f} %, t_shift {ts*1e6:5.1f} us")
    return rows


def effects_text(rows, circ: Circuit) -> str:
    s = (f"model variants against the measured shots (circuit fixed: C {circ.C*1e3:.2f} mF, L_ext {circ.L_ext*1e6:.2f} uH, R_ext "
         f"{circ.R_ext*1e3:.2f} mOhm; start temperature from R_before; only the trigger offset t_shift optimised)\n"
         "  variant                                   | coil L  | trace rms | peak err (low V -> high V)        | t_peak err      | R after err (low -> high)        | t_shift")
    for r in sorted(rows, key=lambda r: r["rms"]):
        pk = " ".join(f"{q['dI']*100:+4.1f}" for q in r["per"])
        tp = " ".join(f"{q['dt']*1e6:+3.0f}" for q in r["per"])
        dr = " ".join(f"{q['dR']*100:+4.1f}" if q["dR"] is not None else "  - " for q in r["per"])
        s += (f"\n  {r['name']:41s} | {r['L_coil']*1e6:5.2f}uH | {r['rms']*100:6.2f} %  | {pk} % | {tp} us | {dr} % | {r['t_shift']*1e6:4.1f} us")
    return s
