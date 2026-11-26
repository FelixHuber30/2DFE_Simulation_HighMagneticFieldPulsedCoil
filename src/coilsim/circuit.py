"""Capacitor-bank discharge through the coil: heating of the copper, R(T), and (switches) magnetoresistance of the copper and
eddy currents in the steel shell.

Circuit: bank C charged to V0 -> R_ext + L_ext + coil (L, R); the switch opens at the first current zero, so the pulse is one
half-wave.  An optional crowbar resistor R_crowbar takes over once the bank voltage reverses (default 50 Ohm: practically none).

    V_C = V0 - Q / C,   dQ/dt = I - max(-V_C, 0) / R_crowbar
    [L + L_ext  M_s^T] d/dt [I  ]   [V_C - (R(T, I) + R_ext) I]
    [M_s        L_s  ]      [i_s] = [- R_s i_s                ]          (shell rings only with shell_eddy)
    m c_p(T) dT/dt = I^2 R(T, I)                                          adiabatic heating of the conductor from T0
    R(T) = R_293 (1 + alpha (T - 293 K));  magnetoresistance: x (sum_k w_k (1 + MR(B_k)))  Kohler's rule, NIST copper fit

Measured coil resistance: R_ref read at the known temperature T_ref (lab coil: 6.9 mOhm at 77 K, of which R_lead = 2.5 mOhm are
leads and contacts),
R_before measured just before a shot and R_after just after it.  With the linear R(T) of the conductor,
    (R - R_lead) / (R_ref - R_lead) = f(T) / f(T_ref),   f(T) = 1 + alpha (T - 293 K)
gives the start temperature (from R_before; it replaces T0) and the temperature after the shot (from R_after; compared with the
model).  R_lead: resistance of leads and contacts in series with the coil that does not change with the coil temperature.

The coil (L, R, heat capacity, B/I) is computed from the design; optionally the MEASURED coil inductance (L_coil) and resistance at
300 K (R_coil_300) replace the computed values.  L_ext / R_ext: the external circuit (measured: 2.8 uH, 13.7 mOhm).
Optional: skin effect (skin.py, Circuit.skin_effect), factors on the magnetoresistance and on the heat capacity (mr_scale,
heat_scale; 1 = copper values).  Settings that reproduce the measured shots of the lab coil best: skin effect on, shell eddy
currents off, L_coil = 21 uH, R_ref = 6.9 mOhm with R_lead = 2.5 mOhm (see fit.compare_effects).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import field

T_REF = 293.15
_CP_T = np.array([40, 60, 77, 100, 150, 200, 250, 293.15, 400, 500, 600, 800, 1000, 1358.0])     # copper c_p(T), J/(kg K)
_CP_CU = np.array([60, 137, 192, 254, 323, 356, 376, 385, 397, 408, 417, 433, 451, 480.0])


@dataclass
class Circuit:
    """the pulse circuit (defaults: the lab bank; R_ext 13.7 mOhm and L_ext 2.8 uH measured; the thesis used the fitted pair
    L_ext 5.037 uH, R_ext 15.91 mOhm)"""
    C: float = 1.58e-3                 # F
    R_ext: float = 13.7e-3             # Ohm, external resistance: bank + cables, MEASURED (thesis fit: 15.91e-3)
    L_ext: float = 2.8e-6              # H, external inductance: bank + cables, MEASURED (thesis fit: 5.037e-6)
    R_crowbar: float = 50.0            # Ohm
    T0: float = 77.0                   # K
    magnetoresistance: bool = True     # copper resistance rises in the field (Kohler)
    heat_scale: float = 1.0            # factor on the heat capacity of the conductor (1 = copper c_p(T) for the whole wire)
    mr_scale: float = 1.0              # factor on the Kohler magnetoresistance (1 = NIST copper fit; fitted to R_after: see calibrate)
    shell_eddy: bool = True            # eddy currents in the steel shell
    rho_shell: float = 5.0e-7          # Ohm m, 304 at 77 K
    shell_length: Optional[float] = 21e-3   # m (None = winding length)
    L_coil: Optional[float] = None     # H, measured coil inductance instead of the computed one
    R_coil_300: Optional[float] = None # Ohm, measured coil resistance at 300 K instead of the computed one
    R_ref: Optional[float] = None      # Ohm, coil resistance measured at T_ref (reference for R_before / R_after)
    T_ref: float = 77.0                # K
    R_lead: float = 0.0                # Ohm, leads / contacts in the resistance measurements (not heated)
    R_before: Optional[float] = None   # Ohm, measured just before the shot -> start temperature (replaces T0)
    R_after: Optional[float] = None    # Ohm, measured just after the shot -> measured end temperature (comparison)
    R_from_ref: bool = False           # True: the coil resistance of the pulse model is scaled to R_ref at T_ref (minus R_lead)
    skin_effect: bool = False          # current diffusion inside the wires (skin.py); off = uniform current in every wire
    skin_n_sub: int = 6                # filaments across the wire (per direction) of the skin-effect model


def temperature_from_resistance(R, R_ref, T_ref, alpha, R_lead=0.0) -> float:
    """temperature [K] of the coil from its measured resistance R, the resistance R_ref measured at T_ref and the conductor's
    temperature coefficient alpha (R(T) linear, as in the pulse model)"""
    if R_ref is None or R is None:
        raise ValueError("give R and R_ref")
    if R_ref - R_lead <= 0:
        raise ValueError("R_ref must be larger than R_lead")
    f_ref = 1.0 + alpha * (T_ref - T_REF)
    f = (R - R_lead) / (R_ref - R_lead) * f_ref
    return T_REF + (f - 1.0) / alpha


def resistance_at(T, R_ref, T_ref, alpha, R_lead=0.0) -> float:
    """the inverse: measured resistance [Ohm] at the coil temperature T"""
    f_ref = 1.0 + alpha * (T_ref - T_REF)
    return R_lead + (R_ref - R_lead) * (1.0 + alpha * (T - T_REF)) / f_ref


def coil_R293(circ: Circuit, R20_calc: float, alpha: float) -> float:
    """coil resistance at 293 K used by the pulse model: from R_ref (R_from_ref), from R_coil_300, or computed"""
    if circ.R_from_ref and circ.R_ref is not None:
        return (circ.R_ref - circ.R_lead) / (1.0 + alpha * (circ.T_ref - T_REF))
    if circ.R_coil_300:
        return circ.R_coil_300 / (1.0 + alpha * (300.0 - T_REF))
    return R20_calc


def start_temperature(circ: Circuit, alpha: float) -> float:
    """T0 of the pulse: from R_before (if R_before and R_ref are given), else circ.T0"""
    if circ.R_before is not None and circ.R_ref is not None:
        return temperature_from_resistance(circ.R_before, circ.R_ref, circ.T_ref, alpha, circ.R_lead)
    return circ.T0


def end_temperature_measured(circ: Circuit, alpha: float):
    """temperature after the shot from R_after (None if not given)"""
    if circ.R_after is not None and circ.R_ref is not None:
        return temperature_from_resistance(circ.R_after, circ.R_ref, circ.T_ref, alpha, circ.R_lead)
    return None


def with_measured_start(circ: Circuit, alpha: float) -> Circuit:
    """the circuit with T0 set from R_before (unchanged if R_before or R_ref are missing)"""
    from dataclasses import replace
    return replace(circ, T0=start_temperature(circ, alpha))


def shell_rings(lay, t_shell: float, circ: Circuit, nr: int = 3, nz: int = 28):
    """eddy-current model of the shell: (L_s [n x n], M [n] to the whole coil, R_s [n]) of nr x nz filament rings"""
    if t_shell <= 0 or not circ.shell_eddy:
        return None
    length = circ.shell_length or lay.length
    dr, dz = t_shell / nr, length / nz
    rs = lay.r_sleeve + (np.arange(nr) + 0.5) * dr
    zs = (np.arange(nz) + 0.5) * dz - 0.5 * length
    Rs, Zs = (x.ravel() for x in np.meshgrid(rs, zs, indexing="ij"))
    Ls = field.mutual_inductance(Rs[:, None], Rs[None, :], Zs[:, None] - Zs[None, :])
    np.fill_diagonal(Ls, field.self_inductance(Rs, np.sqrt(dr * dz / np.pi)))
    Rc = np.repeat(lay.r_layer, lay.n_turns)
    Zc = np.tile(lay.z, lay.n_layers)
    M = field.mutual_inductance(Rs[:, None], Rc[None, :], Zs[:, None] - Zc[None, :]).sum(axis=1)
    return Ls, M, circ.rho_shell * 2 * np.pi * Rs / (dr * dz)


def kohler_cu(x):
    """copper magnetoresistance rho(B)/rho(0) - 1 for x = B [T] rho_273 / rho(T) (NIST Kohler fit, x ~ 1 ... 3e4)"""
    x = np.asarray(x, float)
    X = np.log10(np.clip(x, 1.0, 3e4))
    mr = 10.0 ** (-2.662 + 0.3168 * X + 0.6229 * X ** 2 - 0.1839 * X ** 3 + 0.01827 * X ** 4)
    return np.where(x >= 1.0, mr, mr * x * x)


def mr_turns(lay):
    """(w_k, b_k): wire-length weight and |B| per ampere [T/A] of every turn"""
    Br, Bz = field.fields_at_loops(lay.r_layer, lay.z)
    w = np.repeat(lay.r_layer[:, None], lay.n_turns, axis=1)
    return (w / w.sum()).ravel(), np.hypot(Br, Bz).ravel()


@dataclass
class PulseResult:
    V0: float
    t: np.ndarray
    I: np.ndarray
    T: np.ndarray
    R: np.ndarray
    I_peak: float
    t_peak: float
    T_peak: float
    T_end: float


def run_pulse(L, R20, alpha, heat_cap, V0, circ: Circuit, shell=None, mr=None) -> PulseResult:
    """L [H] coil inductance, R20 [Ohm] coil resistance at 293 K, alpha [1/K], heat_cap = m c_p(293 K) [J/K], V0 [V]"""
    f_T = lambda T: max(1.0 + alpha * (T - T_REF), 0.02)
    if mr is None:
        R_of = lambda T, I=0.0: R20 * f_T(T)
    else:
        w, b = mr
        f_273 = 1.0 + alpha * (273.15 - T_REF)
        R_of = lambda T, I=0.0: R20 * f_T(T) * float(w @ (1.0 + circ.mr_scale * kohler_cu(b * abs(I) * f_273 / f_T(T))))
    C_of = lambda T: heat_cap * float(np.interp(T, _CP_T, _CP_CU) / 385.0)
    Lt = L + circ.L_ext
    t_osc = np.sqrt(Lt * circ.C)
    t_end = 10.0 * max(t_osc, min(Lt / (R_of(circ.T0) + circ.R_ext), 100 * t_osc))
    if shell is None:
        def rhs(t, y):
            q, I, T = y
            Vc = V0 - q / circ.C
            R = R_of(T, I)
            return [I - max(-Vc, 0.0) / circ.R_crowbar, (Vc - (R + circ.R_ext) * I) / Lt, I * I * R / C_of(T)]
        y0, kw = [0.0, 0.0, circ.T0], dict(rtol=1e-7, atol=[1e-9 * circ.C * max(V0, 1.0), 1e-3, 1e-6])
    else:
        Ls, M, Rs = shell
        Ainv = np.linalg.inv(np.block([[np.array([[Lt]]), M[None, :]], [M[:, None], Ls]]))

        def rhs(t, y):
            q, I, T = y[0], y[1], y[2]
            Vc = V0 - q / circ.C
            R = R_of(T, I)
            di = Ainv @ np.concatenate([[Vc - (R + circ.R_ext) * I], -Rs * y[3:]])
            return np.concatenate([[I - max(-Vc, 0.0) / circ.R_crowbar, di[0], I * I * R / C_of(T)], di[1:]])
        y0, kw = np.r_[0.0, 0.0, circ.T0, np.zeros(len(Rs))], dict(method="LSODA", rtol=1e-7, atol=1e-6)
    ev_zero = lambda t, y: y[1]
    ev_zero.terminal, ev_zero.direction = True, -1
    sol = solve_ivp(rhs, (0, t_end), y0, events=[ev_zero], max_step=t_osc / 200.0, **kw)
    t, I, T = sol.t, sol.y[1], sol.y[2]
    k = int(np.argmax(I))
    return PulseResult(V0=V0, t=t, I=I, T=T, R=np.array([R_of(a, i) for a, i in zip(T, I)]), I_peak=float(I[k]),
                       t_peak=float(t[k]), T_peak=float(T[k]), T_end=float(T[-1]))


def voltage_for_current(I_target, L, R20, alpha, heat_cap, circ: Circuit, shell=None, mr=None) -> float:
    f = lambda V: run_pulse(L, R20, alpha, heat_cap, V, circ, shell, mr).I_peak - I_target
    V1 = 2000.0 * I_target / max(run_pulse(L, R20, alpha, heat_cap, 2000.0, circ, shell, mr).I_peak, 1.0)
    return float(brentq(f, 0.7 * V1, 1.4 * V1, xtol=0.05))
