"""Skin effect: diffusion of the current inside every wire during the pulse (switch Circuit.skin_effect).

Without this module every turn is ONE current ring: the current density is uniform over the wire.  In a 0.6 ms pulse at 77 K the
skin depth of copper (about 0.8 mm) is comparable to the wire radius, so the current is not uniform: it is pushed towards the
side of the wire where the field is lower (skin and proximity effect together).  This changes the resistance and the heating
(hot spots), slightly the inductance and the centre field per ampere, and it moves the Lorentz force inside the wire.

MODEL (filament / PEEC method, the same idea as the shell rings of circuit.py)
    Every turn is divided into n_sub x n_sub filament rings (cells of the bare conductor; cells outside the copper are dropped).
    All filaments of a turn are electrically in parallel (same loop voltage V_t), their currents add up to the coil current I:

        R_k i_k + sum_j M_kj di_j/dt = V_t(k)          every filament k of turn t      (shell rings: V = 0)
        sum_{k in t} i_k = I                           every turn (all turns in series)
        L_ext dI/dt + R_ext I + sum_t V_t = V_C,   V_C = V0 - Q / C,   dQ/dt = I - max(-V_C, 0) / R_crowbar
        m_k c_p(T_k) dT_k/dt = R_k i_k^2               adiabatic heating of every filament (no heat conduction: upper bound
                                                       for the hot spots)
        R_k = rho_293 f(T_k) (1 + MR(B_k)) 2 pi r_k / A_k         B_k = field at the filament (Kohler)

    M_kj: mutual inductance of coaxial rings (field.mutual_inductance), self term of a cell from its equivalent radius.
    The coil is symmetric about the midplane: only the filaments with z > 0 are unknowns, their mirror images are added to M.
    Time integration: BDF2 with a fixed step (first step backward Euler), resistances and crowbar current from the previous step.

RESULT at the current peak: filament currents -> current density in every wire, Lorentz force of every filament (field of all
other filaments and of the shell eddy currents) -> force per turn and its distribution inside the wire (fem.solve), centre field.

    ac_resistance(fil, rho, f)   frequency-domain check: R_ac and L of the coil at the frequency f (used for the verification
                                 against the analytic skin effect of a round wire, examples/run_verification.py)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import field
from .circuit import T_REF, _CP_CU, _CP_T, Circuit, PulseResult, kohler_cu
from .fem import _wire_masks
from .geometry import Design, Layout

MU0 = field.MU0


@dataclass
class Filaments:
    r: np.ndarray            # (n,) radius; coil filaments first (nc), then the shell rings
    z: np.ndarray            # (n,) height (> 0, half model)
    area: np.ndarray         # (n,) cross-section
    a_eq: np.ndarray         # (n,) equivalent radius for the self inductance
    nc: int                  # number of coil filaments
    turn: np.ndarray         # (nc,) index of the (half) turn of every coil filament
    lt: np.ndarray           # (m, 2) layer and turn index (into lay.z) of every half turn
    c: np.ndarray            # (m,) share of the coil current carried by the modelled part of the turn (0.5 for a midplane turn)
    g: np.ndarray            # (m,) how often the turn voltage counts in the coil voltage (2 = turn + its mirror image)
    cell: np.ndarray         # (nc, 2) sub-cell (iy along r, ix along z) of every coil filament inside its wire
    ns_r: int
    ns_z: int
    M: np.ndarray            # (n, n) inductance matrix incl. the mirror images
    Gr: np.ndarray           # (nc, n) B_r at the coil filaments per ampere in filament j (and its mirror image)
    Gz: np.ndarray           # (nc, n) B_z ...
    b0: np.ndarray           # (n,) centre field per ampere

    @property
    def n(self):
        return len(self.r)


def build_filaments(d: Design, lay: Layout, circ: Circuit, n_sub: Optional[int] = None, shell_nr: int = 3, shell_nz: int = 28) -> Filaments:
    n_sub = int(n_sub or circ.skin_n_sub)
    w, h = d.wire_w, d.wire_h                               # bare conductor along z / along r
    if n_sub <= 1:
        ns_r = ns_z = 1
    else:
        ns_z = max(2, 2 * int(round(0.5 * n_sub * w / max(w, h))))        # even: no filament on the midplane of a central turn
        ns_r = max(2, int(round(n_sub * h / max(w, h))))
    dy, dx = h / ns_r, w / ns_z
    y = (np.arange(ns_r) + 0.5) * dy - 0.5 * h              # radial offset from the wire centre
    x = (np.arange(ns_z) + 0.5) * dx - 0.5 * w              # axial offset
    Y, X = np.meshgrid(y, x, indexing="ij")
    if n_sub <= 1:
        frac, yc, xc = np.ones((1, 1)), np.zeros((1, 1)), np.zeros((1, 1))
    else:                                                   # copper share and centroid of every cell from 16 x 16 sample points:
        q = (np.arange(16) + 0.5) / 16 - 0.5                # the area and the second moment of the wire are then right for any n_sub
        YY = Y[:, :, None, None] + q[None, None, :, None] * dy
        XX = X[:, :, None, None] + q[None, None, None, :] * dx
        m_cu = _wire_masks(d, XX, YY)[0]
        frac = m_cu.mean(axis=(2, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            yc = np.where(frac > 0, (YY * m_cu).sum(axis=(2, 3)) / np.maximum(m_cu.sum(axis=(2, 3)), 1), 0.0)
            xc = np.where(frac > 0, (XX * m_cu).sum(axis=(2, 3)) / np.maximum(m_cu.sum(axis=(2, 3)), 1), 0.0)
    in_cu = frac > 0.03
    a_cells = frac * lay.cu_area / frac[in_cu].sum()        # total = conductor cross-section
    tol = 1e-9 * lay.pitch
    r, z, turn, cell, lt, c, g, area, a_eq = [], [], [], [], [], [], [], [], []
    for l in range(lay.n_layers):
        for t, zt in enumerate(lay.z):
            if zt < -tol:
                continue
            central = abs(zt) <= tol
            if central and ns_z == 1:
                raise ValueError("skin effect with one filament per turn needs an even number of turns per layer")
            keep = in_cu & ((X > 0) if central else True)
            iy, ix = np.where(keep)
            r.extend(lay.r_layer[l] + yc[iy, ix]); z.extend(zt + xc[iy, ix])
            turn.extend([len(lt)] * len(iy)); cell.extend(zip(iy, ix))
            area.extend(a_cells[iy, ix])
            a_eq.extend([lay.a_eq] * len(iy) if n_sub <= 1 else 0.2235 * (dy + dx) * np.exp(0.25) * np.sqrt(frac[iy, ix]))
            lt.append((l, t)); c.append(0.5 if central else 1.0); g.append(1.0 if central else 2.0)
    nc = len(r)
    if d.t_shell > 0 and circ.shell_eddy:                   # shell rings (upper half)
        length = circ.shell_length or lay.length
        nzh = max(1, shell_nz // 2)
        dr, dz = d.t_shell / shell_nr, 0.5 * length / nzh
        rs = lay.r_sleeve + (np.arange(shell_nr) + 0.5) * dr
        zs = (np.arange(nzh) + 0.5) * dz
        Rs, Zs = (v.ravel() for v in np.meshgrid(rs, zs, indexing="ij"))
        r.extend(Rs); z.extend(Zs); area.extend([dr * dz] * len(Rs)); a_eq.extend([np.sqrt(dr * dz / np.pi)] * len(Rs))
    r, z, area, a_eq = (np.asarray(v, float) for v in (r, z, area, a_eq))
    M = field.mutual_inductance(r[:, None], r[None, :], z[:, None] + z[None, :])            # mirror images
    Md = field.mutual_inductance(r[:, None], r[None, :], z[:, None] - z[None, :])           # direct
    np.fill_diagonal(Md, field.self_inductance(r, a_eq))
    M = M + Md
    rc, zc = r[:nc, None], z[:nc, None]
    br_d, bz_d = field.loop_field(r[None, :], rc, zc - z[None, :])
    br_m, bz_m = field.loop_field(r[None, :], rc, zc + z[None, :])
    idx = np.arange(nc)
    br_d[idx, idx] = 0.0; bz_d[idx, idx] = 0.0              # own field: self force (field.self_force_ring)
    b0 = 2.0 * MU0 * r ** 2 / (2.0 * (r ** 2 + z ** 2) ** 1.5)
    return Filaments(r=r, z=z, area=area, a_eq=a_eq, nc=nc, turn=np.asarray(turn), lt=np.asarray(lt), c=np.asarray(c),
                     g=np.asarray(g), cell=np.asarray(cell).reshape(-1, 2), ns_r=ns_r, ns_z=ns_z, M=M, Gr=br_d + br_m,
                     Gz=bz_d + bz_m, b0=b0)


@dataclass
class SkinResult:
    fil: Filaments
    i_peak: np.ndarray       # (n,) filament currents at the current peak
    T_peak: np.ndarray       # (nc,) filament temperatures at the peak
    T_end: np.ndarray        # (nc,) at the end of the pulse
    B0: np.ndarray           # centre field over time (filaments + shell)
    R_dc: np.ndarray         # coil resistance over time if the current were uniform (same temperatures)
    kB_peak: float           # centre field per ampere at the peak
    kB_uniform: float        # the same for uniform current and no shell currents
    B_peak: float
    Fr: np.ndarray           # (n_layers, n_turns) force per turn at the peak
    Fz: np.ndarray
    Fr_sub: np.ndarray       # (n_layers, n_turns, ns_r, ns_z) force of every sub-cell (0 outside the copper)
    Fz_sub: np.ndarray
    J_sub: np.ndarray        # (n_layers, n_turns, ns_r, ns_z) current density at the peak [A/m^2] (nan outside the copper)
    T_sub: np.ndarray        # the same: temperature at the end [K]
    E_shell: float           # J, heat deposited in the shell
    ratio_peak: float        # R / R_dc at the peak
    ratio_max: float         # largest R / R_dc during the pulse (I > 30 % of the peak)
    E_coil: float = 0.0      # J, heat deposited in the conductor
    E_dc: float = 0.0        # J, the part int I^2 R_dc dt of the transport current (uniform current, same temperatures)
    P: Optional[np.ndarray] = None   # W, power dissipated in the conductor over time
    J_ratio: float = 1.0     # largest / mean current density at the peak
    E_ext: float = 0.0       # J, heat in the external resistance
    V_end: float = 0.0       # V, bank voltage at the end of the pulse
    E_mag_end: float = 0.0   # J, magnetic energy of the eddy currents left at the end


def _to_turn_grid(fil: Filaments, lay: Layout, v, odd=False, fill=0.0):
    """filament values -> (n_layers, n_turns, ns_r, ns_z), mirror images filled in (odd: sign change for z -> -z)"""
    out = np.full((lay.n_layers, lay.n_turns, fil.ns_r, fil.ns_z), fill, float)
    zi = {round(float(zz) / lay.pitch * 2): k for k, zz in enumerate(lay.z)}
    for k in range(fil.nc):
        l, t = fil.lt[fil.turn[k]]
        iy, ix = fil.cell[k]
        out[l, t, iy, ix] = v[k]
        tm = zi[round(-float(lay.z[t]) / lay.pitch * 2)]
        out[l, tm, iy, fil.ns_z - 1 - ix] = -v[k] if odd else v[k]
    return out


def forces(fil: Filaments, lay: Layout, i):
    """Lorentz force of every coil filament for the filament currents i: (F_r, F_z) [N]"""
    ic = i[:fil.nc]
    Br, Bz = fil.Gr @ i, fil.Gz @ i
    rc = fil.r[:fil.nc]
    Fr = 2.0 * np.pi * rc * ic * Bz + field.self_force_ring(rc, fil.a_eq[:fil.nc], ic)
    Fz = -2.0 * np.pi * rc * ic * Br
    return Fr, Fz


def run_pulse(d: Design, lay: Layout, V0: float, circ: Circuit, R20: float, alpha: float, cp293: float, density: float,
              L_scale: float = 1.0, fil: Optional[Filaments] = None, steps_per_tosc: int = 100):
    """pulse with current diffusion in the wires -> (PulseResult, SkinResult).   R20: coil resistance at 293 K (uniform current),
    L_scale: measured / computed coil inductance (scales the inductance matrix of the coil filaments)"""
    fil = fil or build_filaments(d, lay, circ)
    n, nc, m = fil.n, fil.nc, len(fil.c)
    M = fil.M.copy()
    if L_scale != 1.0:
        M[:nc, :nc] *= L_scale
    # resistance of the filaments per unit of f(T) (1 + MR):  R20 is the 293 K resistance of all turns in series with uniform current
    R_geo = 2.0 * np.pi * fil.r / fil.area
    turn_w = fil.g * fil.c                                           # number of full turns represented by a half turn
    G_turn = np.bincount(fil.turn, weights=1.0 / R_geo[:nc], minlength=m) / fil.c       # conductance of the full turn / rho
    rho293 = R20 / np.sum(turn_w / G_turn)
    R293 = np.r_[rho293 * R_geo[:nc], circ.rho_shell * R_geo[nc:]]
    vol = 2.0 * np.pi * fil.r[:nc] * fil.area[:nc]
    f_T = lambda T: np.maximum(1.0 + alpha * (T - T_REF), 0.02)
    f_273 = 1.0 + alpha * (273.15 - T_REF)
    c_of = lambda T: density * vol * cp293 * np.interp(T, _CP_T, _CP_CU) / 385.0

    Lt_guess = float(np.sum((fil.g * fil.c)[fil.turn] / np.bincount(fil.turn, minlength=m)[fil.turn] * (M[:nc, :nc] @ (
        (fil.c[fil.turn] / np.bincount(fil.turn, minlength=m)[fil.turn]))))) + circ.L_ext
    t_osc = np.sqrt(Lt_guess * circ.C)
    dt = t_osc / steps_per_tosc
    N = n + m + 2
    iI, iQ = n + m, n + m + 1
    A0 = np.zeros((N, N))
    E = np.zeros((m, n)); E[fil.turn, np.arange(nc)] = 1.0
    A0[:n, n:n + m] = -E.T
    A0[n:n + m, :n] = E
    A0[n:n + m, iI] = -fil.c
    A0[iI, n:n + m] = fil.g
    A0[iI, iI] = circ.R_ext
    A0[iI, iQ] = 1.0 / circ.C
    A0[iQ, iI] = -1.0
    diag = np.arange(n)

    x, x_old = np.zeros(N), np.zeros(N)
    T = np.full(nc, circ.T0)
    ts, Is, Tm, B0s, Rdc = [0.0], [0.0], [circ.T0], [0.0], [float(R20 * f_T(circ.T0))]
    best = dict(I=-1.0)
    E_shell, E_coil, E_dc, k, t = 0.0, 0.0, 0.0, 0, 0.0
    Ps = [0.0]
    max_steps = int(40 * steps_per_tosc)
    while k < max_steps:
        a = (1.0 if k == 0 else 1.5) / dt
        hist = x / dt if k == 0 else (2.0 * x - 0.5 * x_old) / dt
        i_prev = x[:n]
        Bk = np.hypot(fil.Gr @ i_prev, fil.Gz @ i_prev)
        fT = f_T(T)
        mr = circ.mr_scale * kohler_cu(Bk * f_273 / fT) if circ.magnetoresistance else 0.0
        R = R293.copy()
        R[:nc] *= fT * (1.0 + mr)
        A = A0.copy()
        A[:n, :n] = a * M
        A[diag, diag] += R
        A[iI, iI] += a * circ.L_ext
        A[iQ, iQ] = a
        b = np.zeros(N)
        b[:n] = M @ hist[:n]
        Vc_prev = V0 - x[iQ] / circ.C
        b[iI] = V0 + circ.L_ext * hist[iI]
        b[iQ] = hist[iQ] - max(-Vc_prev, 0.0) / circ.R_crowbar
        x_new = np.linalg.solve(A, b)
        if k > 0 and x_new[iI] <= 0.0 and x[iI] > 0.0:                # the current returns to zero: end of the pulse
            fr = x[iI] / (x[iI] - x_new[iI])
            x_new = x + fr * (x_new - x)
            dt_last = fr * dt
            i2 = 0.5 * (x[:n] ** 2 + x_new[:n] ** 2)
            T = T + dt_last * R[:nc] * i2[:nc] / c_of(T)
            E_shell += dt_last * float(np.sum(R[nc:] * i2[nc:]))
            t += dt_last
            ts.append(t); Is.append(0.0); Tm.append(float(np.average(T, weights=vol))); B0s.append(float(fil.b0 @ x_new[:n]))
            Rdc.append(Rdc[-1]); Ps.append(Ps[-1])
            E_coil += dt_last * Ps[-1]
            break
        i2 = 0.5 * (x[:n] ** 2 + x_new[:n] ** 2)
        T = T + dt * R[:nc] * i2[:nc] / c_of(T)
        E_shell += dt * float(np.sum(R[nc:] * i2[nc:]))
        x_old, x = x, x_new
        t += dt; k += 1
        I = float(x[iI])
        P = 2.0 * float(np.sum(R[:nc] * x[:nc] ** 2))                   # every filament has a mirror image
        G_t = np.bincount(fil.turn, weights=1.0 / R[:nc], minlength=m) / fil.c
        ts.append(t); Is.append(I); Tm.append(float(np.average(T, weights=vol))); B0s.append(float(fil.b0 @ x[:n]))
        Rdc.append(float(np.sum(turn_w / G_t))); Ps.append(P)
        E_coil += dt * P; E_dc += dt * I * I * Rdc[-1]
        if I > best["I"]:
            best = dict(I=I, i=x[:n].copy(), T=T.copy(), t=t, k=len(ts) - 1)
    ts, Is, Tm, B0s, Rdc, Ps = (np.asarray(v) for v in (ts, Is, Tm, B0s, Rdc, Ps))
    kp = best["k"]
    big = Is > 0.3 * best["I"]                                          # P / I^2 is a resistance only while the transport current dominates
    Rs = np.where(big, Ps / np.where(big, Is, 1.0) ** 2, Rdc)
    pulse = PulseResult(V0=V0, t=ts, I=Is, T=Tm, R=Rs, I_peak=float(best["I"]), t_peak=float(best["t"]), T_peak=float(Tm[kp]),
                        T_end=float(Tm[-1]))
    ip = best["i"]
    Frk, Fzk = forces(fil, lay, ip)
    Fr_sub, Fz_sub = _to_turn_grid(fil, lay, Frk), _to_turn_grid(fil, lay, Fzk, odd=True)
    J = _to_turn_grid(fil, lay, ip[:nc] / fil.area[:nc], fill=np.nan)
    ratio = Rs / Rdc
    on = big
    kB_uni = field.axis_field_per_amp(lay.r_layer, lay.z)
    sk = SkinResult(fil=fil, i_peak=ip, T_peak=best["T"], T_end=T, B0=B0s, R_dc=Rdc, kB_peak=float(B0s[kp] / best["I"]),
                    kB_uniform=kB_uni, B_peak=float(B0s[kp]), Fr=Fr_sub.sum(axis=(2, 3)), Fz=Fz_sub.sum(axis=(2, 3)),
                    Fr_sub=Fr_sub, Fz_sub=Fz_sub, J_sub=J, T_sub=_to_turn_grid(fil, lay, T, fill=np.nan), E_shell=2.0 * E_shell,
                    ratio_peak=float(ratio[kp]), ratio_max=float(ratio[on].max()), E_coil=float(E_coil), E_dc=float(E_dc), P=Ps,
                    E_ext=float(np.sum(0.5 * (Is[1:] ** 2 + Is[:-1] ** 2) * np.diff(ts)) * circ.R_ext), V_end=float(V0 - x[iQ] / circ.C),
                    E_mag_end=float(x_new[:n] @ M @ x_new[:n]),
                    J_ratio=float(np.nanmax(np.abs(J)) / (best["I"] / lay.cu_area)))
    return pulse, sk


def voltage_for_field(B_target: float, V_start: float, run, tol: float = 2e-4, max_iter: int = 6):
    """charging voltage for which the centre field at the current peak is B_target; run(V) -> (PulseResult, SkinResult)"""
    V, res = V_start, None
    for _ in range(max_iter):
        res = run(V)
        err = res[1].B_peak / B_target - 1.0
        if abs(err) < tol:
            break
        V = V / (1.0 + err)                                           # the peak field is almost proportional to V0
    return V, res


def ac_resistance(fil: Filaments, rho: float, f: float, rho_shell: Optional[float] = None):
    """steady state at the frequency f [Hz] with uniform resistivity rho [Ohm m]: (R_ac, L, R_dc) of the whole coil"""
    n, nc, m = fil.n, fil.nc, len(fil.c)
    R_geo = 2.0 * np.pi * fil.r / fil.area
    R = np.r_[rho * R_geo[:nc], (rho_shell or 1.0) * R_geo[nc:]]
    w = 2.0 * np.pi * f
    N = n + m
    A = np.zeros((N, N), complex)
    A[:n, :n] = 1j * w * fil.M
    A[np.arange(n), np.arange(n)] += R
    E = np.zeros((m, n)); E[fil.turn, np.arange(nc)] = 1.0
    A[:n, n:] = -E.T
    A[n:, :n] = E
    b = np.zeros(N, complex); b[n:] = fil.c                           # I = 1 A
    x = np.linalg.solve(A, b)
    Z = np.sum(fil.g * x[n:])
    G_t = np.bincount(fil.turn, weights=1.0 / R[:nc], minlength=m) / fil.c
    return float(Z.real), float(Z.imag / w), float(np.sum(fil.g * fil.c / G_t))
