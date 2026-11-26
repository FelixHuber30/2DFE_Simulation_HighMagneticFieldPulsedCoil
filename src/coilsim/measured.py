"""A measured shot I(t) at a charging voltage V0: load it, heat the copper with it, compare it with the model pulse."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .circuit import T_REF, _CP_CU, _CP_T


@dataclass
class Shot:
    V0: float
    t: np.ndarray
    I: np.ndarray
    name: str = "measured"
    T: Optional[np.ndarray] = None
    R_before: Optional[float] = None   # Ohm, coil resistance measured just before the shot (-> start temperature)
    R_after: Optional[float] = None    # Ohm, just after the shot (-> temperature after the shot)

    @property
    def k_peak(self) -> int:
        return int(np.argmax(self.I))

    @property
    def I_peak(self) -> float:
        return float(self.I[self.k_peak])

    @property
    def t_peak(self) -> float:
        return float(self.t[self.k_peak])

    @property
    def t_end(self) -> float:
        k = self.k_peak + int(np.argmax(self.I[self.k_peak:] <= 0.0))
        if k == self.k_peak:
            return float(self.t[-1])
        return float(self.t[k - 1] + (self.t[k] - self.t[k - 1]) * self.I[k - 1] / (self.I[k - 1] - self.I[k]))


def load_shot(path, V0, col=3, threshold=200.0, t_max=1.2e-3, skiprows=1, delimiter=",", R_before=None, R_after=None):
    data = np.loadtxt(path, delimiter=delimiter, skiprows=skiprows)
    s = shot_from_arrays(data[:, 0], data[:, col - 1], V0, threshold, t_max)
    s.R_before, s.R_after = R_before, R_after
    return s


def load_shot_index(path, col=3, V_max=None, R_after_col="R_after_mOhm", **kw):
    """all shots listed in a CSV with the columns file, V0_V and optionally R_before_mOhm, R_after_mOhm (empty = not measured);
    the shot files are next to the index file.  Rows without V0 are skipped.  R_after_col="R_after_used_mOhm" takes the after-shot
    resistances with the late readings replaced by the trend (column written by examples/run_resistance.py)."""
    import csv
    import os
    folder = os.path.dirname(os.path.abspath(path))
    shots = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        if not (r.get("V0_V") or "").strip():
            continue
        V0 = float(r["V0_V"])
        if V_max is not None and V0 > V_max:
            continue
        num = lambda k: float(r[k]) * 1e-3 if (r.get(k) or "").strip() else None
        s = load_shot(os.path.join(folder, r["file"]), V0, col=col, R_before=num("R_before_mOhm"), R_after=num(R_after_col) if R_after_col in r else num("R_after_mOhm"), **kw)
        s.name = r["file"]
        shots.append(s)
    return shots


def shot_from_arrays(t, I, V0, threshold=200.0, t_max=1.2e-3, name=None):
    """t [s], I [A]: the shot starts where I first exceeds the threshold (t = 0 there), t_max after the start is kept"""
    t, I = np.asarray(t, float), np.asarray(I, float)
    if I.max() <= threshold:
        raise ValueError(f"the current never exceeds the start threshold of {threshold:.0f} A")
    k0 = int(np.argmax(I > threshold))
    t0 = t[k0] - (t[k0] - t[k0 - 1]) * I[k0] / (I[k0] - I[k0 - 1]) if k0 > 0 else t[0]
    keep = (t >= t0) & (t <= t0 + t_max)
    return Shot(V0=V0, t=t[keep] - t0, I=I[keep], name=name or f"measured {V0:.0f} V")


def heating(t, I, R20, alpha, heat_cap, T0=77.0, mr=None, mr_scale=1.0):
    """copper temperature over time for the current I(t) (adiabatic, as the pulse model); mr = (w, b) of circuit.mr_turns: with the
    magnetoresistance of every turn in its own field"""
    from .circuit import kohler_cu
    f_273 = 1.0 + alpha * (273.15 - T_REF)

    def f(T, i):
        fT = max(1.0 + alpha * (T - T_REF), 0.02)
        m = 1.0 if mr is None else float(mr[0] @ (1.0 + mr_scale * kohler_cu(mr[1] * abs(i) * f_273 / fT)))
        return i * i * R20 * fT * m / (heat_cap * float(np.interp(T, _CP_T, _CP_CU) / 385.0))
    T = np.empty(len(t)); T[0] = T0
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        k1 = f(T[k - 1], I[k - 1]); k2 = f(T[k - 1] + k1 * dt, I[k])
        T[k] = T[k - 1] + 0.5 * (k1 + k2) * dt
    return T


def compare(pulse, shot: Shot) -> dict:
    tt = shot.t[(shot.t >= 0) & (shot.t <= min(shot.t_end, pulse.t[-1]))]
    Im, Ip = np.interp(tt, shot.t, shot.I), np.interp(tt, pulse.t, pulse.I)
    out = dict(I_peak_meas=shot.I_peak, I_peak_model=pulse.I_peak, dI_peak=(pulse.I_peak - shot.I_peak) / shot.I_peak,
               t_peak_meas=shot.t_peak, t_peak_model=pulse.t_peak, t_end_meas=shot.t_end, t_end_model=float(pulse.t[-1]),
               rms=float(np.sqrt(np.mean((Ip - Im) ** 2)) / shot.I_peak))
    if shot.T is not None:
        out.update(T_end_meas=float(shot.T[np.searchsorted(shot.t, shot.t_end) - 1]), T_end_model=pulse.T_end)
    return out


def comparison_text(c: dict) -> str:
    s = (f"  measured vs model at the same V0:  peak {c['I_peak_meas']/1e3:.2f} vs {c['I_peak_model']/1e3:.2f} kA "
         f"({c['dI_peak']*100:+.1f} %), peak time {c['t_peak_meas']*1e3:.3f} vs {c['t_peak_model']*1e3:.3f} ms, "
         f"end {c['t_end_meas']*1e3:.3f} vs {c['t_end_model']*1e3:.3f} ms, rms difference {c['rms']*100:.1f} % of the peak")
    if "T_end_meas" in c:
        s += f"\n  copper end temperature: {c['T_end_meas']:.0f} K (measured current) vs {c['T_end_model']:.0f} K (model)"
    return s
