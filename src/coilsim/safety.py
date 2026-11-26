"""Safety factors, element by element:  SF = capacity / demand  (> 1 holds, inf = not loaded there); minimum over the coil.

    axial gap         floss gap elements in the winding:  Y_c(floss) / (-sigma_z)
    radial crushing   interlayer elements:  Y_c(IL) / (-sigma_r)
    radial tension    interlayer elements:  Y_t(IL) / sigma_r
    fibre hoop        X_t / sigma_theta of interlayers, sleeve and liner;  floss and fill in the winding: X_t / (E_1 eps_theta)
    Cu                copper (turn elements):  eps_break / eps_theta (mechanical)
    Cu yield          copper:  eps_y / eps_theta   (yielding, NOT a failure)
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .fem import FEResult
from .geometry import Design

KEYS = ("axial gap", "radial crushing", "radial tension", "fibre hoop", "Cu", "Cu yield")


def _sf(capacity, demand, mask):
    out = np.full(demand.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(demand > 0.0, capacity / np.where(demand > 0.0, demand, 1.0), np.inf)
    out[mask] = np.broadcast_to(v, demand.shape)[mask]
    return out


def sf_fields(d: Design, fe: FEResult) -> Dict[str, np.ndarray]:
    mats = d.materials()
    s_r, s_t, s_z = fe.sig[..., 0], fe.sig[..., 1], fe.sig[..., 2]
    e_t = fe.eps[..., 1]
    e_cu = e_t - fe.info.get("e0_cu", 0.0)
    e_fl = e_t - fe.info.get("e0_floss", 0.0)
    k = np.asarray(fe.kind)[:, None]
    lyr = np.asarray(fe.layer)[:, None]
    turn, gap = (fe.zkind == "turn")[None, :], (fe.zkind == "gap")[None, :]
    full = np.ones_like(gap)
    wind, il, sl = k == "winding", k == "interlayer", k == "sleeve"
    ln = (k == "liner") & (lyr == -1)                                    # composite part of the liner (not its Kapton film)
    fl, il_m, sl_m, cu = mats["floss"], mats["interlayer"], mats["sleeve"], mats["conductor"]
    return {
        "axial gap": _sf(fl.Yc, -s_z, wind & gap),
        "radial crushing": _sf(il_m.Yc, -s_r, il & full),
        "radial tension": _sf(il_m.Yt, s_r, il & full),
        "fibre hoop (floss)": _sf(fl.Xt, fl.E_theta * e_fl, wind & full),
        "fibre hoop (interlayer)": _sf(il_m.Xt, s_t, il & full),
        "fibre hoop (sleeve)": _sf(sl_m.Xt, s_t, sl & full),
        "fibre hoop (liner)": _sf(mats["liner"].Xt, s_t, ln & full),
        "Cu": _sf(cu.elong_break, e_cu, wind & turn),
        "Cu yield": _sf(cu.Sy / cu.E_theta, e_cu, wind & turn),
    }


def safety_factors(d: Design, fe: FEResult) -> Dict[str, float]:
    f = sf_fields(d, fe)
    mn = lambda a: float(np.nanmin(a)) if np.any(np.isfinite(a)) else float("inf")
    out = {k: mn(f[k]) for k in ("axial gap", "radial crushing", "radial tension", "Cu", "Cu yield")}
    out["fibre hoop"] = min(mn(f[k]) for k in f if k.startswith("fibre hoop"))
    return {k: out[k] for k in KEYS}


def per_interlayer(d: Design, fe: FEResult):
    """[(crushing SF, tension SF)] of every interlayer, 0 = between layers 1 and 2"""
    f = sf_fields(d, fe)
    res = []
    for i in range(d.n_layers - 1):
        m = ((np.asarray(fe.kind) == "interlayer") & (np.asarray(fe.layer) == i))[:, None]
        res.append(tuple(float(np.nanmin(np.where(m, f[c], np.inf))) for c in ("radial crushing", "radial tension")))
    return res


def averaged(d: Design, fe: FEResult) -> Dict[str, dict]:
    """besides the minimum (peak) safety factor: for every mode
      part      the part that contains the minimum (one floss gap of one layer, one interlayer, the floss of one layer, the copper of
                one layer),
      sf_mean   capacity / mean demand over that part (area weighted, axisymmetric r dr dz),
      frac      fraction of all elements of this kind (all floss gaps, all interlayers, ...) whose safety factor is below one,
                by volume."""
    f = sf_fields(d, fe)
    mats = d.materials()
    rm, zm = fe.r_mid, fe.z_mid
    dr, dz = np.diff(fe.rn), np.diff(fe.zn)
    w = (rm * dr)[:, None] * dz[None, :]                            # volume weight
    k = np.asarray(fe.kind)
    lyr = np.asarray(fe.layer)
    zk = np.asarray(fe.zkind)
    s_r, s_t, s_z = fe.sig[..., 0], fe.sig[..., 1], fe.sig[..., 2]
    e_t = fe.eps[..., 1]
    fl, il_m, cu = mats["floss"], mats["interlayer"], mats["conductor"]
    out = {}

    def frac(field):
        m = ~np.isnan(field)
        return float(np.sum(w[m & (field < 1.0)]) / np.sum(w[m])) if np.any(m) else 0.0

    def mean_sf(cap, demand, mask):
        dm = float(np.sum(demand[mask] * w[mask]) / np.sum(w[mask]))
        return cap / dm if dm > 0 else float("inf")

    def argmin(field):
        a = np.where(np.isnan(field), np.inf, field)
        return np.unravel_index(int(np.argmin(a)), a.shape)

    # axial gap: the floss-gap band (one gap row of z elements, contiguous) across the width of one layer
    F = f["axial gap"]; i, j = argmin(F)
    jj = j
    while jj > 0 and zk[jj - 1] == "gap":
        jj -= 1
    j1 = j
    while j1 + 1 < len(zk) and zk[j1 + 1] == "gap":
        j1 += 1
    m = np.zeros(F.shape, bool); m[(k == "winding") & (lyr == lyr[i]), jj:j1 + 1] = True
    out["axial gap"] = dict(sf_min=float(F[i, j]), sf_mean=mean_sf(fl.Yc, -s_z, m), frac=frac(F),
                            part=f"floss gap at z = {zm[jj]*1e3:.2f}..{zm[j1]*1e3:.2f} mm, layer {lyr[i]+1}")
    for mode, cap, dem in (("radial crushing", il_m.Yc, -s_r), ("radial tension", il_m.Yt, s_r)):
        F = f[mode]; i, j = argmin(F)
        m = np.zeros(F.shape, bool); m[(k == "interlayer") & (lyr == lyr[i]), :] = True
        out[mode] = dict(sf_min=float(F[i, j]), sf_mean=mean_sf(cap, dem, m), frac=frac(F),
                         part=f"interlayer {lyr[i]+1}|{lyr[i]+2} (whole length)")
    # fibre hoop: the part with the minimum among floss / interlayer / sleeve / liner
    best = min((k_ for k_ in f if k_.startswith("fibre hoop")), key=lambda k_: np.nanmin(np.where(np.isnan(f[k_]), np.inf, f[k_])))
    F = f[best]; i, j = argmin(F)
    if best == "fibre hoop (floss)":
        m = np.zeros(F.shape, bool); m[(k == "winding") & (lyr == lyr[i]), :] = True
        sfm = mean_sf(fl.Xt, fl.E_theta * (e_t - fe.info.get("e0_floss", 0.0)), m); part = f"floss and fill of layer {lyr[i]+1}"
    else:
        m = np.zeros(F.shape, bool); m[(k == k[i]) & (lyr == lyr[i]), :] = True
        mat = mats["interlayer" if k[i] == "interlayer" else ("sleeve" if k[i] == "sleeve" else "liner")]
        sfm = mean_sf(mat.Xt, s_t, m); part = f"{k[i]} {lyr[i]+1}"
    allfib = np.where(np.isnan(f["fibre hoop (floss)"]), f["fibre hoop (interlayer)"], f["fibre hoop (floss)"])
    out["fibre hoop"] = dict(sf_min=float(F[i, j]), sf_mean=sfm, frac=frac(allfib), part=part)
    F = f["Cu"]; i, j = argmin(F)
    m = np.zeros(F.shape, bool); m[(k == "winding") & (lyr == lyr[i]), :] = True; m &= (zk == "turn")[None, :]
    out["Cu"] = dict(sf_min=float(F[i, j]), sf_mean=mean_sf(cu.elong_break, e_t - fe.info.get("e0_cu", 0.0), m), frac=frac(F),
                     part=f"copper of layer {lyr[i]+1}")
    return out
