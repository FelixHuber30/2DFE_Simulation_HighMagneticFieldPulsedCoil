"""Plots of one evaluated design (model.evaluate).  The half model (z >= 0) is mirrored to -z.

    plot_pulse        I(t) with B on the right axis, copper T(t) and R(t)                    -> <prefix>_pulse.png
    plot_field        |B| map with field lines, B_z on the axis                              -> _field.png
    plot_forces       Lorentz force per turn                                                 -> _forces.png
    plot_z, plot_r    sigma_z, sigma_r, sigma_theta along z (per layer) / along r (per turn): middle band + mean -> _z_*.png, _r_*.png
    plot_interlayers  every interlayer along z (sigma_r, sigma_z, sigma_theta, tau_rz)       -> _interlayers_z.png
    plot_gaps         every floss gap along r                                                -> _gaps_r.png
    plot_displacement u_r, u_z maps                                                          -> _displacement.png
    plot_damage       progressive damage: failed composite elements and the closure of the floss gaps -> _damage.png
    plot_skin         skin effect: current density and temperature in every wire, eddy-current power -> _skin.png
    plot_all          all of the above
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


COMP = ((2, "axial", r"axial $\sigma_z$"), (0, "radial", r"radial $\sigma_r$"), (1, "hoop", r"hoop $\sigma_\theta$"))
COMP4 = ((0, r"$\sigma_r$"), (2, r"$\sigma_z$"), (1, r"$\sigma_\theta$"), (3, r"$\tau_{rz}$"))
C_MID, C_MEAN = "#104281", "#e07b00"
SHOW_TITLE = False          # True: write the design / operating point above every plot (off: it is in the text of the thesis)


def _sup(fig, text, **kw):
    if SHOW_TITLE:
        fig.suptitle(text, **kw)


def _title(r):
    v = f", {r['V']:.0f} V" if "V" in r else ""
    ps = r.get("prestress")
    pre = ps.label() if ps is not None else "no prestress"
    state = r.get("state", f"mechanics at the pulse peak: I = {r['I']/1e3:.2f} kA, B = {r['B']:.1f} T{v}")
    return f"{r['design'].label()}\n{pre}; bonded, yielding Cu; {state}"


def _wires(ax, lay, zmax):
    for zt in lay.z:
        ax.axvspan((zt - lay.d_z / 2) * 1e3, (zt + lay.d_z / 2) * 1e3, color="0.93", lw=0, zorder=0)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_xlim(-zmax, zmax)


def _regions(ax, fe):
    col = {"liner": "#e3ecf6", "winding": "0.93", "interlayer": "#f6d6d5", "sleeve": "#fbeaea", "shell": "#e6e6e6"}
    for i, k in enumerate(fe.kind):
        ax.axvspan(fe.rn[i] * 1e3, fe.rn[i + 1] * 1e3, color=col[k], lw=0, zorder=0)
    ax.axhline(0, color="0.7", lw=0.6)


def _full(v, odd=False):
    return np.concatenate([(-v if odd else v)[::-1], v])


def plot_z(r, prefix):
    fe, lay = r["fe"], r["layout"]
    sig = fe.sig / 1e6
    rc, w_r = fe.r_mid, fe.r_mid * np.diff(fe.rn)
    zb = np.concatenate([-fe.zn[::-1], fe.zn[1:]]) * 1e3
    for j, fn, lbl in COMP:
        fig, axs = plt.subplots(lay.n_layers, 1, figsize=(7.5, 1.45 * lay.n_layers + 1.2), sharex=True, layout="constrained", squeeze=False)
        for l in range(lay.n_layers):
            ax = axs[l, 0]
            _wires(ax, lay, fe.zn[-1] * 1e3)
            ix = np.where((fe.kind == "winding") & (fe.layer == l))[0]
            kc = ix[np.argmin(np.abs(rc[ix] - lay.r_layer[l]))]
            mean = (sig[ix, :, j] * w_r[ix, None]).sum(0) / w_r[ix].sum()
            ax.stairs(_full(sig[kc, :, j]), zb, color=C_MID, lw=1.3, baseline=None, label="middle band (wire-centre line)")
            ax.stairs(_full(mean), zb, color=C_MEAN, lw=1.5, baseline=None, label="mean over the layer width")
            ax.set_ylabel(f"L{l+1}\n(MPa)", fontsize=9)
        axs[0, 0].set_title(lbl + " (MPa)", fontsize=10)
        axs[-1, 0].set_xlabel("z (mm)")
        fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)
        _sup(fig, _title(r) + "\ngrey = wire, white = floss gap", fontsize=8)
        fig.savefig(f"{prefix}_z_{fn}.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_r(r, prefix):
    fe = r["fe"]
    sig = fe.sig / 1e6
    zc, hz = fe.z_mid, np.diff(fe.zn)
    for j, fn, lbl in COMP:
        n = len(fe.cells)
        fig, axs = plt.subplots(n, 1, figsize=(8, 1.7 * n + 1.3), sharex=True, layout="constrained", squeeze=False)
        for k, (z_t, j0, j1, _) in enumerate(fe.cells):
            ax = axs[k, 0]
            _regions(ax, fe)
            jj = int(np.argmin(np.abs(zc - max(z_t, 0.0))))
            mean = (sig[:, j0:j1, j] * hz[j0:j1]).sum(1) / hz[j0:j1].sum()
            ax.stairs(sig[:, jj, j], fe.rn * 1e3, color=C_MID, lw=1.3, baseline=None, label="wire-centre line")
            ax.stairs(mean, fe.rn * 1e3, color=C_MEAN, lw=1.4, baseline=None, label="mean over the height of this wire")
            ax.text(0.99, 0.94, f"turn {k+1}: z = ±{z_t*1e3:.2f} mm", transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
            ax.set_ylabel("MPa", fontsize=9)
            ax.set_xlim(fe.rn[0] * 1e3, fe.rn[-1] * 1e3)
        axs[0, 0].set_title(lbl + " along r at the wire-centre heights", fontsize=10)
        axs[-1, 0].set_xlabel("r (mm)")
        fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)
        _sup(fig, _title(r) + "\nshaded: liner (blue), layers (grey), interlayers (red), sleeve (light red), shell (grey)", fontsize=8)
        fig.savefig(f"{prefix}_r_{fn}.png", dpi=170, facecolor="white"); plt.close(fig)


def _filaments(r, n=10):
    """sub-filaments over the copper of every turn (smooth field inside the winding): radii, heights, current share.
    n even: no filament on the wire-centre lines, so profiles along these lines stay finite"""
    from .fem import _wire_masks
    d, lay = r["design"], r["layout"]
    g = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(g * lay.d_z, g * lay.d_tot)
    cu, _ = _wire_masks(d, X, Y)
    dx, dy = X[cu], Y[cu]
    R = (np.repeat(lay.r_layer, lay.n_turns)[:, None] + dy[None, :]).ravel()
    Z = (np.tile(lay.z, lay.n_layers)[:, None] + dx[None, :]).ravel()
    return R, Z, 1.0 / cu.sum()


def _field_grid(r, nr=110, nz=150):
    from .field import loop_field
    lay, I = r["layout"], r["I"]
    zg = np.linspace(-1.3 * lay.length, 1.3 * lay.length, nz)
    rg = np.linspace(0.0, 1.35 * lay.r_out, nr)
    Z, R = np.meshgrid(zg, rg)
    Rf, Zf, w = _filaments(r, 10)
    Br, Bz = np.zeros(R.size), np.zeros(R.size)
    rp, zp = R.ravel(), Z.ravel()
    for s0 in range(0, rp.size, 300):
        sl = slice(s0, s0 + 300)
        br, bz = loop_field(Rf[None, :], rp[sl, None], zp[sl, None] - Zf[None, :], I * w)
        Br[sl], Bz[sl] = np.nansum(br, axis=1), np.nansum(bz, axis=1)
    return zg, rg, Br.reshape(R.shape), Bz.reshape(R.shape)


def _coil_outline(ax, lay, color="k"):
    for l in range(lay.n_layers):
        ax.add_patch(Rectangle((-lay.length / 2 * 1e3, lay.layer_in[l] * 1e3), lay.length * 1e3, lay.d_tot * 1e3, fill=False,
                               ec=color, lw=0.5, alpha=0.6))
    for rr in (lay.r_sleeve, lay.r_out):
        ax.plot([-lay.length / 2 * 1e3, lay.length / 2 * 1e3], [rr * 1e3] * 2, color=color, lw=0.5, alpha=0.6)


def plot_field(r, prefix):
    """B_r, B_z and |B| maps side by side (current spread over the copper of every turn); red = high, blue = low"""
    lay = r["layout"]
    zg, rg, Br, Bz = _field_grid(r, nr=90, nz=130)
    Bm = np.hypot(Br, Bz)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained", sharey=True)
    lim_r = np.abs(Br).max()
    for a, data, lbl, kw in ((ax[0], Br, "$B_r$ (T)", dict(cmap="coolwarm", vmin=-lim_r, vmax=lim_r)),
                             (ax[1], Bz, "$B_z$ (T)", dict(cmap="coolwarm", vmin=Bz.min(), vmax=Bz.max())),
                             (ax[2], Bm, "$|B|$ (T)", dict(cmap="coolwarm", vmin=0, vmax=Bm.max()))):
        m = a.pcolormesh(zg * 1e3, rg * 1e3, data, shading="gouraud", **kw)
        fig.colorbar(m, ax=a, label=lbl, shrink=0.9)
        _coil_outline(a, lay)
        a.set_xlabel("z (mm)"); a.set_title(lbl, fontsize=11); a.set_aspect("equal")
    ax[0].set_ylabel("r (mm)")
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_field.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_field_profiles(r, prefix):
    """B_z along r (midplane) and along z (axis, bore, inner layer); B_r along z (bore, inner layer) and along r (end of winding)"""
    from .field import loop_field
    lay, I = r["layout"], r["I"]
    Rf, Zf, w = _filaments(r, 16)
    def B_at(rp, zp):
        rp, zp = np.broadcast_arrays(np.asarray(rp, float), np.asarray(zp, float))
        br, bz = loop_field(Rf[None, :], rp.ravel()[:, None], zp.ravel()[:, None] - Zf[None, :], I * w)
        return np.nansum(br, axis=1), np.nansum(bz, axis=1)
    rr = np.linspace(0, lay.r_out * 1.3, 400)
    zz = np.linspace(-1.5 * lay.length, 1.5 * lay.length, 400)
    r_bore, r_l1 = lay.r_wi, lay.r_layer[0]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    a = ax[0, 0]
    a.plot(rr * 1e3, B_at(rr, 0.0)[1], color="#c0392b", lw=1.8)
    for l in range(lay.n_layers):
        a.axvspan(lay.layer_in[l] * 1e3, lay.layer_out[l] * 1e3, color="0.92", lw=0)
    a.axvline(r_bore * 1e3, color="0.5", ls=":", lw=1); a.text(r_bore * 1e3, a.get_ylim()[1] * 0.95, " bore", fontsize=8, color="0.4")
    a.set_xlabel("r (mm)"); a.set_ylabel("$B_z$ (T)"); a.set_title("$B_z$ along $r$ in the midplane ($z = 0$); grey: layers", fontsize=10)
    a = ax[0, 1]
    for rp, lbl, c in ((0.0, "axis, $r = 0$", "#c0392b"), (r_bore, f"bore surface, $r$ = {r_bore*1e3:.2f} mm", "#e07b00"),
                       (r_l1, f"layer 1 (wire centre), $r$ = {r_l1*1e3:.2f} mm", "#104281")):
        a.plot(zz * 1e3, B_at(rp, zz)[1], color=c, lw=1.6, label=lbl)
    a.axvspan(-lay.length / 2 * 1e3, lay.length / 2 * 1e3, color="0.93", lw=0)
    a.set_xlabel("z (mm)"); a.set_ylabel("$B_z$ (T)"); a.set_title("$B_z$ along $z$; grey: winding length", fontsize=10); a.legend(fontsize=8)
    a = ax[1, 0]
    for rp, lbl, c in ((r_bore, f"bore surface, $r$ = {r_bore*1e3:.2f} mm", "#e07b00"),
                       (r_l1, f"layer 1 (wire centre), $r$ = {r_l1*1e3:.2f} mm", "#104281"),
                       (lay.r_layer[-1], f"outer layer, $r$ = {lay.r_layer[-1]*1e3:.2f} mm", "0.4")):
        a.plot(zz * 1e3, B_at(rp, zz)[0], color=c, lw=1.6, label=lbl)
    a.axvspan(-lay.length / 2 * 1e3, lay.length / 2 * 1e3, color="0.93", lw=0); a.axhline(0, color="0.6", lw=0.6)
    a.set_xlabel("z (mm)"); a.set_ylabel("$B_r$ (T)")
    a.set_title("$B_r$ along $z$ (zero in the midplane by symmetry)", fontsize=10); a.legend(fontsize=8)
    a = ax[1, 1]
    for zp, lbl, c in ((lay.length / 2 - lay.pitch / 2, "outermost turn ($z$ = %.2f mm)" % ((lay.length / 2 - lay.pitch / 2) * 1e3), "#104281"),
                       (lay.length / 2, "end of the winding ($z$ = %.2f mm)" % (lay.length / 2 * 1e3), "#e07b00"),
                       (0.0, "midplane ($z$ = 0)", "0.5")):
        a.plot(rr * 1e3, B_at(rr, zp)[0], color=c, lw=1.6, label=lbl)
    for l in range(lay.n_layers):
        a.axvspan(lay.layer_in[l] * 1e3, lay.layer_out[l] * 1e3, color="0.92", lw=0)
    a.axhline(0, color="0.6", lw=0.6)
    a.set_xlabel("r (mm)"); a.set_ylabel("$B_r$ (T)"); a.set_title("$B_r$ along $r$; grey: layers", fontsize=10); a.legend(fontsize=8)
    for a in ax.ravel():
        a.grid(alpha=0.3)
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_field_profiles.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_forces(r, prefix):
    """Lorentz force per turn along z, one line per layer"""
    lay, fo = r["layout"], r["forces"]
    z = lay.z * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    cols = plt.cm.viridis(np.linspace(0, 0.9, lay.n_layers))
    for l in range(lay.n_layers):
        ax[0].plot(z, fo["Fr"][l] / 1e3, "o-", ms=3.5, color=cols[l], label=f"layer {l+1}")
        ax[1].plot(z, fo["Fz"][l] / 1e3, "o-", ms=3.5, color=cols[l], label=f"layer {l+1}")
    ax[0].set_ylabel("radial force per turn $F_r$ (kN), + = outward")
    ax[1].set_ylabel("axial force per turn $F_z$ (kN), + = towards +z")
    for a in ax:
        a.set_xlabel("z of the turn (mm)"); a.grid(alpha=0.3); a.axhline(0, color="0.6", lw=0.6)
    ax[0].legend(fontsize=8, ncol=2)
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_forces.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_interlayers(r, prefix):
    fe, lay = r["fe"], r["layout"]
    sig = fe.sig / 1e6
    w_r = fe.r_mid * np.diff(fe.rn)
    zb = np.concatenate([-fe.zn[::-1], fe.zn[1:]]) * 1e3
    il_ids = [i for i in range(lay.n_layers - 1) if np.any((fe.kind == "interlayer") & (fe.layer == i))]
    nil = len(il_ids)
    if nil == 0:
        return
    fig, axs = plt.subplots(nil, 4, figsize=(15, 1.7 * nil + 1.3), sharex=True, layout="constrained", squeeze=False)
    for row, i in enumerate(il_ids):
        ix = np.where((fe.kind == "interlayer") & (fe.layer == i))[0]
        km = ix[len(ix) // 2]
        for c, (j, lbl) in enumerate(COMP4):
            ax = axs[row, c]
            _wires(ax, lay, fe.zn[-1] * 1e3)
            mean = (sig[ix, :, j] * w_r[ix, None]).sum(0) / w_r[ix].sum()
            ax.stairs(_full(sig[km, :, j], j == 3), zb, color=C_MID, lw=1.2, baseline=None, label="mid-thickness")
            ax.stairs(_full(mean, j == 3), zb, color=C_MEAN, lw=1.2, ls="--", baseline=None, label="mean over the thickness")
            if row == 0:
                ax.set_title(lbl + " (MPa)", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"IL {i+1}|{i+2}\n(MPa)", fontsize=9)
    for ax in axs[-1]:
        ax.set_xlabel("z (mm)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)
    _sup(fig, _title(r) + "\ninterlayers along z; grey = height of a wire, white = height of a floss gap", fontsize=8)
    fig.savefig(f"{prefix}_interlayers_z.png", dpi=160, facecolor="white"); plt.close(fig)


def plot_gaps(r, prefix):
    fe, lay = r["fe"], r["layout"]
    sig = fe.sig / 1e6
    hz = np.diff(fe.zn)
    gap = fe.zkind == "gap"
    bands, j = [], 0
    while j < len(gap):
        if gap[j]:
            k = j
            while k < len(gap) and gap[k]:
                k += 1
            bands.append((j, k)); j = k
        else:
            j += 1
    n = len(bands)
    fig, axs = plt.subplots(n, 4, figsize=(15, 1.6 * n + 1.3), sharex=True, layout="constrained", squeeze=False)
    for g, (j0, j1) in enumerate(bands):
        jm = (j0 + j1 - 1) // 2
        z0, z1 = fe.zn[j0] * 1e3, fe.zn[j1] * 1e3
        name = ("midplane gap (half)" if j0 == 0 else "end gap" if g == n - 1 else f"gap {g+1}") + f", z = {z0:.2f}..{z1:.2f} mm"
        for c, (jc, lbl) in enumerate(COMP4):
            ax = axs[g, c]
            _regions(ax, fe)
            mean = (sig[:, j0:j1, jc] * hz[j0:j1]).sum(1) / hz[j0:j1].sum()
            ax.stairs(sig[:, jm, jc], fe.rn * 1e3, color=C_MID, lw=1.2, baseline=None, label="middle of the gap")
            ax.stairs(mean, fe.rn * 1e3, color=C_MEAN, lw=1.2, ls="--", baseline=None, label="mean over the gap height")
            ax.set_xlim(fe.rn[0] * 1e3, lay.r_out * 1e3)
            if g == 0:
                ax.set_title(lbl + " (MPa)", fontsize=10)
            if c == 0:
                ax.set_ylabel("MPa", fontsize=9)
                ax.text(0.02, 0.92, name, transform=ax.transAxes, fontsize=7.5, va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    for ax in axs[-1]:
        ax.set_xlabel("r (mm)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)
    _sup(fig, _title(r) + "\ngaps along r; shaded: liner, layers (grey = floss here), interlayers (red), sleeve, shell", fontsize=8)
    fig.savefig(f"{prefix}_gaps_r.png", dpi=160, facecolor="white"); plt.close(fig)


def plot_displacement(r, prefix):
    fe = r["fe"]
    u = fe.u * 1e6
    Z = np.concatenate([-fe.zn[::-1], fe.zn[1:]]) * 1e3
    R = fe.rn * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for a, (k, lbl, cmap) in zip(ax, ((0, r"radial displacement $u_r$ ($\mu$m)", "viridis"),
                                     (1, r"axial displacement $u_z$ ($\mu$m)", "RdBu_r"))):
        v = u[..., k]
        full = np.concatenate([(-v if k == 1 else v)[:, ::-1], v[:, 1:]], axis=1)
        lim = np.abs(full).max()
        m = a.pcolormesh(Z, R, full, shading="gouraud", cmap=cmap, **({"vmin": -lim, "vmax": lim} if k == 1 else {}))
        fig.colorbar(m, ax=a, label=lbl)
        for kk in ("sleeve", "shell"):
            if np.any(fe.kind == kk):
                a.axhline(fe.rn[np.where(fe.kind == kk)[0][0]] * 1e3, color="w", lw=0.6, ls="--")
        a.set_xlabel("z (mm)"); a.set_ylabel("r (mm)"); a.set_title(lbl, fontsize=10)
    _sup(fig, _title(r) + "\ndashed: inner radius of the sleeve and of the shell", fontsize=8)
    fig.savefig(f"{prefix}_displacement.png", dpi=170, facecolor="white"); plt.close(fig)


def _u_interp(fe):
    from scipy.interpolate import RegularGridInterpolator
    return [RegularGridInterpolator((fe.rn, fe.zn), fe.u[..., k], bounds_error=False, fill_value=None) for k in (0, 1)]


def plot_deformation(r, prefix, scale=None):
    """the coil before the pulse (left) and at the current peak (right, displacement exaggerated)"""
    fe, lay, d = r["fe"], r["layout"], r["design"]
    ur, uz = _u_interp(fe)
    umax = np.abs(fe.u).max()
    scale = scale or max(1, round(0.06 * lay.length / umax / 5) * 5)

    def shape(rp, zp, k):
        rp, zp = np.asarray(rp, float), np.asarray(zp, float)
        if k == 0:
            return rp, zp
        s = np.sign(zp); s[s == 0] = 1
        pts = np.column_stack([rp, np.abs(zp)])
        return rp + scale * ur(pts), zp + s * scale * uz(pts)

    t = np.linspace(0, 2 * np.pi, 80)
    zline = np.linspace(-fe.zn[-1], fe.zn[-1], 300)
    rline = np.linspace(lay.r_wi, lay.r_out, 150)
    bounds = sorted(set(np.round([lay.r_wi, lay.r_w1, lay.r_wo, lay.r_sleeve, lay.r_out] + list(lay.layer_in) + list(lay.layer_out), 9)))
    fills = [(lay.r_wo, lay.r_sleeve, "#f6cfcf"), (lay.r_sleeve, lay.r_out, "#c9ccd2")]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), layout="constrained", sharey=True)
    for k, a in enumerate(ax):
        # sleeve and shell as filled bands, winding region light
        for r0, r1, c in [(lay.r_w1, lay.r_wo, "#f1e3bf")] + fills:
            rr0, zz0 = shape(np.full_like(zline, r0), zline, k)
            rr1, zz1 = shape(np.full_like(zline, r1), zline, k)
            a.fill(np.concatenate([zz0, zz1[::-1]]) * 1e3, np.concatenate([rr0, rr1[::-1]]) * 1e3, color=c, lw=0)
        for rb in bounds:
            rr, zz = shape(np.full_like(zline, rb), zline, k)
            a.plot(zz * 1e3, rr * 1e3, color="0.35", lw=0.6)
        for zb in (-fe.zn[-1], fe.zn[-1]):
            rr, zz = shape(rline, np.full_like(rline, zb), k)
            a.plot(zz * 1e3, rr * 1e3, color="0.35", lw=0.6)
        for l in range(lay.n_layers):
            for zc in lay.z:
                if d.wire_shape == "round":
                    rp, zp = lay.r_layer[l] + 0.5 * d.wire_d * np.sin(t), zc + 0.5 * d.wire_d * np.cos(t)
                elif d.wire_shape == "flat":                            # flat long sides, short sides arcs of radius R
                    R, hh = d.wire_edge_r, 0.5 * d.wire_h
                    xc, ph = 0.5 * d.wire_w - R, np.arcsin(hh / R)
                    a1 = np.linspace(-ph, ph, 30)
                    zp = zc + np.concatenate([xc + R * np.cos(a1), -(xc + R * np.cos(a1[::-1]))])
                    rp = lay.r_layer[l] + np.concatenate([R * np.sin(a1), R * np.sin(a1[::-1])])
                    zp, rp = np.append(zp, zp[0]), np.append(rp, rp[0])
                else:
                    hw, hh = 0.5 * d.wire_w, 0.5 * d.wire_h
                    rp = lay.r_layer[l] + np.array([-hh, -hh, hh, hh, -hh]); zp = zc + np.array([-hw, hw, hw, -hw, -hw])
                rr, zz = shape(rp, zp, k)
                a.fill(zz * 1e3, rr * 1e3, color="#d9893a", lw=0.5, ec="#8a4b10")
        a.plot([-fe.zn[-1] * 1e3 * 1.05, fe.zn[-1] * 1e3 * 1.05], [0, 0], color="k", lw=0.8, ls="-.")
        a.set_aspect("equal"); a.set_xlabel("z (mm)")
        a.set_title("before the pulse" if k == 0 else f"at the current peak (displacement x {scale:.0f}, max {umax*1e6:.0f} $\\mu$m)",
                    fontsize=11)
    ax[0].set_ylabel("r (mm)"); ax[0].set_ylim(-0.3, lay.r_out * 1.06e3)
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_deformation.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_displacement_lines(r, prefix):
    """u_r and u_z along z on the wire-centre line of the first and of the last layer"""
    fe, lay = r["fe"], r["layout"]
    ur, uz = _u_interp(fe)
    zz = np.linspace(-fe.zn[-1], fe.zn[-1], 400)
    s = np.sign(zz)
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained", sharex=True)
    for col, (l, name) in enumerate(((0, "first (innermost) layer"), (lay.n_layers - 1, "last (outermost) layer"))):
        pts = np.column_stack([np.full_like(zz, lay.r_layer[l]), np.abs(zz)])
        for row, (f, lbl, sgn) in enumerate(((ur, "$u_r$ ($\\mu$m)", 1.0), (uz, "$u_z$ ($\\mu$m)", s))):
            a = ax[row, col]
            _wires(a, lay, fe.zn[-1] * 1e3)
            a.plot(zz * 1e3, sgn * f(pts) * 1e6, color=C_MID if row == 0 else "#c0392b", lw=1.6)
            a.set_ylabel(lbl); a.grid(alpha=0.3)
            a.set_title(f"{lbl.split(' ')[0]} along $z$, {name} ($r$ = {lay.r_layer[l]*1e3:.2f} mm)", fontsize=10)
    for a in ax[-1]:
        a.set_xlabel("z (mm)")
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_displacement_lines.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_sf_map(r, prefix):
    """where each failure mode is critical: safety-factor maps of the four transverse / fibre modes (red: < 1)"""
    from matplotlib.colors import LogNorm
    from .safety import sf_fields
    fe, d = r["fe"], r["design"]
    f = sf_fields(d, fe)
    fh = np.fmin.reduce([np.where(np.isnan(f[k]), np.inf, f[k]) for k in f if k.startswith("fibre hoop")])
    fh = np.where(np.isinf(fh), np.nan, fh)
    maps = (("axial gap", f["axial gap"]), ("radial crushing", f["radial crushing"]), ("radial tension", f["radial tension"]),
            ("fibre hoop", fh))
    Z = np.concatenate([-fe.zn[::-1], fe.zn[1:]]) * 1e3
    fig, ax = plt.subplots(2, 2, figsize=(14, 8), layout="constrained", sharex=True, sharey=True)
    for a, (name, v) in zip(ax.ravel(), maps):
        v = np.where(np.isfinite(v), v, np.nan)
        full = np.concatenate([v[:, ::-1], v], axis=1)
        m = a.pcolormesh(Z, fe.rn * 1e3, np.clip(full, 0.1, 10), cmap="RdYlGn", norm=LogNorm(0.1, 10), shading="flat")
        fig.colorbar(m, ax=a, label="safety factor (log)")
        a.set_title(f"{name}: minimum {np.nanmin(v):.2f} (white: not loaded in this mode)", fontsize=10)
    for a in ax[-1]:
        a.set_xlabel("z (mm)")
    for a in ax[:, 0]:
        a.set_ylabel("r (mm)")
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_sf_map.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_plastic(r, prefix):
    """plastic hoop strain of the copper and hoop strain of the coil"""
    fe = r["fe"]
    Z = np.concatenate([-fe.zn[::-1], fe.zn[1:]]) * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained", sharey=True)
    for a, v, lbl, cmap in ((ax[0], fe.eps_p * 100, "plastic hoop strain of the copper (%)", "magma_r"),
                            (ax[1], fe.eps[..., 1] * 100, "hoop strain $\\varepsilon_\\theta = u_r/r$ (%)", "coolwarm")):
        full = np.concatenate([v[:, ::-1], v], axis=1)
        m = a.pcolormesh(Z, fe.rn * 1e3, full, cmap=cmap, shading="flat")
        fig.colorbar(m, ax=a, label=lbl)
        a.set_xlabel("z (mm)"); a.set_title(lbl, fontsize=10)
    ax[0].set_ylabel("r (mm)")
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_strain.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_pulse(r, prefix, measured=None):
    p, c = r["pulse"], r["circuit"]
    t = p.t * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained")
    a = ax[0]
    a.plot(t, p.I / 1e3, color=C_MID, lw=1.8, label="model")
    t_last = t[-1]
    if measured is not None:
        a.plot(measured.t * 1e3, measured.I / 1e3, color="0.25", lw=1.2, ls="--",
               label=f"{measured.name}: peak {measured.I_peak/1e3:.2f} kA at {measured.t_peak*1e3:.3f} ms")
        t_last = max(t_last, measured.t_end * 1e3)
    a.plot(p.t_peak * 1e3, p.I_peak / 1e3, "o", color=C_MEAN, ms=6, zorder=5)
    kB = r.get("kB_peak", r["kB"])                                    # with the skin effect: field per ampere at the peak
    a.annotate(f"peak {p.I_peak/1e3:.2f} kA = {kB*p.I_peak:.1f} T\nat {p.t_peak*1e3:.3f} ms",
               (p.t_peak * 1e3, p.I_peak / 1e3), xytext=(18, -52), textcoords="offset points", fontsize=8.5)
    a.set_xlabel("t (ms)"); a.set_ylabel("coil current I (kA)"); a.grid(alpha=0.3); a.set_ylim(bottom=0); a.set_xlim(0, t_last * 1.03)
    sec = a.secondary_yaxis("right", functions=(lambda i: i * 1e3 * r["kB"], lambda b: b / (1e3 * r["kB"])))
    sec.set_ylabel("centre field B (T)")
    a.set_title(f"current and field, V = {p.V0:.0f} V", fontsize=10)
    if measured is not None:
        a.legend(fontsize=7.5, frameon=False, loc="lower center")
    b = ax[1]
    b.plot(t, p.T, color="#c0392b", lw=1.8)
    b.plot(p.t_peak * 1e3, p.T_peak, "o", color=C_MEAN, ms=6)
    sk = r.get("skin")
    if sk is not None:
        b.axhline(float(np.nanmax(np.nanmean(sk.T_sub, axis=(2, 3)))), color="#c0392b", lw=0.8, ls=":")
        b.annotate("hottest turn at the end", (t[0], float(np.nanmax(np.nanmean(sk.T_sub, axis=(2, 3))))), xytext=(4, 3),
                   textcoords="offset points", fontsize=7.5, color="#c0392b")
    b.set_xlabel("t (ms)"); b.set_ylabel("copper temperature T (K)", color="#c0392b"); b.grid(alpha=0.3); b.set_xlim(0, t_last * 1.03)
    b2 = b.twinx()
    b2.plot(t, p.R * 1e3, color="0.35", lw=1.3, ls="--")
    b2.set_ylabel("coil resistance R (m$\\Omega$), dashed", color="0.35")
    b.set_title(f"adiabatic heating: {c.T0:.0f} K -> {p.T_peak:.0f} K at the peak -> {p.T_end:.0f} K at the end", fontsize=10)
    _sup(fig, _title(r) + f"\ncircuit: C {c.C*1e6:.0f} uF, R_ext {c.R_ext*1e3:.1f} mOhm, L_ext {c.L_ext*1e6:.2f} uH, L_coil "
                 f"{r['L']*1e6:.2f} uH, R_coil(293 K) {r['R20']*1e3:.1f} mOhm", fontsize=8)
    fig.savefig(f"{prefix}_pulse.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_skin(r, prefix):
    """skin effect: current density at the current peak and temperature at the end of the pulse in every wire (sub-cells),
    and the power dissipated in the conductor over time                                           -> <prefix>_skin.png"""
    sk, lay, d, p = r["skin"], r["layout"], r["design"], r["pulse"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    J0 = p.I_peak / lay.cu_area
    dy, dx = d.wire_h / sk.fil.ns_r, d.wire_w / sk.fil.ns_z
    for a, V, lbl, cmap, vmin, vmax in ((ax[0], sk.J_sub / J0, "current density at the peak / mean", "RdBu_r", None, None),
                                         (ax[1], sk.T_sub, "temperature at the end (K), adiabatic per filament", "inferno", None, None)):
        lo, hi = np.nanmin(V), np.nanmax(V)
        if cmap == "RdBu_r":
            w = max(hi - 1.0, 1.0 - lo, 1e-6); lo, hi = 1.0 - w, 1.0 + w
        m = None
        for l in range(lay.n_layers):
            for t in range(lay.n_turns):
                ze = (lay.z[t] - 0.5 * d.wire_w + np.arange(sk.fil.ns_z + 1) * dx) * 1e3
                re = (lay.r_layer[l] - 0.5 * d.wire_h + np.arange(sk.fil.ns_r + 1) * dy) * 1e3
                m = a.pcolormesh(ze, re, V[l, t], cmap=cmap, vmin=lo, vmax=hi, shading="flat")
        fig.colorbar(m, ax=a, label=lbl)
        a.set_aspect("equal"); a.set_xlabel("z (mm)"); a.set_ylabel("r (mm)"); a.set_title(lbl, fontsize=10)
    a = ax[2]
    t = p.t * 1e3
    a.plot(t, sk.P / 1e6, color="#c0392b", lw=1.8, label="dissipated in the conductor")
    a.plot(t, p.I ** 2 * sk.R_dc / 1e6, color="0.35", lw=1.3, ls="--", label="$I^2 R_{dc}$ (uniform current)")
    a.set_xlabel("t (ms)"); a.set_ylabel("power (MW)"); a.grid(alpha=0.3); a.legend(fontsize=8, frameon=False)
    a.set_title(f"conductor heat {sk.E_coil:.0f} J, eddy currents {max(sk.E_coil - sk.E_dc, 0):.0f} J", fontsize=10)
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_skin.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_damage(r, prefix):
    """progressive damage: map of the failed elements (r, z) and the closure of every floss gap      -> <prefix>_damage.png"""
    from .damage import gap_closure
    fe, lay, d = r["fe"], r["layout"], r["design"]
    ds = fe.damage
    code = np.zeros(fe.sig.shape[:2])
    for v, key in ((1, "crack_r"), (2, "crack_z"), (3, "crushed_r"), (4, "crushed_z"), (5, "fibre")):
        code = np.where(ds[key], v, code)
    names = ["intact", "radial crack", "axial crack", "crushed radially", "crushed axially", "fibres broken"]
    cols = ["#f2f2f2", "#d62728", "#ff9896", "#1f77b4", "#6baed6", "#2ca02c"]
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap, norm = ListedColormap(cols), BoundaryNorm(np.arange(-0.5, 6.5), 6)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained", gridspec_kw=dict(width_ratios=[1.15, 1]))
    a = ax[0]
    Z = np.concatenate([-fe.zn[::-1], fe.zn[1:]]) * 1e3
    full = np.concatenate([code[:, ::-1], code], axis=1)
    a.pcolormesh(Z, fe.rn * 1e3, full, cmap=cmap, norm=norm, shading="flat")
    for rl in lay.r_layer * 1e3:
        for zt in lay.z * 1e3:
            if d.wire_shape == "round":
                a.add_patch(plt.Circle((zt, rl), d.wire_d * 5e2, fill=False, ec="#7a4310", lw=0.5))
    a.set_aspect("equal"); a.set_xlabel("z (mm)"); a.set_ylabel("r (mm)")
    a.set_ylim(fe.rn[0] * 1e3, lay.r_sleeve * 1e3 + 0.3)
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols[1:], names[1:])], fontsize=8, frameon=False, loc="upper center",
             bbox_to_anchor=(0.5, -0.12), ncol=5)
    a.set_title("failed composite elements (crushed axially has priority over cracks in the colours)", fontsize=10)
    b = ax[1]
    gc = gap_closure(d, lay, fe)
    jg = np.where(fe.zkind == "gap")[0]
    groups = np.split(jg, np.where(np.diff(jg) > 1)[0] + 1)
    zg = np.array([0.0 if abs(fe.zn[g[0]]) < 1e-12 else 0.5 * (fe.zn[g[0]] + fe.zn[g[-1] + 1]) for g in groups])
    for l in range(lay.n_layers):
        b.plot(zg * 1e3, gc[l] / d.t_floss * 100, "o-", ms=4, lw=1.4, label=f"layer {l+1}", color=plt.cm.viridis(l / max(lay.n_layers - 1, 1)))
    if r.get("damage") is not None:
        b.axhline(r["damage"].crush_lock * 100, color="0.4", lw=0.8, ls="--")
        b.annotate("compacted (lock strain)", (0, r["damage"].crush_lock * 100), xytext=(3, 3), textcoords="offset points", fontsize=8)
    b.set_xlabel("z of the gap centre (mm), 0 = midplane"); b.set_ylabel("closure of the gap at the wire-centre line (% of the gap)")
    b.grid(alpha=0.3); b.legend(fontsize=8, frameon=False)
    b.set_title(f"floss gaps: closure at the peak (gap {d.t_floss*1e3:.3f} mm)", fontsize=10)
    _sup(fig, _title(r), fontsize=8)
    fig.savefig(f"{prefix}_damage.png", dpi=170, facecolor="white"); plt.close(fig)


def plot_all(r, prefix):
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    fs = [plot_field, plot_field_profiles, plot_forces, plot_z, plot_r, plot_interlayers, plot_gaps, plot_displacement,
          plot_deformation, plot_displacement_lines]          # plot_sf_map, plot_plastic: still available, not called
    if "pulse" in r:
        fs.insert(0, plot_pulse)
    if r.get("skin") is not None:
        fs.insert(1, plot_skin)
    if r["fe"].damage is not None:
        fs.insert(0, plot_damage)
    for f in fs:
        f(r, prefix)
