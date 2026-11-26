"""Axisymmetric (r, z) finite-element model of the coil cross-section: stresses from the Lorentz forces (+ optional prestress).

UNKNOWNS   u_r(r, z), u_z(r, z) on the half model z >= 0 (midplane: u_z = 0).
STRAINS    e_r = du_r/dr,  e_t = u_r/r,  e_z = du_z/dz,  g_rz = du_r/dz + du_z/dr
HOOKE      (e_r, e_t, e_z) - e0 = S (s_r, s_t, s_z),  g_rz = s_rz / G_rz     orthotropic; e0 = eigenstrain of the prestress
SOLUTION   bilinear 4-node elements, 2 x 2 Gauss points, K d = F (sparse LU)
BOUNDARY   bore, outer surface and end face free; everything BONDED; optional end plates (constant force or bolted frame)
LOAD       per-turn ring forces F_r, F_z as body forces on the copper of the turn
DAMAGE     optional progressive damage of the composite parts (damage.py): cracks, crushing, fibre fracture; iterated with the copper
NONLINEAR  yielding copper: multilinear hoop law, secant iteration on the copper share of the hoop stiffness (mechanical strain);
           option plasticity="mises": von Mises (J2) deformation theory with the same uniaxial curve (all directions soften)
MESH       every turn and every floss gap its own band of element rows; the wire (round / square / flat) is RESOLVED inside the
           turn elements from 32 x 32 sample points: hoop parallel, r and z in series (lines in parallel), shear Hill average.
           "fine": 48 per turn / 12 per gap along z, 36 per layer / 4 per interlayer along r; "wire": 12 / 3 / 12 / 4.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import Design, Layout
from .materials import Material
from .prestress import Prestress, np_any

MESHES = {"wire": dict(nz_turn=12, nz_gap=3, nr_layer=12, nr_il=4),
          "medium": dict(nz_turn=24, nz_gap=6, nr_layer=18, nr_il=4),
          "fine": dict(nz_turn=48, nz_gap=12, nr_layer=36, nr_il=4),
          "xfine": dict(nz_turn=72, nz_gap=18, nr_layer=54, nr_il=6)}       # a dict with these four numbers can be passed as mesh, too
NR_SLEEVE, NR_SHELL, SHELL_SKIN, NR_LINER = 10, 10, 20e-6, 4
NU_RZ = 0.35
N_SUB = 32
_GP = np.array([-1.0, 1.0]) / math.sqrt(3.0)


@dataclass
class FEResult:
    rn: np.ndarray
    zn: np.ndarray
    kind: np.ndarray        # (nr,) "liner" | "winding" | "interlayer" | "sleeve" | "shell"
    layer: np.ndarray
    zkind: np.ndarray       # (nz,) "turn" | "gap"
    cells: list
    cu_frac: np.ndarray
    sig: np.ndarray         # (nr, nz, 4) [s_r, s_t, s_z, s_rz] at the element centres
    eps: np.ndarray
    u: np.ndarray           # (nr+1, nz+1, 2)
    eps_p: np.ndarray
    info: Dict[str, float] = field(default_factory=dict)
    e0: Optional[np.ndarray] = None
    state: Optional[dict] = None    # plasticity="history": plastic hoop strain and accumulated plastic strain of the copper
    damage: Optional[dict] = None   # damage=Damage(): crack / crush / fibre flags and crush factors of every element (damage.py)

    @property
    def r_mid(self):
        return 0.5 * (self.rn[1:] + self.rn[:-1])

    @property
    def z_mid(self):
        return 0.5 * (self.zn[1:] + self.zn[:-1])


def material_params(m: Material):
    if m.isotropic:
        return m.E_theta, m.E_theta, m.E_theta, m.nu, m.nu, m.E_theta / (2.0 * (1.0 + m.nu))
    G = m.G_rz if m.G_rz is not None else m.Er / (2.0 * (1.0 + NU_RZ))
    return m.E_theta, m.Er, m.Er, m.nu, NU_RZ, G


def D_matrix(Et, Er, Ez, nu, nu_rz, G, Et_hoop=None):
    Et, Er, Ez, nu, nu_rz, G = np.broadcast_arrays(*(np.asarray(x, float) for x in (Et, Er, Ez, nu, nu_rz, G)))
    S = np.zeros(Et.shape + (3, 3))
    S[..., 0, 0] = 1.0 / Er
    S[..., 1, 1] = 1.0 / (Et if Et_hoop is None else Et_hoop)
    S[..., 2, 2] = 1.0 / Ez
    S[..., 0, 1] = S[..., 1, 0] = -nu / Et
    S[..., 0, 2] = S[..., 2, 0] = -nu_rz / Er
    S[..., 1, 2] = S[..., 2, 1] = -nu / Et
    D = np.zeros(Et.shape + (4, 4))
    D[..., :3, :3] = np.linalg.inv(S)
    D[..., 3, 3] = G
    return D


def _wire_masks(d: Design, X, Y):
    """(in copper, in insulation) at axial / radial offsets X, Y from the wire centre"""
    t = d.t_ins
    if d.wire_shape == "round":
        a = 0.5 * d.wire_d
        rho2 = X * X + Y * Y
        return rho2 <= a * a, (rho2 > a * a) & (rho2 <= (a + t) ** 2)
    if d.wire_shape == "rect":
        a = 0.5 * d.wire_d
        m = np.maximum(np.abs(X), np.abs(Y))
        return m <= a, (m > a) & (m <= a + t)
    h, R = d.wire_h, d.wire_edge_r
    xc = 0.5 * d.wire_w - R
    ax, ay = np.abs(X), np.abs(Y)
    cu = (ay <= 0.5 * h) & (ax <= xc + np.sqrt(np.maximum(R * R - Y * Y, 0.0)))
    outer = (ay <= 0.5 * h + t) & (ax <= xc + np.sqrt(np.maximum((R + t) ** 2 - Y * Y, 0.0)))
    return cu, outer & ~cu


def wire_element_params(d: Design, mats, y0, y1, x0, x1):
    """constants of turn elements [y0, y1] x [x0, x1] (radial / axial offsets from the wire centre)"""
    cu, ins, pot = mats["conductor"], mats["insulation"], mats["potting"]
    t = (np.arange(N_SUB) + 0.5) / N_SUB
    y0, y1, x0, x1 = (np.asarray(v, float)[:, None, None] for v in (y0, y1, x0, x1))
    Y = y0 + (y1 - y0) * t[None, :, None]
    X = x0 + (x1 - x0) * t[None, None, :]
    in_cu, in_ins = _wire_masks(d, X, Y)
    pick = lambda vc, vi, vp: np.where(in_cu, vc, np.where(in_ins, vi, vp))
    g_of = lambda m: m.G_rz if m.G_rz else m.Er / (2.0 * (1.0 + m.nu))
    Et = pick(cu.E_theta, ins.E_theta, pot.E_theta).mean(axis=(1, 2))
    Er = (1.0 / (1.0 / pick(cu.Er, ins.Er, pot.Er)).mean(axis=1)).mean(axis=1)
    Ez = (1.0 / (1.0 / pick(cu.Er, ins.Er, pot.Er)).mean(axis=2)).mean(axis=1)
    G_s = pick(g_of(cu), g_of(ins), g_of(pot))
    G = 0.5 * (G_s.mean(axis=(1, 2)) + 1.0 / (1.0 / G_s).mean(axis=(1, 2)))
    nu = pick(cu.nu, ins.nu, pot.nu).mean(axis=(1, 2))
    Ec_nc = pick(0.0, ins.E_theta * ins.c_t, pot.E_theta * pot.c_t).mean(axis=(1, 2))
    c_r = pick(cu.c_r, ins.c_r, pot.c_r).mean(axis=(1, 2))
    return (Et, Er, Ez, nu, nu, G), in_cu.mean(axis=(1, 2)), (Ec_nc, c_r)


def radial_mesh(d: Design, lay: Layout, mats, nr_layer: int, nr_il: int):
    """node radii and, per element: kind, layer, material (bore -> liner -> layers / interlayers -> sleeve -> shell)"""
    regs = []
    if d.t_liner > 1e-12:
        if d.t_liner_kapton > 1e-12:
            regs.append(("liner", -2, lay.r_wi, lay.r_wi + d.t_liner_kapton, 1, mats["insulation"]))
        regs.append(("liner", -1, lay.r_wi + d.t_liner_kapton, lay.r_w1, NR_LINER, mats["liner"]))
    ils = d.interlayers()
    for l in range(lay.n_layers):
        regs.append(("winding", l, lay.layer_in[l], lay.layer_out[l], nr_layer, None))
        if l < lay.n_layers - 1 and ils[l] > 1e-12:
            regs.append(("interlayer", l, lay.layer_out[l], lay.layer_in[l + 1], nr_il, mats["interlayer"]))
    if d.t_sleeve > 1e-12:
        regs.append(("sleeve", -1, lay.r_wo, lay.r_sleeve, NR_SLEEVE, mats["sleeve"]))
    if d.t_shell > 1e-12:
        t_skin = min(SHELL_SKIN, 0.02 * d.t_shell)
        regs.append(("shell", -1, lay.r_sleeve, lay.r_sleeve + t_skin, 1, mats["shell"]))
        regs.append(("shell", -1, lay.r_sleeve + t_skin, lay.r_out, NR_SHELL, mats["shell"]))
    rn, kind, layer, mat = [regs[0][2]], [], [], []
    for k, l, r0, r1, n, m in regs:
        rn.extend(np.linspace(r0, r1, n + 1)[1:])
        kind += [k] * n; layer += [l] * n; mat += [m] * n
    return np.array(rn), np.array(kind), np.array(layer), mat


def z_mesh(lay: Layout, t_gap: float, nz_turn: int, nz_gap: int):
    """turn and gap bands along z >= 0: half gap (or half turn) at the midplane, turn, gap, ..., last turn, full end gap"""
    dt, tol = lay.d_z, 1e-9 * lay.pitch
    zt = np.sort(lay.z)
    iv = []
    for k, zc in enumerate(zt):
        iv.append(("turn", zc - 0.5 * dt, zc + 0.5 * dt, k))
        iv.append(("gap", zc + 0.5 * dt, (zt[k + 1] - 0.5 * dt) if k < len(zt) - 1 else zc + 0.5 * dt + t_gap, -1))
    zn, zkind, zturn, cells, clip = [0.0], [], [], [], {}
    for kd, z0, z1, t in iv:
        z0c = max(z0, 0.0)
        if z1 - z0c <= tol:
            continue
        n = nz_turn if kd == "turn" else nz_gap
        j0 = len(zn) - 1
        zn.extend(np.linspace(z0c, z1, n + 1)[1:])
        zkind += [kd] * n; zturn += [t] * n
        if kd == "turn":
            cells.append((float(lay.z[np.argsort(lay.z)[t]]), j0, j0 + n, bool(z0 >= -tol)))
            clip[int(np.argsort(lay.z)[t])] = (z1 - z0c) / (z1 - z0)
    zturn = np.array([int(np.argsort(lay.z)[t]) if t >= 0 else -1 for t in zturn])
    return np.array(zn), np.array(zkind), zturn, cells, clip


def _geometry(rn, zn):
    nr, nz = len(rn) - 1, len(zn) - 1
    ra, rb = rn[:-1], rn[1:]
    hr, hz = (rb - ra)[:, None], np.diff(zn)[None, :]
    rr = np.stack([ra, rb, rb, ra], axis=1)
    Bg, Wg, gl = [], [], np.zeros((nr, nz, 4))
    for xi in _GP:
        for et in _GP:
            N = 0.25 * np.array([(1 - xi) * (1 - et), (1 + xi) * (1 - et), (1 + xi) * (1 + et), (1 - xi) * (1 + et)])
            dNxi = 0.25 * np.array([-(1 - et), (1 - et), (1 + et), -(1 + et)])
            dNet = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            r = (rr @ N)[:, None]
            B = np.zeros((nr, nz, 4, 8))
            for a in range(4):
                dNr, dNz = dNxi[a] * 2.0 / hr, dNet[a] * 2.0 / hz
                B[..., 0, 2 * a] = dNr
                B[..., 1, 2 * a] = N[a] / r
                B[..., 2, 2 * a + 1] = dNz
                B[..., 3, 2 * a] = dNz
                B[..., 3, 2 * a + 1] = dNr
            w = r * (hr / 2.0) * (hz / 2.0)
            Bg.append(B); Wg.append(w)
            gl += N[None, None, :] * w[..., None]
    Bc = np.zeros((nr, nz, 4, 8))
    rc = 0.5 * (ra + rb)[:, None]
    for a, (sr, sz) in enumerate(((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))):
        Bc[..., 0, 2 * a] = sr / hr
        Bc[..., 1, 2 * a] = 0.25 / rc
        Bc[..., 2, 2 * a + 1] = sz / hz
        Bc[..., 3, 2 * a] = sz / hz
        Bc[..., 3, 2 * a + 1] = sr / hr
    return np.array(Bg), np.array(Wg), gl, Bc


def solve(d: Design, lay: Layout, Fr: np.ndarray, Fz: np.ndarray, mesh: str = "fine", plastic: bool = True,
          max_iter: int = 60, F_axial: float = 0.0, ps: Optional[Prestress] = None, cold: bool = False,
          frame_state: Optional[dict] = None, sub=None, plasticity: str = "mises", p_bore: float = 0.0,
          state: Optional[dict] = None, damage=None) -> FEResult:
    """sub = (Fr_sub, Fz_sub), each (n_layers, n_turns, ns_r, ns_z): force of every sub-cell of every wire (skin.py); the force
    of a turn is then applied where the current flows instead of uniformly over its copper.
    p_bore: pressure [Pa] on the bore surface.
    damage = damage.Damage(): progressive damage of the fibre-composite parts (damage.py); the damage of a previous load state is
    taken from state["damage"] if given, and the new damage is returned in FEResult.state["damage"] and FEResult.damage.
    plasticity = "history": incremental plasticity of the copper in the hoop direction with isotropic hardening.  state =
    dict(ep, alpha) (plastic hoop strain and accumulated plastic strain of every element, from FEResult.state of the load state
    before; None = virgin copper) is the starting point, so a sequence of load states (assembly, cool-down, shot, rest, shot, ...)
    can be followed with unloading and reverse yielding (history.py).  For one monotonic loading it equals "hoop".
    plasticity = "mises" (default): von Mises (J2) deformation theory, the copper is isotropic with the secant modulus E_s and
    nu_s = 1/2 - (1/2 - nu) E_s / E of its equivalent strain;  "hoop": yielding in the hoop direction only (the tables of the
    thesis);  "history": incremental hoop plasticity with a state carried between load steps (history.py)."""
    if plasticity not in ("hoop", "mises", "history"):
        raise ValueError("plasticity must be 'hoop', 'mises' or 'history'")
    ms = MESHES[mesh] if isinstance(mesh, str) else mesh
    mats = d.materials()
    rn, kind, layer, mat_el = radial_mesh(d, lay, mats, ms["nr_layer"], ms["nr_il"])
    zn, zkind, zturn, cells, clip = z_mesh(lay, d.t_floss, ms["nz_turn"], ms["nz_gap"])
    nr, nz = len(rn) - 1, len(zn) - 1
    h_r, hz, r_mid = np.diff(rn), np.diff(zn), 0.5 * (rn[1:] + rn[:-1])

    # ---- engineering constants of every element ----
    P = np.zeros((6, nr, nz))
    cu_frac = np.zeros((nr, nz))
    hnum, cr_w = np.zeros((nr, nz)), np.zeros((nr, nz))
    jt, jg = np.where(zkind == "turn")[0], np.where(zkind == "gap")[0]
    p_gap = material_params(mats["floss"])
    for i in range(nr):
        if kind[i] != "winding":
            P[:, i, :] = np.array(material_params(mat_el[i]))[:, None]
            continue
        l = layer[i]
        y0, y1 = rn[i] - lay.r_layer[l], rn[i + 1] - lay.r_layer[l]
        zc = lay.z[zturn[jt]]
        pt, fcu, (ec_nc, c_r) = wire_element_params(d, mats, np.full(len(jt), y0), np.full(len(jt), y1), zn[jt] - zc, zn[jt + 1] - zc)
        P[:, i, jt] = np.array(pt)
        cu_frac[i, jt] = fcu
        hnum[i, jt], cr_w[i, jt] = ec_nc, c_r
        P[:, i, jg] = np.array(p_gap)[:, None]

    # ---- eigenstrains of the prestress ----
    ps = ps or Prestress()
    th = (lambda c: -c) if (cold and ps.cooldown) else (lambda c: 0.0 * c)
    cu = mats["conductor"]
    e0 = np.zeros((nr, nz, 4))
    e0_cu, e0_fl = th(cu.c_t), th(mats["floss"].c_t)
    wt = np.zeros((nr, nz), bool)
    ils = d.interlayers()
    for i in range(nr):
        if kind[i] == "winding":
            wt[i, jt] = True
            e0[i, jt, 0] = e0[i, jt, 2] = th(cr_w[i, jt])
            e0[i, jg, 0] = e0[i, jg, 2] = th(mats["floss"].c_r)
            e0[i, jg, 1] = e0_fl
            continue
        m = mat_el[i]
        e0[i, :, 0] = e0[i, :, 2] = th(m.c_r)
        e0[i, :, 1] = th(m.c_t)
        if kind[i] == "interlayer" and np_any(ps.F_interlayer):
            F_il = ps.F_interlayer if isinstance(ps.F_interlayer, (int, float)) else ps.F_interlayer[layer[i]]
            e0[i, :, 1] -= F_il / (ils[layer[i]] * lay.length) / m.E_theta
        if kind[i] == "sleeve" and ps.F_sleeve:
            e0[i, :, 1] -= ps.F_sleeve / (d.t_sleeve * lay.length) / m.E_theta
        if kind[i] == "shell" and ps.shrink_fit:
            e0[i, :, 1] -= ps.shrink_fit / r_mid[i]
    hnum = th(hnum)
    has_e0 = bool(np.any(e0)) or bool(e0_cu)

    # ---- body forces: ring force of a turn spread over the copper of its turn cell ----
    Bg, Wg, gl, Bc = _geometry(rn, zn)
    vol = 2.0 * math.pi * r_mid[:, None] * h_r[:, None] * hz[None, :]
    fr_el, fz_el = np.zeros((nr, nz)), np.zeros((nr, nz))
    for l in range(lay.n_layers):
        e = np.where((kind == "winding") & (layer == l))[0]
        for zc_, j0, j1, _ in cells:
            t = int(np.argmin(np.abs(lay.z - zc_)))
            rows = np.arange(j0, j1)
            w = cu_frac[np.ix_(e, rows)] * vol[np.ix_(e, rows)]
            if sub is None:
                share = w / w.sum() * clip.get(t, 1.0)
                fr_el[np.ix_(e, rows)] = Fr[l, t] * share / vol[np.ix_(e, rows)]
                fz_el[np.ix_(e, rows)] = Fz[l, t] * share / vol[np.ix_(e, rows)]
                continue
            ns_r, ns_z = sub[0].shape[2:]                                # force of every sub-cell of the wire on its own copper
            iy = np.clip(((r_mid[e] - (lay.r_layer[l] - 0.5 * d.wire_h)) / d.wire_h * ns_r).astype(int), 0, ns_r - 1)
            z_el = 0.5 * (zn[rows] + zn[rows + 1])
            ix = np.clip(((z_el - (zc_ - 0.5 * d.wire_w)) / d.wire_w * ns_z).astype(int), 0, ns_z - 1)
            cid = iy[:, None] * ns_z + ix[None, :]
            wsum = np.bincount(cid.ravel(), weights=w.ravel(), minlength=ns_r * ns_z)
            present = np.bincount(cid.ravel(), minlength=ns_r * ns_z) > 0
            for F_sub, f_el, F_turn in ((sub[0][l, t], fr_el, Fr[l, t]), (sub[1][l, t], fz_el, Fz[l, t])):
                Fc = F_sub.ravel() * (F_turn / F_sub.sum() if abs(F_sub.sum()) > 1e-9 * np.abs(F_sub).sum() and abs(F_turn) > 0 else 1.0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    per_w = np.where(wsum > 0, Fc / np.where(wsum > 0, wsum, 1.0), 0.0)
                lost = float(np.sum(Fc[present & (wsum <= 0)]))          # a cell of the mesh without copper: spread over the turn
                f_el[np.ix_(e, rows)] = (per_w[cid] * w + lost * w / w.sum()) / vol[np.ix_(e, rows)]

    # ---- dofs, load vector, symmetry plane ----
    ndof = 2 * (nr + 1) * (nz + 1)
    n0 = np.arange(nr)[:, None] * (nz + 1) + np.arange(nz)[None, :]
    nodes4 = [n0, n0 + (nz + 1), n0 + (nz + 1) + 1, n0 + 1]
    dofs = np.empty((nr, nz, 8), dtype=np.int64)
    for a in range(4):
        dofs[..., 2 * a], dofs[..., 2 * a + 1] = 2 * nodes4[a], 2 * nodes4[a] + 1
    rows_ = np.broadcast_to(dofs[..., :, None], (nr, nz, 8, 8)).ravel()
    cols_ = np.broadcast_to(dofs[..., None, :], (nr, nz, 8, 8)).ravel()
    F = np.zeros(ndof)
    for a in range(4):
        F += np.bincount((2 * nodes4[a]).ravel(), weights=(fr_el * gl[..., a]).ravel(), minlength=ndof)
        F += np.bincount((2 * nodes4[a] + 1).ravel(), weights=(fz_el * gl[..., a]).ravel(), minlength=ndof)
    if p_bore:                                           # pressure on the bore surface (verification, gas pressure in the bore)
        for j in range(nz):
            for node in (j, j + 1):
                F[2 * node] += p_bore * rn[0] * 0.5 * hz[j]
    pressed = np.where(np.isin(kind, ("liner", "winding", "interlayer", "sleeve")))[0]
    p_end = 1.0 / (math.pi * (rn[pressed[-1] + 1] ** 2 - rn[pressed[0]] ** 2))
    F_unit, w_face = np.zeros(ndof), np.zeros(ndof)
    for e in pressed:
        ra, rb = rn[e], rn[e + 1]
        for node, wgt in ((e, (rb - ra) * (2 * ra + rb) / 6.0), (e + 1, (rb - ra) * (ra + 2 * rb) / 6.0)):
            F_unit[2 * (node * (nz + 1) + nz) + 1] -= p_end * wgt
            w_face[2 * (node * (nz + 1) + nz) + 1] += wgt
    w_face /= w_face.sum()
    fixed = 2 * (np.arange(nr + 1) * (nz + 1)) + 1
    keep = np.setdiff1d(np.arange(ndof), fixed)

    def linear_solve(D, e0):
        Ke = np.zeros((nr, nz, 8, 8))
        Fe = np.zeros((nr, nz, 8))
        for B, w in zip(Bg, Wg):
            Ke += np.einsum("ijba,ijbc,ijcd->ijad", B, D, B) * w[..., None, None]
            if has_e0:
                Fe += np.einsum("ijba,ijbc,ijc->ija", B, D, e0) * w[..., None]
        K = sp.coo_matrix((Ke.ravel(), (rows_, cols_)), shape=(ndof, ndof)).tocsr()
        Fm = F + (np.bincount(dofs.ravel(), weights=Fe.ravel(), minlength=ndof) if has_e0 else 0.0)
        lu = spla.splu(K[keep][:, keep].tocsc())
        ua, ub = np.zeros(ndof), np.zeros(ndof)
        ua[keep], ub[keep] = lu.solve(Fm[keep]), lu.solve(F_unit[keep])
        if frame_state is not None:
            fs = frame_state
            Fp = (fs["F0"] + fs["K"] * (2 * (w_face @ ua - fs["u0"]) + fs["dth"])) / (1.0 - 2 * fs["K"] * (w_face @ ub))
            Fp = max(Fp, 0.0)
        else:
            Fp = F_axial
        return ua + Fp * ub, Fp

    # ---- progressive damage of the composites ----
    dmg = None
    if damage is not None:
        from .damage import DamageState
        dmg = DamageState(damage, mats, kind, layer, zkind, (nr, nz), old=(state or {}).get("damage"))
        if not dmg.active:
            dmg = None
    P0 = P

    def dmg_update(D, u):
        """check the composites after a solution; True = the damage changed (iterate again)"""
        if dmg is None:
            return False
        eps_ = np.einsum("ijab,ijb->ija", Bc, u[dofs])
        em_ = eps_ - e0
        return dmg.update(np.einsum("ijab,ijb->ija", D, em_), em_, P0)

    # ---- yielding copper: secant iteration ----
    E_cu = cu.E_theta
    ke, ks, H = (np.asarray(v, float) for v in cu.stress_strain())
    H = float(H)

    def curve(e):
        ae = np.abs(e)
        return np.sign(e) * np.where(ae <= ke[-1], np.interp(ae, ke, ks), ks[-1] + H * (ae - ke[-1]))

    E_sec = np.full((nr, nz), E_cu)
    has_cu = cu_frac > 0
    mises = plastic and plasticity == "mises"
    if mises:
        # element constants of the turn elements for a set of copper secant moduli (copper isotropic: E_s, nu_s), interpolated in
        # log(E_s) during the iteration;  g(sigma) = eps_uniaxial(sigma) - sigma (1 - 2 nu) / (3 E) = equivalent deviatoric strain
        from dataclasses import replace as _rep
        E_min = min(H, E_cu) * 0.999
        lev = np.unique(np.clip(E_cu * np.array([1.0, 0.7, 0.45, 0.3, 0.2, 0.13, 0.08, 0.05, 0.03, 0.018, 0.01, 0.005, 0.002]), E_min, E_cu))
        P_tab = np.zeros((len(lev), 6, nr, nz))
        for q, Es in enumerate(lev):
            mq = dict(mats, conductor=_rep(cu, E_theta=float(Es), nu=0.5 - (0.5 - cu.nu) * float(Es) / E_cu))
            P_tab[q] = P
            for i in range(nr):
                if kind[i] == "winding":
                    l = layer[i]
                    zc = lay.z[zturn[jt]]
                    pt = wire_element_params(d, mq, np.full(len(jt), rn[i] - lay.r_layer[l]), np.full(len(jt), rn[i + 1] - lay.r_layer[l]),
                                             zn[jt] - zc, zn[jt + 1] - zc)[0]
                    P_tab[q][:, i, jt] = np.array(pt)
        loglev = np.log(lev)
        k_vol = (1.0 - 2.0 * cu.nu) / (3.0 * E_cu)
        g_knots = ke - ks * k_vol

        def secant_mises(e_eq):
            s_eq = np.where(e_eq <= g_knots[-1], np.interp(e_eq, g_knots, ks), ks[-1] + (e_eq - g_knots[-1]) / (1.0 / H - k_vol))
            e_u = e_eq + s_eq * k_vol
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(e_u > 1e-12, s_eq / np.where(e_u > 1e-12, e_u, 1.0), E_cu), e_u, s_eq

        def P_of(E_s):
            x = np.log(np.clip(E_s, lev[0], lev[-1]))
            q = np.clip(np.searchsorted(loglev, x) - 1, 0, len(lev) - 2)
            f = (x - loglev[q]) / (loglev[q + 1] - loglev[q])
            ii, jj = np.meshgrid(np.arange(nr), np.arange(nz), indexing="ij")
            return (1 - f)[None] * P_tab[q, :, ii, jj].transpose(2, 0, 1) + f[None] * P_tab[q + 1, :, ii, jj].transpose(2, 0, 1)
    it, converged, F_plate = 0, True, 0.0
    e_u_eq = np.zeros((nr, nz))
    hist = plastic and plasticity == "history"
    new_state = None
    if hist:
        # isotropic hardening: yield stress as a function of the accumulated plastic strain a, from the monotonic curve;
        # return mapping |s_trial| - E dg = s_y(a + dg)  <=>  g(a + dg) = |s_trial| + E a   with g(a) = s_y(a) + E a
        a_k = ke[1:] - ks[1:] / E_cu                        # plastic strain at the yield points
        s_k = ks[1:]
        Hp_last = H * E_cu / (E_cu - H)                     # plastic modulus beyond the last point
        Hp_k = np.r_[np.diff(s_k) / np.maximum(np.diff(a_k), 1e-30), Hp_last]
        g_k = s_k + E_cu * a_k
        ep_old = np.zeros((nr, nz)) if (state or {}).get("ep") is None else state["ep"]
        al_old = np.zeros((nr, nz)) if (state or {}).get("alpha") is None else state["alpha"]

        def law(e_m):
            """hoop stress, tangent modulus and new state of the copper for the mechanical hoop strain e_m"""
            s_tr = E_cu * (e_m - ep_old)
            sy_old = np.where(al_old <= a_k[-1], np.interp(al_old, a_k, s_k), s_k[-1] + Hp_last * (al_old - a_k[-1]))
            rhs_ = np.abs(s_tr) + E_cu * al_old
            a_new = np.where(rhs_ <= g_k[-1], np.interp(rhs_, g_k, a_k), a_k[-1] + (rhs_ - g_k[-1]) / (Hp_last + E_cu))
            yielding = np.abs(s_tr) > sy_old * (1 + 1e-12)
            a_new = np.where(yielding, np.maximum(a_new, al_old), al_old)
            dg = a_new - al_old
            ep_new = ep_old + np.sign(s_tr) * dg
            sig_ = E_cu * (e_m - ep_new)
            Hp = Hp_k[np.clip(np.searchsorted(a_k, a_new, side="right") - 1, 0, len(Hp_k) - 1)]
            Et_ = np.where(yielding, E_cu * Hp / (E_cu + Hp), E_cu)
            return sig_, Et_, ep_new, a_new

        has_e0 = True                                                   # the plastic strain enters as an eigenstrain
        E_t, e_star = np.full((nr, nz), E_cu), ep_old.copy()           # elastic predictor from the old state
        s_scale = max(float(ks[1]), 1e6)
        Et_raw, stiff = E_t, np.zeros((nr, nz), bool)
        for it in range(1, max_iter + 41 + (damage.max_iter if dmg is not None else 0)):
            Pd = dmg.apply(P) if dmg is not None else P
            Et_h = Pd[0] - cu_frac * (E_cu - E_t)
            D = D_matrix(*Pd, Et_hoop=Et_h)
            e0[..., 1] = np.where(wt, (hnum + cu_frac * E_t * (e0_cu + e_star)) / Et_h, e0[..., 1])
            u, F_plate = linear_solve(D, e0)
            e_m = np.einsum("ijb,ijb->ij", Bc[..., 1, :], u[dofs]) - e0_cu
            sig_c, Et_new, ep_new, al_new = law(e_m)
            err = float(np.max(np.abs(sig_c - E_t * (e_m - e_star))[has_cu])) / s_scale
            d_changed = dmg_update(D, u)
            if err <= 1e-4 and not d_changed:
                break
            if it > 8:                                                  # elements that keep switching between two branches of the
                flip = Et_new != Et_raw                                 # multilinear law: use the stiffer tangent (safe side,
                stiff = stiff | flip                                    # converges monotonically)
                Et_raw = Et_new
                Et_new = np.where(stiff, np.maximum(Et_new, E_t), Et_new)
            else:
                Et_raw = Et_new
            E_t, e_star = Et_new, e_m - sig_c / Et_new
        else:
            converged = False
        E_sec = np.where(has_cu, E_t, E_cu)
        new_state = dict(ep=np.where(has_cu, ep_new, 0.0), alpha=np.where(has_cu, al_new, 0.0))
    n_extra = damage.max_iter if dmg is not None else 0
    for it in range(1, ((max_iter + n_extra) if plastic and not hist else (0 if hist else 1 + n_extra)) + 1):
        if mises:
            Pm = P_of(E_sec)
            if dmg is not None:
                Pm = dmg.apply(Pm)
            Et_h = Pm[0]
            D = D_matrix(*Pm)
        else:
            Pd = dmg.apply(P) if dmg is not None else P
            Et_h = Pd[0] - cu_frac * (E_cu - E_sec)
            D = D_matrix(*Pd, Et_hoop=Et_h if plastic else None)
        e0[..., 1] = np.where(wt, (hnum + cu_frac * E_sec * e0_cu) / Et_h, e0[..., 1])
        u, F_plate = linear_solve(D, e0)
        d_changed = dmg_update(D, u)
        if not plastic:
            if not d_changed:
                break
            continue
        if mises:
            em = np.einsum("ijab,ijb->ija", Bc, u[dofs]) - e0
            mean = em[..., :3].mean(axis=-1, keepdims=True)
            dev = em[..., :3] - mean
            e_eq = np.sqrt(2.0 / 3.0 * (np.sum(dev ** 2, axis=-1) + 0.5 * em[..., 3] ** 2))
            E_new, e_u_eq, _ = secant_mises(e_eq)
            E_new = np.where(has_cu, E_new, E_cu)
        else:
            e_t = np.einsum("ijb,ijb->ij", Bc[..., 1, :], u[dofs]) - e0_cu
            with np.errstate(divide="ignore", invalid="ignore"):
                E_new = np.where(has_cu & (np.abs(e_t) > 1e-12), curve(e_t) / np.where(np.abs(e_t) > 1e-12, e_t, 1.0), E_cu)
        E_new = np.clip(E_new, min(H, E_cu) * 0.999, E_cu)
        if np.max(np.abs(E_new - E_sec)) / E_cu <= (1e-5 if dmg is None else 2e-4) and not d_changed:
            break
        E_sec = 0.5 * (E_sec + E_new) if it > 20 else E_new
    else:
        converged = converged if hist else False

    eps = np.einsum("ijab,ijb->ija", Bc, u[dofs])
    sig = np.einsum("ijab,ijb->ija", D, eps - e0)
    e_cu = eps[..., 1] - e0_cu
    eps_p = np.where(has_cu, np.sign(e_cu) * np.maximum(np.abs(e_cu) - np.abs(curve(e_cu)) / E_cu, 0.0), 0.0)
    if mises:                                                            # equivalent plastic strain
        eps_p = np.where(has_cu, np.maximum(e_u_eq - curve(e_u_eq) / E_cu, 0.0), 0.0)
    if hist:
        eps_p = new_state["ep"]
    dmg_out = None
    if dmg is not None:
        dmg.converged = bool(converged and not d_changed)
        if d_changed:
            converged = False
        dmg_out = dict(dmg.as_state(), iterations=dmg.iterations, converged=dmg.converged, label=damage.label())
        new_state = dict(new_state or {}, damage=dmg.as_state())
    return FEResult(rn=rn, zn=zn, kind=kind, layer=layer, zkind=zkind, cells=cells, cu_frac=cu_frac, sig=sig, eps=eps,
                    u=u.reshape(nr + 1, nz + 1, 2), eps_p=eps_p, e0=e0 if (has_e0 or hist) else None, state=new_state, damage=dmg_out,
                    info={"iterations": it, "converged": converged, "F_plate": float(F_plate), "u_end": float(w_face @ u),
                          "e0_cu": float(e0_cu), "e0_floss": float(e0_fl), "plasticity": plasticity if plastic else "elastic",
                          "n_elements": int(nr * nz), "n_dof": int(len(keep)), "E_sec_min": float(E_sec[has_cu].min())})
