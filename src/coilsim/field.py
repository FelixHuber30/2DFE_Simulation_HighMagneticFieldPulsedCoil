"""Magnetic field of the coil: every turn is a coaxial current ring (exact elliptic-integral field, Jackson sec. 5.5).

    loop_field           (B_r, B_z) of one ring at any point
    mutual_inductance    M of two coaxial rings;  self_inductance of a ring of round wire (equivalent radius for other shapes)
    total_inductance     L of all turns in series
    axis_field_per_amp   B_z(0, 0) per ampere  ->  current for a target field  I = B0 / (B/I)
    fields_at_loops      field at every ring from all OTHER rings (per ampere)
    loop_forces          Lorentz force per ring: F_r (incl. the self hoop force), F_z
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * np.pi


def loop_field(a, r, z, I=1.0):
    """(B_r, B_z) [T] at (r, z) of a ring of radius a at z = 0 carrying I [A]"""
    a, r, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(r, float), np.asarray(z, float))
    with np.errstate(all="ignore"):
        beta2 = (a + r) ** 2 + z ** 2
        alpha2 = (a - r) ** 2 + z ** 2
        k2 = 4.0 * a * r / beta2
        K, E = ellipk(k2), ellipe(k2)
        pref = MU0 * I / (2.0 * np.pi)
        Bz = pref / np.sqrt(beta2) * (K + (a ** 2 - r ** 2 - z ** 2) / alpha2 * E)
        Br = pref * z / (r * np.sqrt(beta2)) * (-K + (a ** 2 + r ** 2 + z ** 2) / alpha2 * E)
    on_axis = r < 1e-9 * np.maximum(a, 1e-30)
    if np.any(on_axis):
        Bz = np.where(on_axis, MU0 * I * a ** 2 / (2.0 * (a ** 2 + z ** 2) ** 1.5), Bz)
        Br = np.where(on_axis, 0.0, Br)
    return Br, Bz


def mutual_inductance(a, b, d):
    with np.errstate(all="ignore"):
        k2 = 4.0 * a * b / ((a + b) ** 2 + d ** 2)
        k = np.sqrt(k2)
        return MU0 * np.sqrt(a * b) * ((2.0 / k - k) * ellipk(k2) - (2.0 / k) * ellipe(k2))


def self_inductance(R, a_wire):
    """ring of radius R made of round wire of radius a_wire (uniform current)"""
    return MU0 * R * (np.log(8.0 * R / a_wire) - 1.75)


def self_force_ring(R, a_wire, I):
    """outward radial force of a ring on itself = (I^2 / 2) dL/dR"""
    return 0.5 * MU0 * I ** 2 * (np.log(8.0 * R / a_wire) - 0.75)


def _rings(r_layer, z_turns):
    R = np.repeat(np.asarray(r_layer, float), len(z_turns))
    Z = np.tile(np.asarray(z_turns, float), len(r_layer))
    return R, Z


def total_inductance(r_layer, z_turns, a_wire):
    """total inductance [H] of all rings in series"""
    R, Z = _rings(r_layer, z_turns)
    M = mutual_inductance(R[:, None], R[None, :], Z[:, None] - Z[None, :])
    np.fill_diagonal(M, 0.0)
    return float(M.sum() + self_inductance(R, a_wire).sum())


def axis_field_per_amp(r_layer, z_turns):
    a = np.asarray(r_layer, float)[:, None]
    z = np.asarray(z_turns, float)[None, :]
    return float(np.sum(MU0 * a ** 2 / (2.0 * (a ** 2 + z ** 2) ** 1.5)))


def fields_at_loops(r_layer, z_turns):
    """field [T/A] at every ring from all OTHER rings: Br, Bz of shape (n_layers, n_turns)"""
    R, Z = _rings(r_layer, z_turns)
    br, bz = loop_field(R[None, :], R[:, None], Z[:, None] - Z[None, :])     # target i (rows), source j (columns)
    np.fill_diagonal(br, 0.0); np.fill_diagonal(bz, 0.0)
    shape = (len(r_layer), len(z_turns))
    return br.sum(axis=1).reshape(shape), bz.sum(axis=1).reshape(shape)


def field_at_points(r_pts, z_pts, r_layer, z_turns, I, chunk=400):
    r_pts, z_pts = np.asarray(r_pts, float).ravel(), np.asarray(z_pts, float).ravel()
    R, Z = _rings(r_layer, z_turns)
    Br, Bz = np.zeros(r_pts.size), np.zeros(r_pts.size)
    for s in range(0, r_pts.size, chunk):
        sl = slice(s, s + chunk)
        br, bz = loop_field(R[None, :], r_pts[sl, None], z_pts[sl, None] - Z[None, :], I)
        Br[sl], Bz[sl] = br.sum(axis=1), bz.sum(axis=1)
    return Br, Bz


def loop_forces(r_layer, z_turns, a_wire, I):
    """Lorentz force on every ring at current I: Fr (outward), Fz (+z) [N], shape (n_layers, n_turns)"""
    Br1, Bz1 = fields_at_loops(r_layer, z_turns)
    R = np.asarray(r_layer, float)[:, None]
    Fr = 2.0 * np.pi * R * I * (I * Bz1) + self_force_ring(R, a_wire, I)
    Fz = -2.0 * np.pi * R * I * (I * Br1)
    return {"Fr": Fr, "Fz": Fz, "Br": I * Br1, "Bz": I * Bz1}
