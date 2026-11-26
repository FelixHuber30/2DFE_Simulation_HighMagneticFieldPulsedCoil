"""Verification of the three numerical parts against analytic solutions.   python run_verification.py

  1. FE kernel       homogeneous isotropic cylinder under bore pressure  <->  Lame solution (sigma_r, sigma_theta, u_r)
  2. field           centre field of the ring sum  <->  thick solenoid with uniform current density
  3. skin effect     filament model of one round wire  <->  exact Bessel solutions:
                     R_ac / R_dc of a wire carrying an alternating current (skin effect) and the eddy-current loss of a wire in a
                     transverse alternating field (proximity effect)
  4. pulse           energy balance of the skin-effect pulse; the filament solver with ONE filament per turn <-> circuit.run_pulse
Writes results_verification/verification.txt.
"""
import os

import numpy as np
from scipy.special import jv

from coilsim import Design, fem, field, skin
from coilsim import circuit
from coilsim.circuit import Circuit
from coilsim.geometry import build_layout
from coilsim.materials import Material

OUT = "results_verification"
MU0 = 4e-7 * np.pi

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))

    # ---- 1. Lame ------------------------------------------------------------------------------------------------------------------
    log("1. FE kernel: homogeneous isotropic cylinder (E 100 GPa, nu 0.3) of the lab-coil dimensions, bore pressure 100 MPa, free ends")
    iso = Material("iso", E_theta=100e9, nu=0.3, yield_t=1e12)
    d = Design(reinforcement=iso, floss=iso, conductor=iso, shell_mat=iso, insulation=iso)
    lay = build_layout(d)
    zero = np.zeros((lay.n_layers, lay.n_turns))
    a, b, p = lay.r_wi, lay.r_out, 100e6
    for mesh in ("wire", "medium", "fine"):
        fe = fem.solve(d, lay, zero, zero, mesh=mesh, plastic=False, p_bore=p)
        r = fe.r_mid[:, None] * np.ones_like(fe.sig[..., 0])
        A = p * a * a / (b * b - a * a)
        sr, st = A * (1 - b * b / r ** 2), A * (1 + b * b / r ** 2)
        rn = fe.rn[:, None] * np.ones_like(fe.u[..., 0])
        ur = A / iso.E_theta * ((1 - iso.nu) * rn + (1 + iso.nu) * b * b / rn)
        e = lambda num, ana: float(np.max(np.abs(num - ana)) / np.max(np.abs(ana)))
        log(f"   mesh {mesh:6s} ({fe.info['n_elements']} elements): largest error  sigma_r {e(fe.sig[..., 0], sr)*100:.3f} %, "
            f"sigma_theta {e(fe.sig[..., 1], st)*100:.3f} %, u_r {e(fe.u[..., 0], ur)*100:.4f} %, "
            f"|sigma_z| {np.abs(fe.sig[..., 2]).max()/p*100:.3f} % of p   (in % of the largest analytic value)")

    # ---- 2. field -----------------------------------------------------------------------------------------------------------------
    d = Design(); lay = build_layout(d)
    kB = field.axis_field_per_amp(lay.r_layer, lay.z)
    h, r1, r2, N = 0.5 * lay.length, lay.r_w1, lay.r_wo, lay.n_layers * lay.n_turns
    kB_ana = MU0 * N / (2 * (r2 - r1)) * np.log((r2 + np.hypot(r2, h)) / (r1 + np.hypot(r1, h)))
    log(f"\n2. field of the lab coil: ring sum {kB*1e3:.4f} mT/A, thick solenoid with uniform current density (r {r1*1e3:.2f} ... "
        f"{r2*1e3:.2f} mm, length {2*h*1e3:.2f} mm) {kB_ana*1e3:.4f} mT/A, difference {(kB/kB_ana-1)*100:+.2f} %")

    # ---- 3. skin and proximity effect of one round wire ---------------------------------------------------------------------------
    log("\n3. skin-effect model: one round wire (radius 0.625 mm, rho 2.5 nOhm m: copper at 77 K), ring radius 0.2 m (straight-wire limit)")
    rho, aw = 2.5e-9, 0.625e-3
    d1 = Design(n_layers=1, n_turns=2, bore_d=0.4, t_floss=0.2, t_sleeve=0, t_shell=0)
    lay1 = build_layout(d1)
    c1 = Circuit(shell_eddy=False)
    log("   filaments per wire | R_ac/R_dc: model / exact at 0.3, 1, 3, 10 kHz | proximity loss: model / exact at 0.3, 1, 3, 10 kHz")
    for ns in (4, 6, 8, 12):
        fil = skin.build_filaments(d1, lay1, c1, ns)
        sk_, px_ = [], []
        for f in (300.0, 1e3, 3e3, 1e4):
            Rac, _, Rdc = skin.ac_resistance(fil, rho, f)
            k = (1 - 1j) / np.sqrt(rho / (np.pi * f * MU0))
            sk_.append(f"{Rac/Rdc:.4f}/{np.real(k*aw/2*jv(0, k*aw)/jv(1, k*aw)):.4f}")
            n, nc, m, w = fil.n, fil.nc, len(fil.c), 2 * np.pi * f                     # zero net current, uniform field B = 1 T
            Rg = rho * 2 * np.pi * fil.r / fil.area
            A = np.zeros((n + m, n + m), complex); A[:n, :n] = 1j * w * fil.M; A[np.arange(n), np.arange(n)] += Rg
            E = np.zeros((m, n)); E[fil.turn, np.arange(nc)] = 1; A[:n, n:] = -E.T; A[n:, :n] = E
            rhs = np.zeros(n + m, complex); rhs[:n] = -1j * w * np.pi * fil.r ** 2
            x = np.linalg.solve(A, rhs)
            P = float(np.sum(Rg * np.abs(x[:n]) ** 2) / 2)
            exact = np.pi * w / MU0 * aw ** 2 * abs(np.imag(jv(2, k * aw) / jv(0, k * aw))) * 2 * np.pi * 0.2
            px_.append(f"{P/exact:.3f}")
        log(f"   {ns:2d} x {ns:<2d} ({fil.nc//1:3d} cells) | " + "  ".join(sk_) + " | " + "  ".join(px_))
    log("   exact: R_ac/R_dc = Re[(ka/2) J0(ka)/J1(ka)],  P' = (pi w a^2 B^2 / mu0) |Im(J2(ka)/J0(ka))|,  k = (1 - i)/delta")

    # ---- 4. pulse ---------------------------------------------------------------------------------------------------------------------
    cu = d.materials()["conductor"]
    L = field.total_inductance(lay.r_layer, lay.z, lay.a_eq)
    R20 = cu.resistivity * lay.wire_length / lay.cu_area
    c = Circuit()
    p0 = circuit.run_pulse(L, R20, cu.alpha, cu.density * lay.cu_area * lay.wire_length * cu.cp, 1850.0, c,
                           circuit.shell_rings(lay, d.t_shell, c), circuit.mr_turns(lay))
    p1, _ = skin.run_pulse(d, lay, 1850.0, c, R20, cu.alpha, cu.cp, cu.density, fil=skin.build_filaments(d, lay, c, 1))
    log(f"\n4. pulse of the lab coil at 1850 V\n   one filament per turn (no skin effect) vs circuit.run_pulse: peak {p1.I_peak:.1f} vs "
        f"{p0.I_peak:.1f} A ({(p1.I_peak/p0.I_peak-1)*100:+.3f} %), end {p1.t[-1]*1e6:.2f} vs {p0.t[-1]*1e6:.2f} us")
    for ns, st in ((4, 100), (6, 100), (6, 300), (8, 100)):
        cs = Circuit(skin_effect=True, skin_n_sub=ns)
        pp, sk = skin.run_pulse(d, lay, 1850.0, cs, R20, cu.alpha, cu.cp, cu.density, steps_per_tosc=st)
        E0, Ec = 0.5 * cs.C * 1850.0 ** 2, 0.5 * cs.C * sk.V_end ** 2
        tot = sk.E_coil + sk.E_ext + sk.E_shell + Ec + sk.E_mag_end
        log(f"   {ns} x {ns} filaments, {st} steps per sqrt(LC): peak {pp.I_peak:.1f} A at {pp.t_peak*1e6:.1f} us, end {pp.t[-1]*1e6:.2f} us, "
            f"T_end {pp.T_end:.1f} K; energy: conductor {sk.E_coil:.0f} J (eddy currents {sk.E_coil-sk.E_dc:.0f}), external R "
            f"{sk.E_ext:.0f}, shell {sk.E_shell:.0f}, left in the bank {Ec:.0f}, magnetic {sk.E_mag_end:.0f} -> sum {tot:.0f} of {E0:.0f} J")
    open(os.path.join(OUT, "verification.txt"), "w").write("\n".join(lines) + "\n")
