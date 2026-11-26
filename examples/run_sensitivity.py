"""Sensitivity of the lab-coil safety factors at 45 T to the uncertain inputs and to the model options.

    python run_sensitivity.py [mesh]      -> results_sensitivity/sensitivity.txt      (mesh: fine (default) or wire for a quick look)

One input is changed at a time; everything else is the 45 T analysis of the thesis (no rest state).
The transverse strengths Y_t, Y_c and the fibre strength are not varied: a safety factor is proportional to its strength.
"""
import os
import sys
import time
from dataclasses import replace

import numpy as np

import coilsim.materials as M
from coilsim import Design, evaluate
from coilsim.circuit import Circuit
from coilsim.geometry import build_layout
from coilsim import field

OUT = "results_sensitivity"
MESH = sys.argv[1] if len(sys.argv) > 1 else "fine"
MODES = ("axial gap", "radial crushing", "radial tension", "fibre hoop", "Cu")


def zylon(**kw):
    """Zylon / Stycast composite with changed fibre values"""
    f = replace(M.FIBERS["zylon"], **kw)
    eta_t, Yt, Yc, c1, c2 = M._UD["zylon"]
    return lambda vf: M.Composite("Zylon* / Stycast", f, M.MATRICES["stycast1266"], vf=vf, eta_t=eta_t, Yt=Yt, Yc=Yc,
                                  contraction_1=c1, contraction_2=c2)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    base = Design()
    lay = build_layout(base)
    kB = field.axis_field_per_amp(lay.r_layer, lay.z)
    short = replace(base, t_floss=0.05e-3)                               # winding length 13.5 mm instead of 15.7 mm
    kB_s = field.axis_field_per_amp(build_layout(short).r_layer, build_layout(short).z)
    cases = [
        ("baseline (thesis)", base, dict(B=45.0)),
        ("fibre volume fraction 0.60", replace(base, vf=0.60), dict(B=45.0)),
        ("fibre volume fraction 0.50", replace(base, vf=0.50), dict(B=45.0)),
        ("Zylon E_f2 5.4 GPa (x 2), G_f23 2.6", replace(base, reinforcement=zylon(E2=5.4e9, G23=2.6e9)(0.70)), dict(B=45.0)),
        ("Zylon E_f1 270 GPa (room-temp. value)", replace(base, reinforcement=zylon(E1=270e9)(0.70)), dict(B=45.0)),
        ("measured rho77/rho293 = 0.103", replace(base, conductor="cu_nbti_meas"), dict(B=45.0)),
        ("skin effect on", base, dict(B=45.0, circ=Circuit(skin_effect=True))),
        ("von Mises yielding", base, dict(B=45.0, plasticity="mises")),
        ("skin effect + von Mises + measured rho", replace(base, conductor="cu_nbti_meas"),
         dict(B=45.0, circ=Circuit(skin_effect=True), plasticity="mises")),
        ("same current 12.38 kA, winding 13.5 mm (gap 0.05)", short, dict(B=45.0 * kB_s / kB)),
    ]
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log(f"lab coil, mesh {MESH}; safety factors at the current peak")
    log(f"{'case':50s} {'B T':>5s} {'I kA':>6s} {'V':>5s} {'T_end':>5s} | " + " ".join(f"{k[:10]:>10s}" for k in MODES) + " | eps_p %")
    ref = None
    for name, d, kw in cases:
        t = time.time()
        r = evaluate(d, mesh=MESH, **{"plasticity": "hoop", **kw})   # baseline: hoop-only yielding, as in the thesis
        sf = r["sf"]
        ref = ref or sf
        log(f"{name:50s} {r['B']:5.1f} {r['I']/1e3:6.2f} {r['V']:5.0f} {r['T_end']:5.0f} | " + " ".join(f"{sf[k]:10.3f}" for k in MODES)
            + f" | {r['eps_p']*100:5.2f}   ({time.time()-t:.0f} s)")
        log(f"{'':50s} {'':26s} | " + " ".join(f"{(sf[k]/ref[k]-1)*100:+9.0f}%" for k in MODES))
        if r.get("skin") is not None:
            sk = r["skin"]
            log(f"{'':10s}skin: J_max/J_mean {sk.J_ratio:.2f}, B/I at the peak {sk.kB_peak*1e3:.3f} mT/A, hottest turn "
                f"{float(np.nanmax(np.nanmean(sk.T_sub, axis=(2, 3)))):.0f} K, hottest filament {float(np.nanmax(sk.T_sub)):.0f} K, "
                f"conductor heat {sk.E_coil:.0f} J (eddy {sk.E_coil-sk.E_dc:.0f} J), axial force per half "
                f"{-r['forces']['Fz'][:, lay.z > 0].sum()/1e3:.1f} kN (uniform current: {-r['forces']['Fz_uniform'][:, lay.z > 0].sum()/1e3:.1f})")
        open(os.path.join(OUT, f"sensitivity_{MESH}.txt"), "w").write("\n".join(lines) + "\n")
