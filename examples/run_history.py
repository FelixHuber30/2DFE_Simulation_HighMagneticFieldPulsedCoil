"""Back-calculation from the shot series: which strengths are consistent with a coil that survived every shot up to
the last good one and failed in the next?

    python run_history.py [mesh]          mesh: medium (default), fine (slow) or wire (quick look)

All shots of measurements/shots.csv are applied one after the other with their MEASURED peak currents; the plastic deformation
of the copper is carried from shot to shot (coilsim.history).  The failed shot is loaded with I_FAIL, the current at which its
trace left the expected curve.  For every scenario the script lists
  * the safety factors at every shot,
  * the axial stress of every floss gap of the inner layers at the last good shot and at the failure,
  * the strengths that the observations require: a mode that did NOT fail needs a strength above its largest stress of the
    series; the mode that failed (assumed: axial crushing of the floss gaps next to the midplane) has its strength between the
    stress at the last good shot and the stress at the failure.
Writes results_history/history_<mesh>.txt.
"""
import csv
import os
import sys
import time

import numpy as np

from coilsim import Design, fem, safety
from coilsim.circuit import Circuit
from coilsim.geometry import build_layout
from coilsim.history import force_pattern, gap_table, run_history
from coilsim.prestress import Frame, Prestress

# =================================================== SETTINGS ===================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
SHOT_INDEX = os.path.join(HERE, "measurements", "shots.csv")
V_FAILED = 1900.0
I_FAIL = 12590.0                    # A: the 1900 V trace follows 1.0247 x the 1850 V trace up to 248 us (12.59 kA), then departs
MESH = sys.argv[1] if len(sys.argv) > 1 else "medium"
DESIGN = Design()                   # lab coil
SKIN = Circuit(skin_effect=True, skin_n_sub=6, L_coil=21e-6, shell_eddy=False)   # measured circuit with the skin effect
FRAME = Frame(plate_contraction=0.00642, blocks_t=10e-3)                           # G-10CR at 77 K (NIST), 8 + 2 mm epoxy
SCENARIOS = [                       # (name, rest state, circuit for the force pattern (None = uniform current))
    ("A  all effects: cool-down, bolt preload 68.5 kN (10 Nm, mu 0.14), skin effect, history",
     Prestress(cooldown=True, F_axial=68.5e3, frame=FRAME), SKIN),
    ("B  as A, bolt preload 50 kN (mu 0.20)", Prestress(cooldown=True, F_axial=50.0e3, frame=FRAME), SKIN),
    ("C  as A, no bolt preload (cool-down only)", Prestress(cooldown=True), SKIN),
    ("D  no rest state, uniform current, history (assumptions of the thesis + history)", Prestress(), None),
]
OUT = "results_history"
# ==================================================================================================================================
MODES = (("axial gap", "floss", "Yc", 1e6, "MPa", "axial compression of the floss gaps"),
         ("radial crushing", "interlayer", "Yc", 1e6, "MPa", "radial compression of the interlayers"),
         ("radial tension", "interlayer", "Yt", 1e6, "MPa", "radial tension of the interlayers"),
         ("fibre hoop", "interlayer", "Xt", 1e9, "GPa", "fibre strength of the composite (hoop)"),
         ("Cu", "conductor", "elong_break", 1e-2, "%", "strain at break of the conductor"))


def demand(sf, cap):
    return cap / sf if np.isfinite(sf) and sf > 0 else 0.0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = [r for r in csv.DictReader(open(SHOT_INDEX)) if r["V0_V"]]
    V = np.array([float(r["V0_V"]) for r in rows])
    I = np.array([float(r["I_peak_A"]) for r in rows])
    I[V >= V_FAILED] = I_FAIL
    mats = DESIGN.materials()
    cap = {m: getattr(mats[part], attr) for m, part, attr, *_ in MODES}
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    save = lambda: open(os.path.join(OUT, f"history_{MESH}.txt"), "w").write("\n".join(lines) + "\n")
    log(f"{DESIGN.label()}\nmesh {MESH}; {len(I)} shots, last good shot {V[V < V_FAILED][-1]:.0f} V / {I[V < V_FAILED][-1]/1e3:.2f} kA, "
        f"failure at {I_FAIL/1e3:.2f} kA in the {V_FAILED:.0f} V shot")
    log("strengths of the database: " + ", ".join(f"{m} {cap[m]/sc:.4g} {u}" for m, _, _, sc, u, _ in MODES))
    for name, ps, circ in SCENARIOS:
        t = time.time()
        log("\n" + "=" * 130 + f"\nSCENARIO {name}")
        rec = run_history(DESIGN, I, mesh=MESH, ps=ps, circ=circ, log=None)
        r0 = rec[0]["rest0"]
        log(f"before the first shot: plate force {r0['F_plate']/1e3:.1f} kN, SF " + ", ".join(f"{k} {v:.3f}" for k, v in r0["sf"].items() if k != "Cu yield"))
        log(f"{'V0':>5s} {'I kA':>6s} | {'axial gap':>9s} {'crushing':>8s} {'tension':>7s} {'fib.hoop':>8s} {'Cu':>6s} | {'plate kN':>8s} {'Cu stress':>9s} "
            f"{'acc.pl.%':>8s} | after the shot: {'Cu hoop min':>11s} {'ax.gap SF':>9s}")
        for v, r in zip(V, rec):
            sf = r["sf"]
            log(f"{v:5.0f} {r['I']/1e3:6.2f} | {sf['axial gap']:9.3f} {sf['radial crushing']:8.3f} {sf['radial tension']:7.3f} {sf['fibre hoop']:8.3f} "
                f"{sf['Cu']:6.3f} | {r['F_plate']/1e3:8.1f} {r['cu_stress']/1e6:7.0f}MPa {r['alpha_max']*100:8.2f} | {'':15s} "
                f"{r['rest']['ep_max']*100:9.2f}% {r['rest']['sf']['axial gap']:9.3f}" + ("  <- failure" if v >= V_FAILED else "")
                + ("" if r["converged"] and r["rest"]["converged"] else "  (not converged)"))
        good, bad = [r for v, r in zip(V, rec) if v < V_FAILED], rec[-1]
        last = good[-1]
        log("\naxial stress of the floss gaps [MPa]: most compressed element (wire-centre line) / mean over the layer width")
        log("   gap 1 = at the midplane, gap 2 = between the 1st and 2nd turn from the midplane, ...")
        for l in range(3):
            for tag, r in ((f"last good shot {last['I']/1e3:.2f} kA", last), (f"failure       {bad['I']/1e3:.2f} kA", bad)):
                g = r["gaps"][l] / 1e6
                log(f"   layer {l+1}, {tag}: " + "  ".join(f"gap {i+1}: {a:6.0f} / {b:5.0f}" for i, (a, b) in enumerate(g)))
        log("\nstrengths required by the observations (stress of the model; database value; ratio)")
        for m, part, attr, sc, u, text in MODES:
            d_good = max(max(demand(r["sf"][m], cap[m]), demand(r["rest"]["sf"][m], cap[m])) for r in good)
            d_good = max(d_good, demand(r0["sf"][m], cap[m]))
            d_bad = demand(bad["sf"][m], cap[m])
            if m == "axial gap":
                log(f"   {text}: between {d_good/sc:.4g} and {d_bad/sc:.4g} {u} (survived / failed), database {cap[m]/sc:.4g} {u} "
                    f"-> x {d_good/cap[m]:.2f} ... {d_bad/cap[m]:.2f}")
                g = bad["gaps"][0] / 1e6
                log(f"      the 2nd and 3rd gap of layer 1 reach {-g[1,0]:.0f} and {-g[2,0]:.0f} MPa at the failure, the 4th {-g[3,0]:.0f} MPa: if the first "
                    f"three gaps were crushed and the 4th was not, the strength lies between {-g[3,0]:.0f} and {-g[2,0]:.0f} MPa "
                    f"(x {-g[3,0]*1e6/cap[m]:.2f} ... {-g[2,0]*1e6/cap[m]:.2f}) and the midplane gap was beyond it from "
                    + next((f"{v:.0f} V" for v, r in zip(V, rec) if -r['gaps'][:, 0, 0].min() >= -g[2, 0] * 1e6), "the failure") + " on")
            else:
                log(f"   {text}: at least {d_good/sc:.4g} {u} (did not fail), database {cap[m]/sc:.4g} {u} -> x {d_good/cap[m]:.2f}")
        log(f"   ({time.time()-t:.0f} s)")
        save()

    # ---- the same two load states without history, and with von Mises yielding (scenario A) ----
    name, ps, circ = SCENARIOS[0]
    lay = build_layout(DESIGN)
    Fr1, Fz1, sub1 = force_pattern(DESIGN, lay, circ)
    zero = np.zeros_like(Fr1)
    fa = fem.solve(DESIGN, lay, zero, zero, cold=False, F_axial=ps.F_axial, mesh=MESH, ps=ps, plasticity="hoop")
    fs = dict(F0=ps.F_axial, K=ps.frame.stiffness(lay.r_wi, lay.r_sleeve, lay.length), u0=fa.info["u_end"], dth=ps.frame.thermal_stretch(lay.length))
    log("\n" + "=" * 130 + "\nWITHOUT HISTORY (one monotonic loading from the virgin state), rest state and forces of scenario A")
    for pl in ("hoop", "mises"):
        for tag, Ix in (("last good shot", I[V < V_FAILED][-1]), ("failure", I_FAIL)):
            s = Ix ** 2
            fe = fem.solve(DESIGN, lay, Fr1 * s, Fz1 * s, sub=(sub1[0] * s, sub1[1] * s), cold=True, frame_state=fs, mesh=MESH, ps=ps, plasticity=pl)
            sf = safety.safety_factors(DESIGN, fe)
            g = gap_table(DESIGN, fe)[0] / 1e6
            log(f"   {pl:5s} {tag:14s} {Ix/1e3:.2f} kA: required " + ", ".join(f"{m} {demand(sf[m], cap[m])/sc:.4g} {u}" for m, _, _, sc, u, _ in MODES)
                + "; gaps of layer 1 (peak): " + " ".join(f"{-a:.0f}" for a in g[:, 0]))
            save()
