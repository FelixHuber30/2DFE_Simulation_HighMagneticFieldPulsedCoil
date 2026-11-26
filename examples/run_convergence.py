"""Mesh convergence of the lab coil at 45 T.   python run_convergence.py   -> results_convergence/convergence.txt

Meshes (elements per turn / per gap along z, per layer / per interlayer along r):
    wire 12 / 3 / 12 / 4,  medium 24 / 6 / 18 / 4,  fine 48 / 12 / 36 / 4 (reference mesh of the thesis),  xfine 72 / 18 / 54 / 6
Listed: the safety factors (minimum over the coil = the peak value of one stress component) and, for comparison, mean values that
do not depend on a single element.
"""
import os
import sys
import time

import numpy as np

from coilsim import Design, evaluate

OUT = "results_convergence"
MESHES = sys.argv[1:] or ["wire", "medium", "fine", "xfine"]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log("lab coil, 45 T, no rest state, yielding copper (hoop law)")
    log(f"{'mesh':7s} {'elements':>8s} {'dof':>7s} {'time s':>6s} | {'axial gap':>9s} {'crushing':>8s} {'tension':>7s} {'fibre hoop':>10s} {'Cu':>6s} | "
        f"{'mean sz L1 midgap':>17s} {'max st IL1':>10s} {'u_z end um':>10s} {'eps_p %':>7s}")
    for mesh in MESHES:
        t = time.time()
        r = evaluate(Design(), mesh=mesh, B=45.0, plasticity="hoop")   # hoop-only yielding, as in the thesis tables
        fe, sf = r["fe"], r["sf"]
        k, lyr = np.asarray(fe.kind), np.asarray(fe.layer)
        gap0 = np.where(fe.zkind == "gap")[0]
        gap0 = gap0[fe.z_mid[gap0] < fe.z_mid[gap0].min() + 1e-9 + 0.5 * r["design"].t_floss]      # the midplane gap
        rows = np.where((k == "winding") & (lyr == 0))[0]
        w = (fe.r_mid[rows] * np.diff(fe.rn)[rows])[:, None]
        sz_mean = float(np.sum(fe.sig[np.ix_(rows, gap0)][..., 2] * w) / (np.sum(w) * len(gap0)))
        il1 = np.where((k == "interlayer") & (lyr == 0))[0]
        log(f"{mesh:7s} {fe.info['n_elements']:8d} {fe.info['n_dof']:7d} {time.time()-t:6.0f} | {sf['axial gap']:9.3f} {sf['radial crushing']:8.3f} "
            f"{sf['radial tension']:7.3f} {sf['fibre hoop']:10.3f} {sf['Cu']:6.3f} | {sz_mean/1e6:14.1f} MPa {fe.sig[il1][..., 1].max()/1e6:6.0f} MPa "
            f"{fe.info['u_end']*1e6:10.1f} {r['eps_p']*100:7.2f}")
        open(os.path.join(OUT, "convergence.txt"), "w").write("\n".join(lines) + "\n")
