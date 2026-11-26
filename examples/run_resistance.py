"""Check the resistances measured before / after the shots of the 6x10 coil (measurements/shots.csv).

The end of every pulse is computed from the MEASURED current (adiabatic heating with magnetoresistance, start temperature from the
resistance before the shot).  Readings after the shot that lie clearly below the trend of the other shots were taken late (the coil
had already cooled in the nitrogen); they are replaced by the trend value.  Output: table, plot and shots_R_checked.csv.

usage:  python run_resistance.py [output folder] [V_min]
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.fit import resistance_check, resistance_text
from coilsim.measured import load_shot_index

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "results_resistance"
V_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 750.0
CIRC = Circuit(R_ref=6.9e-3, R_lead=2.5e-3, T_ref=77.0, R_from_ref=True, L_coil=21e-6, shell_eddy=False)   # reading at 77 K incl. 2.5 mOhm leads

os.makedirs(OUT, exist_ok=True)
shots = [s for s in load_shot_index(os.path.join(HERE, "measurements", "shots.csv")) if s.V0 >= V_MIN and s.R_before is not None]
c = resistance_check(Design(), shots, CIRC)
txt = resistance_text(c)
print(txt)
open(os.path.join(OUT, "resistance_check.txt"), "w").write(txt + "\n")

with open(os.path.join(OUT, "shots_R_checked.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["V0_V", "R_before_mOhm", "T0_K", "T_end_model_K", "R_end_model_mOhm", "R_after_mOhm", "diff_pct", "trend_pct",
                "status", "R_after_used_mOhm", "T0_from_R_after_K"])
    for r in c["rows"]:
        f3 = lambda x, k=1e3: "" if x is None else f"{x*k:.3f}"
        w.writerow([f"{r['V0']:.0f}", f3(r["R_before"]), f"{r['T0']:.2f}", f"{r['T_end']:.2f}", f3(r["R_end"]), f3(r["R_after"]),
                    f3(r["d"], 100), f3(r["trend"], 100), r["status"], f3(r["R_after_used"]),
                    "" if r["T0_from_after"] is None else f"{r['T0_from_after']:.2f}"])

rows = c["rows"]
V = [r["V0"] for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].plot(V, [r["R_before"] * 1e3 for r in rows], "s-", color="0.5", ms=4, label="R before (measured)")
ax[0].plot(V, [r["R_end"] * 1e3 for r in rows], "-", color="C0", label="R right after the pulse (model, measured current)")
for st_, mk, col in (("ok", "o", "C2"), ("late", "v", "C3"), ("high", "^", "C1")):
    p = [(r["V0"], r["R_after"] * 1e3) for r in rows if r["status"] == st_]
    if p:
        ax[0].plot(*zip(*p), mk, color=col, ls="none", label=f"R after (measured): {st_}")
p = [(r["V0"], r["R_after_used"] * 1e3) for r in rows if r["status"] == "late"]
if p:
    ax[0].plot(*zip(*p), "x", color="C3", ls="none", label="late reading replaced by trend")
ax[0].set_xlabel("charging voltage (V)"); ax[0].set_ylabel("coil resistance (mΩ)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].plot(V, [r["T0"] for r in rows], "s-", color="0.5", ms=4, label="start temperature from R before")
ax[1].plot([r["V0"] for r in rows if r["T0_from_after"]], [r["T0_from_after"] for r in rows if r["T0_from_after"]], "o", color="C0",
           label="start temperature implied by R after")
ax[1].plot(V, [r["T_end"] for r in rows], "-", color="C3", label="end temperature (model, measured current)")
ax[1].set_xlabel("charging voltage (V)"); ax[1].set_ylabel("temperature (K)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "resistance_check.png"), dpi=150)
print("written to", OUT)
