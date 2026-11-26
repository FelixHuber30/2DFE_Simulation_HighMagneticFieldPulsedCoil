"""Two nested coils: the laboratory coil inside an outer coil, each with its own capacitor bank.

    python run_dual.py

The bore of the outer coil follows from the inner coil (outer diameter + 2 x CLEARANCE).  The inner bank is fired with the delay
that gives the largest total centre field (DELAY = "align"), or with a given delay in s.  Each coil's stresses are computed at the
instant of its own largest load, in the field of both coils.  Writes results_dual/<NAME>_results.txt, _pulse.csv and all plots.
"""
import os

import numpy as np

from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.dual import evaluate_dual, plot_dual_all, summary_dual
from coilsim.prestress import Prestress

# =================================================== SETTINGS ===================================================================
NAME, OUT, MESH = "dual", "results_dual", "fine"
INNER = Design()                                    # laboratory coil
OUTER = Design(n_layers=6, n_turns=16, wire="mr24", t_floss=3e-3 / 11, t_interlayer=0.09e-3, t_sleeve=2.0e-3, t_shell=3.0e-3)
CLEARANCE = 0.5e-3                                  # m, radial gap between the coils
CIRC_IN = Circuit()                                 # lab bank (fitted L_ext, R_ext)
CIRC_OUT = Circuit(C=1.58e-3, L_ext=2.0e-6, R_ext=15e-3, shell_length=None)    # second bank: ASSUMED values
V_IN, V_OUT = 1500.0, 2000.0                        # V, charging voltages
B_TARGET = None                                     # T: scale both voltages (same ratio) to this total centre field
DELAY = "align"                                     # or a number in s: inner bank fired after the outer bank
PS_IN, PS_OUT = Prestress(), Prestress()
# ==================================================================================================================================

if __name__ == "__main__":
    r = evaluate_dual(INNER, OUTER, V_IN, V_OUT, CIRC_IN, CIRC_OUT, delay=DELAY, clearance=CLEARANCE, mesh=MESH, ps_in=PS_IN,
                      ps_out=PS_OUT, B_target=B_TARGET)
    text = summary_dual(r)
    print(text)
    os.makedirs(OUT, exist_ok=True)
    prefix = os.path.join(OUT, NAME)
    plot_dual_all(r, prefix)
    open(prefix + "_results.txt", "w").write(text + "\n")
    p = r["pulse"]
    np.savetxt(prefix + "_pulse.csv", np.column_stack([p.t, p.I1, p.I2, p.B0, p.B1, p.B2, p.T1, p.T2]), delimiter=",",
               header="t [s], I_inner [A], I_outer [A], B_total [T], B_inner [T], B_outer [T], T_inner [K], T_outer [K]", comments="")
    print(f"results in {OUT}/")
