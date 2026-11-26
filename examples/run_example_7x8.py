"""Run ONE coil: the 7 x 8 design (8 layers x 7 turns, flat wire) at 45 T.  Set everything in the SETTINGS block, then

    python run_example_7x8.py

It prints the results, writes them to <OUT>/<NAME>_results.txt and makes all plots in <OUT>/ (pulse, field, forces, stresses along
z and r, interlayers, gaps, displacement).  Always: bonded, yielding copper, quasi-static at the peak current.
"""
import os

import numpy as np

from coilsim import Design, evaluate, summary
from coilsim.circuit import Circuit
from coilsim.measured import compare, comparison_text, heating, load_shot
from coilsim.plots import plot_all, plot_pulse
from coilsim.prestress import Prestress

# =================================================== SETTINGS ===================================================================
NAME, OUT = "coil7x8", "results_7x8"
MESH = "fine"                       # "fine" or "wire" (coarse)

# ---- operating point: set ONE of the two ----------------------------------------------------------------------------------------
V = None                            # V, charging voltage
B = 45.0                            # T, centre field (the voltage is solved from the circuit)

# ---- materials (keys of coilsim/data/*.csv): the same as the lab coil ------------------------------------------------------------
CONDUCTOR, REINFORCEMENT, FLOSS, SHELL, VF = "cu_nbti", "zylon", None, "steel304", 0.70

# ---- geometry (m) ------------------------------------------------------------------------------------------------------------------
N_LAYERS, N_TURNS = 8, 7            # 8 layers x 7 turns = 56 turns
LENGTH = 12.5e-3                    # winding length -> floss gap between the turns
WIRE = "flat_153x085"               # flat wire 1.53 (z) x 0.85 (r) mm, curved short sides, Kapton 25 um -> 1.58 x 0.90 mm insulated
GEOMETRY = dict(
    n_layers=N_LAYERS, n_turns=N_TURNS,
    wire=WIRE,
    t_floss=LENGTH / N_TURNS - (1.53e-3 + 2 * 25e-6),                # 12.5 mm / 7 - 1.58 mm = 0.206 mm
    t_interlayer=(0.275e-3, 0.175e-3, 0.23e-3, 0.295e-3, 0.25e-3, 0.225e-3, 0.175e-3),   # 7 interlayers, inside -> out
    bore_d=5.0e-3,                  # bore diameter 5.0 mm
    t_liner=0.175e-3,               # inner Zylon/Stycast reinforcement: winding starts at diameter 5.35 mm
    t_liner_kapton=25e-6,           # Kapton film on the bore side of the liner (part of the 0.175 mm)
    t_sleeve=0.5e-3,                # sleeve: winding outer diameter 23.0 mm -> 24.0 mm at the end of the sleeve
    t_shell=1.0e-3,                 # 304 steel shell
)

# ---- prestress (all off) -------------------------------------------------------------------------------------------------------------
PRESTRESS = Prestress()

# ---- circuit -------------------------------------------------------------------------------------------------------------------------
CIRCUIT = Circuit(
    C=1.58e-3,
    R_ext=13.7e-3,                  # Ohm (given)
    L_ext=4.3e-6,                   # H (given)
    R_crowbar=50.0,
    T0=77.0,
    magnetoresistance=True,
    shell_eddy=True,
    rho_shell=5.0e-7,
    shell_length=None,              # shell length not given: = winding length
    L_coil=19.35e-6,                # H, MEASURED coil inductance (computed: see the summary)
    R_coil_300=45.17e-3,            # Ohm, MEASURED coil resistance at 300 K
)
# ---- measured shot (optional): the coil is judged at the shot's V0 and the measured I(t) is compared with the model ----------------
SHOT = None                         # e.g. dict(file="shot_1850V.csv", V0=1850.0, col=3)  (CSV: time [s] in column 1, current [A] in col)
# ==================================================================================================================================

if __name__ == "__main__":
    design = Design(**GEOMETRY, vf=VF, conductor=CONDUCTOR, reinforcement=REINFORCEMENT, floss=FLOSS, shell_mat=SHELL)
    shot = None
    if SHOT:
        shot = load_shot(SHOT["file"], SHOT["V0"], col=SHOT.get("col", 3))
        B, V = None, SHOT["V0"]
    r = evaluate(design, mesh=MESH, B=B, V=V, circ=CIRCUIT, ps=PRESTRESS)
    text = summary(r)
    if shot is not None:
        cu, lay = design.materials()["conductor"], r["layout"]
        shot.T = heating(shot.t, shot.I, r["R20"], cu.alpha, cu.density * lay.cu_area * lay.wire_length * cu.cp, CIRCUIT.T0)
        text += "\n" + comparison_text(compare(r["pulse"], shot))
    print(text)
    prefix = os.path.join(OUT, NAME)
    plot_all(r, prefix)
    if shot is not None:
        plot_pulse(r, prefix, measured=shot)
    with open(prefix + "_results.txt", "w") as f:
        f.write(text + "\n\nper interlayer (1 = innermost): (crushing SF, tension SF)\n"
                + "\n".join(f"  IL {i+1}|{i+2}: {c:.3f}, {t:.3f}" for i, (c, t) in enumerate(r["per_il"])) + "\n")
    p = r["pulse"]
    np.savetxt(prefix + "_pulse.csv", np.column_stack([p.t, p.I, r["kB"] * p.I, p.T, p.R]), delimiter=",",
               header="t [s], I [A], B_centre [T], T_copper [K], R_coil [Ohm]", comments="")
    print(f"plots and results in {OUT}/{NAME}_*")
