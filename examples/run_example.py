"""Run ONE coil: the laboratory coil (6 x 10, round MR24) at 45 T.  Set everything in the SETTINGS block, then

    python run_example.py

It prints the results, writes <OUT>/<NAME>_results.txt and <NAME>_pulse.csv and makes all plots in <OUT>/:
    _pulse, _field (B_r, B_z, |B| maps), _field_profiles (B_z, B_r along r and z), _forces (lines),
    _z_axial/_radial/_hoop, _r_axial/_radial/_hoop, _interlayers_z, _gaps_r,
    _displacement (maps), _deformation (before / at the peak, exaggerated), _displacement_lines (u_r, u_z of the first and last layer)
    (SF map and strain plots: coilsim.plots.plot_sf_map / plot_plastic, not called by default)
Always: bonded, yielding copper, quasi-static at the peak current.  Plot titles off (coilsim.plots.SHOW_TITLE = True to show them).
"""
import os

import numpy as np

from coilsim import Design, evaluate, summary
from coilsim.circuit import Circuit
from coilsim.measured import compare, comparison_text, heating, load_shot
from coilsim.plots import plot_all, plot_pulse
from coilsim.prestress import Prestress

# =================================================== SETTINGS ===================================================================
NAME, OUT = "lab45", "results_lab45"
MESH = "fine"
V = None                            # V, charging voltage   (set ONE of V and B)
B = 45.0                            # T, centre field
CONDUCTOR, REINFORCEMENT, FLOSS, SHELL, VF = "cu_nbti", "zylon", None, "steel304", 0.70
GEOMETRY = dict(
    n_layers=6, n_turns=10,
    wire="mr24",                    # round 1.25 mm, Kapton 25 um   (or "flat_153x085")
    t_floss=3e-3 / 11,
    t_interlayer=0.09e-3,           # one value, or one per interlayer (tuple)
    bore_d=5.5e-3,
    t_liner=0.0, t_liner_kapton=0.0,
    t_sleeve=2.0e-3,
    t_shell=2.5e-3,
)
PRESTRESS = Prestress()             # all off
CIRCUIT = Circuit(                  # lab bank, settings that reproduce the measured shots best
    C=1.58e-3, R_ext=13.7e-3, L_ext=2.8e-6, R_crowbar=50.0, T0=77.0,        # R_ext, L_ext measured
    magnetoresistance=True, shell_eddy=False, rho_shell=5.0e-7, shell_length=21e-3,
    L_coil=21e-6, R_coil_300=None,                                         # L_coil measured (None: computed)
    R_ref=6.9e-3, T_ref=77.0, R_lead=2.5e-3, R_from_ref=True,              # cold reading incl. leads -> coil resistance
    skin_effect=True, skin_n_sub=6,    # current diffusion inside the wires (skin.py); False: uniform current, faster
)
PLASTICITY = "mises"                # "mises": von Mises (J2) yielding, default;  "hoop": hoop direction only (thesis tables)
# ---- measured shot (optional): the coil is judged at the shot's V0 and the measured I(t) is compared with the model ----------------
SHOT = None                         # e.g. dict(file="shot_1850V.csv", V0=1850.0, col=3)  (CSV: time [s] in column 1, current [A] in col)
# ==================================================================================================================================

if __name__ == "__main__":
    design = Design(**GEOMETRY, vf=VF, conductor=CONDUCTOR, reinforcement=REINFORCEMENT, floss=FLOSS, shell_mat=SHELL)
    shot = None
    if SHOT:
        shot = load_shot(SHOT["file"], SHOT["V0"], col=SHOT.get("col", 3))
        B, V = None, SHOT["V0"]
    r = evaluate(design, mesh=MESH, B=B, V=V, circ=CIRCUIT, ps=PRESTRESS, plasticity=PLASTICITY)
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
