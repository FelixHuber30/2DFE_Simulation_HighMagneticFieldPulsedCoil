"""Fit L_ext and R_ext of the pulse circuit to measured shots I(t).  Set everything in the SETTINGS block, then

    python fit_circuit.py

Measured coil resistances (optional): R before the shot sets the start temperature of that shot, R after the shot is compared with
the model's end temperature (CIRCUIT: R_ref at T_ref).  The start temperature can also be fitted (FIT_T0).
Put the shot files (CSV: time in s in the first column, the current in A in column CURRENT_COL) in SHOT_FOLDER (default: the
folder of this script) and list them in SHOTS with their charging voltage.  The coil is fixed (default: the lab coil); only
L_ext and R_ext are fitted, over all shots together.  Writes <OUT>/fit_results.txt and <OUT>/fit_shots.png.
The fitted values belong to the circuit switches used here (magnetoresistance, eddy currents, L_coil / R_coil_300): use the same
switches in run_example.py.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.fit import fit_circuit, fit_text
from coilsim.measured import load_shot

# =================================================== SETTINGS ===================================================================
OUT = "results_fit"
SHOT_FOLDER = os.path.dirname(os.path.abspath(__file__))   # folder of the shot files
SHOTS = [                           # (file name, charging voltage V0 [V], R before the shot [Ohm] or None, R after [Ohm] or None)
    ("shot_1000V.csv", 1000.0, None, None),
    ("shot_1500V.csv", 1500.0, None, None),
    ("shot_1850V.csv", 1850.0, 7.2e-3, None),
]
SHOT_INDEX = None                   # or a CSV with the columns file, V0_V and optionally R_before_mOhm, R_after_mOhm
                                    # (e.g. "measurements/shots.csv"): replaces SHOTS;
FIT_VOLTAGES = None                 # with SHOT_INDEX: fit only these voltages, e.g. (500, 1000, 1400, 1850); None = all
SKIN_EFFECT, SKIN_N_SUB = False, 4  # fit with the skin-effect model (slower); the fitted values belong to this switch
CURRENT_COL = 3                     # column of the current (1 = first column = time)
SKIPROWS, DELIMITER = 1, ","        # header lines, column separator
THRESHOLD = 200.0                   # A, the shot starts where the current first exceeds this
T_MAX = 1.2e-3                      # s, kept after the start

# ---- coil (default: the lab coil, 6 x 10 MR24, bore 5.5 mm) ----------------------------------------------------------------------
CONDUCTOR, REINFORCEMENT, FLOSS, SHELL, VF = "cu_nbti", "zylon", None, "steel304", 0.70
GEOMETRY = dict(
    n_layers=6, n_turns=10,
    wire="mr24",
    t_floss=3e-3 / 11,
    t_interlayer=0.09e-3,
    bore_d=5.5e-3,
    t_liner=0.0, t_liner_kapton=0.0,
    t_sleeve=2.0e-3,
    t_shell=2.5e-3,
)

# ---- circuit: start values of L_ext / R_ext and the fixed parts ----------------------------------------------------------------
CIRCUIT = Circuit(
    C=1.58e-3, R_ext=13.7e-3, L_ext=2.8e-6, R_crowbar=50.0, T0=77.0,    # R_ext, L_ext measured (start values if fitted)
    magnetoresistance=True, shell_eddy=True, rho_shell=5.0e-7, shell_length=21e-3,
    L_coil=None, R_coil_300=None,   # measured coil values (H, Ohm at 300 K), None = computed
    skin_effect=SKIN_EFFECT, skin_n_sub=SKIN_N_SUB,
    # measured coil resistance: R_ref at T_ref (fully cooled coil), leads / contacts in the measurement
    R_ref=6.9e-3, T_ref=77.0, R_lead=2.5e-3,   # reading of the cold coil incl. 2.5 mOhm leads/contacts
    R_from_ref=False,               # True: the coil resistance of the pulse model from R_ref (instead of the wire length)
)
# what is fitted.  The start temperature of a shot with R_before follows from it; FIT_T0 fits ONE common start temperature
# instead.  T0 and R_ext can hardly be told apart from the traces: with FIT_T0 keep R_ext fixed (FIT_R_EXT = False) at the
# measured bank + cable resistance.
FIT_L_EXT, FIT_R_EXT, FIT_T0 = False, False, True      # L_ext 2.8 uH and R_ext 13.7 mOhm measured: fixed unless switched on here
# ==================================================================================================================================

if __name__ == "__main__":
    design = Design(**GEOMETRY, vf=VF, conductor=CONDUCTOR, reinforcement=REINFORCEMENT, floss=FLOSS, shell_mat=SHELL)
    shots = []
    if SHOT_INDEX:
        import csv
        SHOT_FOLDER = os.path.dirname(os.path.abspath(SHOT_INDEX))
        num = lambda r, k: float(r[k]) * 1e-3 if (r.get(k) or "").strip() else None
        SHOTS = [(r["file"], float(r["V0_V"]), num(r, "R_before_mOhm"), num(r, "R_after_mOhm"))
                 for r in csv.DictReader(open(SHOT_INDEX, encoding="utf-8-sig")) if r["V0_V"]
                 and (FIT_VOLTAGES is None or float(r["V0_V"]) in FIT_VOLTAGES)]
    for fn, V0, R_b, R_a in SHOTS:
        s = load_shot(os.path.join(SHOT_FOLDER, fn), V0, col=CURRENT_COL, threshold=THRESHOLD, t_max=T_MAX, skiprows=SKIPROWS,
                      delimiter=DELIMITER)
        s.name = f"{fn} ({V0:.0f} V)"
        s.R_before, s.R_after = R_b, R_a
        shots.append(s)
    f = fit_circuit(design, shots, CIRCUIT, fit_L_ext=FIT_L_EXT, fit_R_ext=FIT_R_EXT, fit_T0=FIT_T0)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "fit_results.txt"), "w") as fh:
        fh.write(design.label() + "\n" + fit_text(f) + "\n")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for k, (s, r) in enumerate(zip(shots, f["per_shot"])):
        c = f"C{k}"
        ax.plot(s.t * 1e3, s.I / 1e3, color=c, lw=1.2, ls="--")
        ax.plot(r["pulse"].t * 1e3, r["pulse"].I / 1e3, color=c, lw=1.6, label=f"{s.name}: rms {r['rms']*100:.1f} %")
    ax.set_xlim(0, max(s.t_end for s in shots) * 1e3 * 1.05); ax.set_ylim(bottom=0)
    ax.set_xlabel("t (ms)"); ax.set_ylabel("I (kA)"); ax.grid(alpha=0.3)
    ax.set_title(f"dashed: measured, solid: fit (L_ext {f['L_ext']*1e6:.3f} uH, R_ext {f['R_ext']*1e3:.2f} mOhm)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(os.path.join(OUT, "fit_shots.png"), dpi=170, facecolor="white")
    print(f"results in {OUT}/")
