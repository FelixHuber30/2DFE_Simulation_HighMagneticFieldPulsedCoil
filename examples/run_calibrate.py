"""Fit model parameters to the measured shots of the 6x10 coil: current traces AND the resistances measured after the shots.

The start temperature of every shot comes from its R_before; the coil resistance of the pulse model is scaled to the measured
6.9 mOhm at 77 K (including 2.5 mOhm of leads).  Parameters that can be fitted (coilsim.fit.CAL_PARAMS): L_ext, R_ext, L_coil_scale, rho_shell_scale, mr_scale,
R_lead, t_shift (trigger offset of the measured trace), C_scale, heat_scale, eddy_scale.

usage:  python run_calibrate.py [output folder] [skin|uniform] [eddy|noeddy] [mr|nomr] [L_coil in uH or 'computed'] [params ...]
example: python run_calibrate.py results_calibration skin noeddy mr 21 L_ext R_ext t_shift      (about 25 min with the skin effect)
"""
import os
import sys
import time

from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.fit import calibrate, calibrate_text
from coilsim.measured import load_shot_index

HERE = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[1:] + [None] * 5
OUT = a[0] or "results_calibration"
SKIN = (a[1] or "skin") == "skin"
EDDY = (a[2] or "noeddy") == "eddy"
MR = (a[3] or "mr") == "mr"
L_COIL = None if (a[4] in (None, "computed")) else float(a[4]) * 1e-6
PARAMS = [p for p in sys.argv[6:]] or ["L_ext", "R_ext", "t_shift"]
SHOT_V = [850, 1100, 1450, 1650, 1850]            # shots with a good R after reading
CIRC = Circuit(R_ref=6.9e-3, R_lead=2.5e-3, T_ref=77.0, R_from_ref=True, skin_effect=SKIN, shell_eddy=EDDY, magnetoresistance=MR, L_coil=L_COIL)

os.makedirs(OUT, exist_ok=True)
allsh = {s.V0: s for s in load_shot_index(os.path.join(HERE, "measurements", "shots.csv"), R_after_col="R_after_used_mOhm")}
shots = [allsh[float(v)] for v in SHOT_V]
t = time.time()
c = calibrate(Design(), shots, CIRC, PARAMS)
txt = calibrate_text(c, f"fit of {PARAMS} ({c['n_eval']} evaluations, {time.time()-t:.0f} s)")
print(txt)
tag = f"{'skin' if SKIN else 'uniform'}_{'eddy' if EDDY else 'noeddy'}_{'mr' if MR else 'nomr'}_{a[4] or 'computed'}_{'-'.join(PARAMS)}"
open(os.path.join(OUT, f"calibration_{tag}.txt"), "w").write(txt + "\n")
