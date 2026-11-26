"""Measured circuit fixed (coil L 21 uH, L_ext 2.8 uH, R_ext 13.7 mOhm): fit the factors on the magnetoresistance, the shell eddy
currents and the heat capacity (and the trigger offset of the traces) to the measured current traces and resistances after the shots.
usage: python run_calibrate_fixed_circuit.py skin|uniform traces|0.3 mr_scale,eddy_scale,heat_scale,t_shift   (run in examples/)
"""
import os
import sys, time
from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.fit import calibrate, calibrate_text
from coilsim.measured import load_shot_index
skin = sys.argv[1] == "skin"; wR = None if sys.argv[2] == "traces" else float(sys.argv[2]); names = sys.argv[3].split(",")
allsh = {s.V0: s for s in load_shot_index(os.path.join(os.path.dirname(os.path.abspath(__file__)), "measurements", "shots.csv"), R_after_col="R_after_used_mOhm")}
shots = [allsh[v] for v in (850.0, 1100.0, 1450.0, 1650.0, 1850.0)]
base = Circuit(R_ref=6.9e-3, R_lead=2.5e-3, R_from_ref=True, skin_effect=skin, L_coil=21e-6, L_ext=2.8e-6, R_ext=13.7e-3)
t = time.time()
c = calibrate(Design(), shots, base, names, w_R=wR, log=print, n_jobs=2 if skin else 1)
print(calibrate_text(c, f"=== L_coil 21 uH, L_ext 2.8 uH, R_ext 13.7 mOhm fixed; skin={skin}; fit {names} to {'traces only' if wR is None else f'traces + R after (w_R {wR})'} ({c['n_eval']} evaluations, {time.time()-t:.0f} s)"), flush=True)
