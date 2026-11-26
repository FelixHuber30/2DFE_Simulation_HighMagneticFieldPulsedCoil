"""Which model effects reproduce the measured shots of the 6x10 coil?  Every combination of
   current distribution (uniform / skin effect), magnetoresistance (on / off), eddy currents in the shell (on / off) and coil
   inductance (computed / given L_COIL) is run with the MEASURED circuit (L_ext 2.8 uH, R_ext 13.7 mOhm) and the start temperature
   of every shot from its R_before.  Nothing is fitted except the trigger offset t_shift (the measured trace starts when the current
   crosses 200 A, a few us after the true start).  Compared: current traces, peak currents, time of the peak, R after the shot.

usage:  python run_effects.py [output folder] [uniform|all]
"""
import os
import sys
import time

from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.fit import compare_effects, effects_text
from coilsim.measured import load_shot_index

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "results_effects"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "all"
SHOT_V = [750, 1000, 1250, 1450, 1650, 1850]          # shots with a good R after reading (not late)
L_COIL = 21.0e-6                                       # H, the second coil inductance to test (the computed one: 19.37 uH)
CIRC = Circuit(R_ref=6.9e-3, R_lead=2.5e-3, T_ref=77.0, R_from_ref=True)   # reading at 77 K 6.9 mOhm, of which 2.5 mOhm leads/contacts (coil 4.4 mOhm)

os.makedirs(OUT, exist_ok=True)
shots = {s.V0: s for s in load_shot_index(os.path.join(HERE, "measurements", "shots.csv"), R_after_col="R_after_used_mOhm")}
shots = [shots[float(v)] for v in SHOT_V]
variants = {}
for skin in ((False, True) if WHICH == "all" else (False,)):
    for mr in (True, False):
        for eddy in (True, False):
            for L in (None, L_COIL):
                name = (f"{'skin' if skin else 'uniform'}, MR {'on' if mr else 'off'}, eddy {'on' if eddy else 'off'}, "
                        f"L {'computed' if L is None else f'{L*1e6:.1f} uH'}")
                variants[name] = dict(skin_effect=skin, magnetoresistance=mr, shell_eddy=eddy, L_coil=L)
t = time.time()
rows = compare_effects(Design(), shots, CIRC, variants)
txt = effects_text(rows, CIRC) + f"\n  shots: {', '.join(f'{v} V' for v in SHOT_V)}; {time.time()-t:.0f} s"
print(txt)
open(os.path.join(OUT, f"effects_{WHICH}.txt"), "w").write(txt + "\n")
