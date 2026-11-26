"""Progressive damage of the composites in the lab coil.   python run_damage.py [part] [mesh]

    part  mesh    the 45 T analysis with damage on three meshes (wire, medium, fine)
          sweep   damage against the current (database strengths): where does it start, how does it spread
          back    which compressive strength of the floss gaps makes the midplane gap compacted exactly at the current where the
                  1900 V shot failed (12.59 kA), but not at the last good shot (12.43 kA)?  without and with the rest state
    mesh  medium (default) or fine for sweep and back
Writes results_damage/damage_<part>_<mesh>.txt and plots.
"""
import os
import sys
import time

import numpy as np

from coilsim import Design, evaluate
from coilsim.damage import Damage
from coilsim.plots import plot_damage
from coilsim.prestress import Frame, Prestress

OUT = "results_damage"
PART = sys.argv[1] if len(sys.argv) > 1 else "sweep"
MESH = sys.argv[2] if len(sys.argv) > 2 else "medium"
I_GOOD, I_FAIL = 12430.0, 12590.0
FRAME = Frame(plate_contraction=0.00642, blocks_t=10e-3)
REST = Prestress(cooldown=True, F_axial=68.5e3, frame=FRAME)          # cool-down + 10 Nm on 8 x M6


def row(r):
    s = r["damage_summary"]
    il = s["interlayers"][0] or {}
    gr = s["gap_closure_rel"]
    return (f"{r['I']/1e3:6.2f} kA {r['B']:5.1f} T | gap closure layer 1 (gap 1..): " + " ".join(f"{x*100:3.0f}" for x in gr[0][:5])
            + f" % | gaps crushed {s['gaps_crushed_z']:4d}/{s['gap_elements']} | IL 1|2 radial crack {il.get('crack_r', 0)*100:3.0f} % | "
            f"IL 4|5 crushed {((s['interlayers'][3] or {}).get('crushed_r', 0))*100:3.0f} % | broken-fibre elements {s['fibre_elements']} | "
            f"it {s['iterations']}{'' if s['converged'] else ' NOT CONVERGED'}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    save = lambda: open(os.path.join(OUT, f"damage_{PART}_{MESH if PART != 'mesh' else 'all'}.txt"), "w").write("\n".join(lines) + "\n")
    d = Design()
    if PART == "mesh":
        log("lab coil at 45 T, no rest state, progressive damage with the database strengths: mesh dependence")
        for mesh in ("wire", "medium", "fine"):
            t = time.time()
            r = evaluate(d, mesh=mesh, B=45.0, damage=Damage(), plasticity="hoop")
            log(f"{mesh:6s} " + row(r) + f"  ({time.time()-t:.0f} s)")
            log(r["damage_text"])
            plot_damage(r, os.path.join(OUT, f"lab45_{mesh}"))
            save()
    elif PART == "sweep":
        log(f"lab coil, no rest state, mesh {MESH}: progressive damage (database strengths) against the peak current")
        for I in (4000, 6000, 8000, 9000, 10000, 11000, 12000, I_GOOD, I_FAIL):
            t = time.time()
            r = evaluate(d, mesh=MESH, I_mech=I, circuit_on=False, B=I * 3.634e-3, damage=Damage(), plasticity="hoop")
            log(row(r) + f"  ({time.time()-t:.0f} s)")
            save()
            if I in (8000, I_GOOD):
                plot_damage(r, os.path.join(OUT, f"sweep_{I/1e3:.2f}kA_{MESH}"))
    elif PART == "back":
        log(f"lab coil, mesh {MESH}: compressive strength of the floss gaps (factor on Y_c = 124.5 MPa) at which the midplane gap of"
            f"\nlayer 1 is compacted (closure = compaction strain {Damage().crush_lock*100:.0f} %) exactly at {I_FAIL/1e3:.2f} kA; "
            f"then the state at {I_GOOD/1e3:.2f} kA with that strength")
        for name, ps in (("no rest state", Prestress()), ("cool-down + bolt preload 68.5 kN", REST)):
            t = time.time()
            closure = lambda sc, I: evaluate(d, mesh=MESH, I_mech=I, circuit_on=False, B=I * 3.634e-3, ps=ps,
                                             damage=Damage(scale_Yc=sc), plasticity="hoop")
            lo, hi = 1.0, 5.0
            target = 0.98 * Damage().crush_lock
            for _ in range(7):
                mid = np.sqrt(lo * hi)
                r = closure(mid, I_FAIL)
                c = r["damage_summary"]["gap_closure_rel"][0, 0]
                log(f"  {name}: Y_c x {mid:.3f} -> midplane gap closure {c*100:.1f} % at {I_FAIL/1e3:.2f} kA")
                save()
                if c >= target:
                    lo = mid
                else:
                    hi = mid
            sc = lo
            r1 = closure(sc, I_FAIL); r0 = closure(sc, I_GOOD)
            log(f"{name}: Y_c x {sc:.3f} = {124.5*sc:.0f} MPa (bracket {lo:.3f} ... {hi:.3f})")
            log(f"  at {I_FAIL/1e3:.2f} kA: " + row(r1)); log(r1["damage_text"])
            log(f"  at {I_GOOD/1e3:.2f} kA: " + row(r0)); log(r0["damage_text"])
            log(f"  ({time.time()-t:.0f} s)")
            plot_damage(r1, os.path.join(OUT, f"back_{'rest' if ps.active else 'norest'}_{MESH}"))
            save()
