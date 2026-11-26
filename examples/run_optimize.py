"""Design search for the Cu-NbTi coil at 45 T: maximise the axial-gap safety factor.

Varied: number of layers and turns, round (MR24) or flat (1.53 x 0.85) wire, floss gap, interlayer thickness, sleeve thickness
        (-> winding length and outer diameter).
Fixed:  bore 5.5 mm, 2.5 mm 304 shell, Zylon / Stycast vf 0.70, cu_nbti, no prestress, circuit of the lab bank (fitted L_ext,
        R_ext, magnetoresistance and shell eddy currents on).
Limits: voltage for 45 T <= 1900 V, copper end temperature <= 250 K, outer diameter <= 40 mm, winding length <= 30 mm, and radial
        crushing, radial tension, fibre hoop and Cu break at least as good as the lab coil.

    python run_optimize.py      -> prints the progress, writes <OUT>/optimum.txt (best designs re-checked on the fine mesh)
"""
import json
import os
from dataclasses import asdict, replace

from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.optimize import OTHER, Problem, run

# =================================================== SETTINGS ===================================================================
OUT = "results_optimize"
B_TARGET = 45.0
V_LIM, T_MAX, D_MAX, L_MAX = 1900.0, 250.0, 40e-3, 30e-3
MAXITER, POPSIZE, WORKERS = 12, 8, 1
BASE = Design()                                        # lab coil: bore, shell, materials, vf
CIRCUIT = Circuit(shell_length=None)                   # lab bank (fitted), MR + eddy on; shell length = winding length
N_CHECK = 5                                            # best designs re-evaluated on the fine mesh
# ==================================================================================================================================

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "log.txt"), "w")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    prob = Problem(base=BASE, circ=CIRCUIT, plasticity="hoop", B=B_TARGET, V_lim=V_LIM, T_max=T_MAX, D_max=D_MAX, L_max=L_MAX, ref={})
    ref = prob.evaluate(BASE)                          # reference = lab coil on the search mesh
    prob.ref = {k: ref["sf"][k] for k in OTHER}
    log(f"reference (lab coil, wire mesh): {ref['sf']}, V {ref['V']:.0f}")
    res = run(prob, maxiter=MAXITER, popsize=POPSIZE, workers=WORKERS, log=log)
    log(f"search done: score {res.fun:.3f}, {res.nfev} evaluations")

    # the best distinct designs of the final population, re-checked on the fine mesh with the exact voltage
    order = res.population_energies.argsort()
    seen, rows = set(), []
    fine = replace(prob, mesh="fine")
    for i in order:
        d = prob.decode(res.population[i])
        if d.label() in seen:
            continue
        seen.add(d.label())
        r = fine.evaluate(d, exact_voltage=True)
        ok = (r["V"] <= V_LIM and r["T_end"] <= T_MAX and r["D_out"] <= D_MAX and r["length"] <= L_MAX)
        rows.append(r)
        log(f"\n{d.label()}\n  length {r['length']*1e3:.2f} mm, outer diameter {r['D_out']*1e3:.1f} mm, L {r['L']*1e6:.2f} uH, "
            f"I {r['I']/1e3:.2f} kA, V {r['V']:.0f} V, T_end {r['T_end']:.0f} K, limits {'OK' if ok else 'VIOLATED'}\n  SF fine: "
            + ", ".join(f"{k} {v:.3f}" for k, v in r["sf"].items()))
        if len(rows) >= N_CHECK:
            break
    with open(os.path.join(OUT, "optimum.json"), "w") as f:
        json.dump([dict(design={k: v for k, v in asdict(r["design"]).items() if not callable(v)}, sf=r["sf"], V=r["V"],
                        T_end=r["T_end"], I=r["I"], L=r["L"], D_out=r["D_out"], length=r["length"], per_il=r["per_il"]) for r in rows],
                  f, indent=1, default=str)
    log("done")
