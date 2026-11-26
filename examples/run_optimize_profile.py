"""Design search at 45 T with HARD lower limits for the fibre-hoop and copper safety factors.

Objective  maximise the lowest of the transverse safety factors (axial gap, radial crushing, radial tension)
Limits     fibre hoop >= 1 and Cu >= 1 (checked on the fine mesh; x SEARCH_MARGIN on the coarse search mesh),
           voltage for 45 T <= 1900 V, copper end temperature <= 250 K, outer diameter <= 40 mm, winding length <= 30 mm
Varied     layers, turns, floss gap, sleeve, interlayer profile t1 (1|2), t2 (2|3) ... t_last (linear in between)
Fixed      wire (WIRE), bore 5.5 mm, 2.5 mm 304 shell, Zylon / Stycast vf 0.70, cu_nbti, no rest state, lab bank

    python run_optimize_profile.py mr24            -> results_optimize_mr24/log.txt, optimum.json
    python run_optimize_profile.py flat_153x085    -> results_optimize_flat_153x085/...
    optional 2nd argument: thinnest interlayer in mm (default 0.03)
"""
import json
import os
import sys
from dataclasses import asdict, replace

from scipy.optimize import differential_evolution

from coilsim import Design
from coilsim.circuit import Circuit
from coilsim.optimize import ALL_MODES, ProfileProblem, settings_text

# =================================================== SETTINGS ===================================================================
WIRE = sys.argv[1] if len(sys.argv) > 1 else "mr24"
T_IL_MIN = float(sys.argv[2]) * 1e-3 if len(sys.argv) > 2 else 0.03e-3      # thinnest interlayer that can be wound
OUT = f"results_optimize_{WIRE}" + (f"_il{T_IL_MIN*1e3:g}" if len(sys.argv) > 2 else "")
B_TARGET = 45.0
V_LIM, T_MAX, D_MAX, L_MAX = 1900.0, 250.0, 40e-3, 30e-3
SF_MIN = {"fibre hoop": 1.0, "Cu": 1.0}                # hard limits (None: maximise the lowest of all modes)
SEARCH_MARGIN = 1.08                                   # the coarse search mesh is ~6 % optimistic for fibre hoop
MAXITER, POPSIZE, SEED, WORKERS = 18, 8, 2, 1
BASE = Design()                                        # lab coil: bore, shell, materials, vf
CIRCUIT = Circuit(shell_length=None)
N_CHECK = 6                                            # best designs re-checked on the fine mesh
# ==================================================================================================================================


def fmt(r):
    d = r["design"]
    il = ", ".join(f"{t*1e3:.3f}" for t in d.interlayers())
    return (f"{d.n_layers}x{d.n_turns} {WIRE}, floss {d.t_floss*1e3:.3f}, sleeve {d.t_sleeve*1e3:.2f}, IL [{il}] mm\n"
            f"  length {r['length']*1e3:.2f} mm, outer diameter {r['D_out']*1e3:.1f} mm, L {r['L']*1e6:.2f} uH, I {r['I']/1e3:.2f} kA, "
            f"V {r['V']:.0f} V, T_end {r['T_end']:.0f} K\n  SF: " + ", ".join(f"{k} {r['sf'][k]:.3f}" for k in ALL_MODES))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "log.txt"), "w")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    prob = ProfileProblem(base=BASE, circ=CIRCUIT, plasticity="hoop", B=B_TARGET, V_lim=V_LIM, T_max=T_MAX, D_max=D_MAX, L_max=L_MAX, ref={},
                          wire=WIRE, sf_min=SF_MIN, search_margin=SEARCH_MARGIN, t_il_min=T_IL_MIN)
    log(settings_text(prob, MAXITER, POPSIZE, SEED))
    gen = []

    def cb(xk, convergence=None):
        gen.append(1)
        log(f"generation {len(gen)}: best so far " + fmt(prob.evaluate(prob.decode(xk))).replace("\n", " |"))

    res = differential_evolution(prob, prob.bounds, integrality=list(prob.integrality), maxiter=MAXITER, popsize=POPSIZE,
                                 workers=WORKERS, updating="deferred", seed=SEED, polish=False, callback=cb, tol=1e-3)
    log(f"search done: score {res.fun:.3f}, {res.nfev} evaluations")
    fine = replace(prob, mesh="fine")
    seen, rows = set(), []
    for i in res.population_energies.argsort():
        d = prob.decode(res.population[i])
        if d.label() in seen:
            continue
        seen.add(d.label())
        r = fine.evaluate(d, exact_voltage=True)
        r["ok"] = fine.limits_ok(r)
        rows.append(r)
        log("\n[fine mesh, exact voltage] " + fmt(r) + f"\n  all limits {'OK' if r['ok'] else 'VIOLATED'}")
        if len(rows) >= N_CHECK:
            break
    good = [r for r in rows if r["ok"]]
    if good:
        best = max(good, key=lambda r: min(r["sf"][k] for k in prob.objective_modes))
        log("\nBEST DESIGN THAT KEEPS ALL LIMITS ON THE FINE MESH:\n" + fmt(best))
    else:
        log("\nno design of the final population keeps all limits on the fine mesh: raise SEARCH_MARGIN or MAXITER")
    with open(os.path.join(OUT, "optimum.json"), "w") as f:
        json.dump([dict(design={k: v for k, v in asdict(r["design"]).items() if not callable(v)}, sf=r["sf"], V=r["V"], T_end=r["T_end"],
                        I=r["I"], L=r["L"], D_out=r["D_out"], length=r["length"], per_il=r["per_il"], limits_ok=r["ok"]) for r in rows],
                  f, indent=1, default=str)
    log("done")
