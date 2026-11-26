"""Design search (differential evolution): maximise the axial-gap safety factor at the target field.

Variables   n_layers, n_turns (integers), wire (round MR24 / flat 1.53 x 0.85), floss gap, interlayer thickness (all equal),
            sleeve thickness  ->  winding length and outer diameter follow from them
Fixed       bore, shell, materials, vf (from the base design), no prestress, field B_target
Constraints (penalties)
            charging voltage for B_target <= V_lim,  copper end temperature <= T_max,  outer diameter <= D_max,  length <= L_max
            the other failure modes at least as good as the reference design (lab coil): radial crushing, radial tension,
            fibre hoop, Cu break
Search on the coarse "wire" mesh with the voltage scaled from one pulse; the best designs are re-evaluated on the fine mesh with
the exact voltage (run_optimize.py).

ProfileProblem (interlayer profile t1, t2 ... t_last; objective = lowest safety factor of the objective modes) with HARD
lower limits for chosen modes (sf_min, default fibre hoop >= 1 and Cu >= 1).  The search mesh is coarser than the fine mesh and
slightly optimistic, so the limits are applied with a margin in the search (search_margin) and checked on the fine mesh afterwards.
settings_text() lists everything needed to reproduce a search (bounds, population, generations, seed).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import differential_evolution

from . import circuit, fem, field, safety
from .circuit import Circuit
from .geometry import Design, build_layout

WIRES = ("mr24", "flat_153x085")
OTHER = ("radial crushing", "radial tension", "fibre hoop", "Cu")


@dataclass
class Problem:
    base: Design
    circ: Circuit
    B: float = 45.0
    V_lim: float = 1900.0
    T_max: float = 250.0
    D_max: float = 40e-3
    L_max: float = 30e-3
    ref: dict = None                      # reference SFs of the other modes (lab coil, same mesh)
    mesh: str = "wire"
    t_eval: float = 60.0                  # s, time limit of one evaluation
    plasticity: str = "mises"             # yielding of the copper ("hoop": as in the thesis search, about 3x faster)
    # bounds: n_layers, n_turns, wire index, t_floss, t_interlayer, t_sleeve
    bounds: tuple = ((3, 10), (4, 16), (0, 1), (0.05e-3, 1.0e-3), (0.03e-3, 0.5e-3), (0.3e-3, 4.0e-3))

    def decode(self, x) -> Design:
        nl, nt, w = int(round(x[0])), int(round(x[1])), WIRES[int(round(x[2]))]
        return replace(self.base, n_layers=nl, n_turns=nt, wire=w, wire_w=None, wire_h=None, wire_edge_r=None,
                       wire_shape="round", t_floss=float(x[3]), t_interlayer=float(x[4]), t_sleeve=float(x[5]))

    def evaluate(self, d: Design, exact_voltage: bool = False) -> dict:
        lay = build_layout(d)
        cu = d.materials()["conductor"]
        kB = field.axis_field_per_amp(lay.r_layer, lay.z)
        I = self.B / kB
        L = field.total_inductance(lay.r_layer, lay.z, lay.a_eq)
        R20 = cu.resistivity * lay.wire_length / lay.cu_area
        hc = cu.density * lay.cu_area * lay.wire_length * cu.cp * self.circ.heat_scale
        sh = circuit.shell_rings(lay, d.t_shell, self.circ)
        mr = circuit.mr_turns(lay) if self.circ.magnetoresistance else None
        if exact_voltage:
            V = circuit.voltage_for_current(I, L, R20, cu.alpha, hc, self.circ, sh, mr)
        else:
            V = 2000.0 * I / circuit.run_pulse(L, R20, cu.alpha, hc, 2000.0, self.circ, sh, mr).I_peak
        p = circuit.run_pulse(L, R20, cu.alpha, hc, min(V, 3000.0), self.circ, sh, mr)
        forces = field.loop_forces(lay.r_layer, lay.z, lay.a_eq, I)
        fe = fem.solve(d, lay, forces["Fr"], forces["Fz"], mesh=self.mesh, plasticity=self.plasticity)
        sf = safety.safety_factors(d, fe)
        return dict(design=d, sf=sf, V=V, T_end=p.T_end, I=I, L=L, D_out=2 * lay.r_out, length=lay.length, kB=kB,
                    per_il=safety.per_interlayer(d, fe))

    def score(self, r) -> float:
        pen = 50 * max(0.0, r["V"] / self.V_lim - 1)
        pen += 10 * (max(0.0, r["T_end"] / self.T_max - 1) + max(0.0, r["D_out"] / self.D_max - 1) + max(0.0, r["length"] / self.L_max - 1))
        pen += 10 * sum(max(0.0, self.ref[k] / max(r["sf"][k], 1e-9) - 1) for k in OTHER)
        return -(min(r["sf"]["axial gap"], 10.0)) + pen

    def __call__(self, x) -> float:
        import signal

        def _timeout(signum, frame):
            raise TimeoutError
        old = signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(int(self.t_eval))                  # a stuck evaluation (e.g. a stiff pulse) counts as a bad design
        try:
            return self.score(self.evaluate(self.decode(x)))
        except Exception:
            return 1e3
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)


def run(problem: Problem, maxiter: int = 15, popsize: int = 10, workers: int = 2, seed: int = 1, log=print):
    hist = []

    def cb(xk, convergence=None):
        hist.append(np.array(xk)); log(f"  generation {len(hist)}: best so far {problem.decode(xk).label()}")

    res = differential_evolution(problem, problem.bounds, integrality=[True, True, True, False, False, False], maxiter=maxiter,
                                 popsize=popsize, workers=workers, updating="deferred", seed=seed, polish=False, callback=cb, tol=1e-3)
    return res


# ---- interlayer profile + hard limits ------------------------------------------------------------------------------------
ALL_MODES = ("axial gap", "radial crushing", "radial tension", "fibre hoop", "Cu")


def il_profile(nl, t1, t2, tl):
    """interlayer thicknesses: t1 = interlayer 1|2, then linear from t2 (interlayer 2|3) to tl (last interlayer)"""
    n = nl - 1
    if n <= 0:
        return ()
    if n == 1:
        return (float(t1),)
    return tuple(float(x) for x in np.concatenate([[t1], np.linspace(t2, tl, n - 1)]))


@dataclass
class ProfileProblem(Problem):
    """variables: n_layers, n_turns, t_floss, t_sleeve, t1, t2, t_last  (one wire type)"""
    wire: str = "mr24"
    objective_modes: tuple = ("axial gap", "radial crushing", "radial tension")
    sf_min: dict = None                   # hard lower limits, e.g. {"fibre hoop": 1.0, "Cu": 1.0}; None = no hard limit
    search_margin: float = 1.08           # the limits are multiplied by this factor on the (coarser) search mesh
    t_il_min: float = 0.03e-3             # thinnest interlayer that can be wound
    bounds: tuple = ((3, 10), (4, 16), (0.05e-3, 1.0e-3), (0.3e-3, 4.0e-3), (0.03e-3, 0.8e-3), (0.03e-3, 0.8e-3), (0.03e-3, 0.8e-3))
    integrality: tuple = (True, True, False, False, False, False, False)

    def __post_init__(self):
        lo = self.t_il_min
        self.bounds = tuple(b if i < 4 else (max(b[0], lo), max(b[1], lo * 1.01)) for i, b in enumerate(self.bounds))

    def decode(self, x) -> Design:
        nl, nt = int(round(x[0])), int(round(x[1]))
        return replace(self.base, n_layers=nl, n_turns=nt, wire=self.wire, wire_w=None, wire_h=None, wire_edge_r=None,
                       wire_shape="round", t_floss=float(x[2]), t_sleeve=float(x[3]), t_interlayer=il_profile(nl, x[4], x[5], x[6]))

    def limits_ok(self, r, margin=1.0) -> bool:
        return (r["V"] <= self.V_lim and r["T_end"] <= self.T_max and r["D_out"] <= self.D_max and r["length"] <= self.L_max
                and all(r["sf"][k] >= v * margin for k, v in (self.sf_min or {}).items()))

    def score(self, r) -> float:
        pen = 50 * max(0.0, r["V"] / self.V_lim - 1)
        pen += 10 * (max(0.0, r["T_end"] / self.T_max - 1) + max(0.0, r["D_out"] / self.D_max - 1) + max(0.0, r["length"] / self.L_max - 1))
        m = self.search_margin if self.mesh != "fine" else 1.0
        pen += 20 * sum(max(0.0, v * m / max(r["sf"][k], 1e-9) - 1) for k, v in (self.sf_min or {}).items())
        modes = self.objective_modes if self.sf_min else ALL_MODES
        sf = [min(r["sf"][k], 10.0) for k in modes]
        return -(min(sf) + 0.05 * float(np.mean(sf))) + pen        # small mean term separates designs with the same minimum


def settings_text(p: Problem, maxiter: int, popsize: int, seed: int) -> str:
    names = ("n_layers", "n_turns", "t_floss [mm]", "t_sleeve [mm]", "t_IL 1|2 [mm]", "t_IL 2|3 [mm]", "t_IL last [mm]")
    b = "; ".join(f"{n} {lo if i < 2 else lo*1e3:g} ... {hi if i < 2 else hi*1e3:g}" for i, (n, (lo, hi)) in enumerate(zip(names, p.bounds)))
    return (f"differential evolution (scipy, strategy best1bin, deferred updating, no polish): population {popsize} x {len(p.bounds)} "
            f"= {popsize*len(p.bounds)} designs, {maxiter} generations, seed {seed}, search mesh '{p.mesh}'\n"
            f"  variables and bounds: {b}\n"
            f"  limits: V <= {p.V_lim:.0f} V, T_end <= {p.T_max:.0f} K, outer diameter <= {p.D_max*1e3:.0f} mm, length <= {p.L_max*1e3:.0f} mm"
            + ("; hard limits (fine mesh): " + ", ".join(f"{k} >= {v:g}" for k, v in p.sf_min.items())
               + f" (x {p.search_margin:g} on the search mesh)" if getattr(p, "sf_min", None) else ""))
