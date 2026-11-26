"""coilsim: model of the LN2-cooled pulsed coil (everything bonded, yielding copper, optional prestress).

    geometry.py   design parameters -> radii of the layers, positions of the turns
    field.py      B field of the current rings, inductance, Lorentz forces
    circuit.py    capacitor-bank pulse with copper heating and R(T), magnetoresistance, shell eddy currents
    skin.py       skin effect: current diffusion inside the wires (filament model), forces of the real current distribution
    prestress.py  optional prestress: cool-down, shrink fit, winding tension, bolted end plates
    fem.py        axisymmetric (r, z) FE with the resolved wire, yielding copper, eigenstrains of the prestress
    safety.py     safety factors
    damage.py     optional progressive damage of the composite parts (cracks, crushing, fibre fracture)
    history.py    a series of shots with the plastic deformation of the copper carried from shot to shot
    model.py      evaluate(design): all of the above for one design
    dual.py       two nested coils with two coupled banks (outer coil around the inner one)
    measured.py   measured shot I(t): load, heat, compare
    fit.py        circuit fits and the comparison with measured shots (resistances, model variants, calibration)
    optimize.py   design search (differential evolution)
    plots.py      plots
    materials.py  material database (data/*.csv)
    gui/          browser GUI (coilsim-gui: single coil, coilsim-dual-gui: two coils)

Quick start:
    from coilsim import Design, evaluate, summary
    r = evaluate(Design(), B=45.0)        # laboratory coil at 45 T
    print(summary(r))
"""
from .geometry import Design, build_layout
from .model import evaluate, summary

__all__ = ["Design", "build_layout", "evaluate", "summary"]
__version__ = "1.4.0"
