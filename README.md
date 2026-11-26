# coilsim — model of pulsed coils

Written for the bachelor thesis *Mechanical analysis of a high magnetic field pulsed coil.

For a coil design you enter yourself, coilsim calculates:
- the capacitor-bank pulse I(t) with adiabatic copper heating, R(T), magnetoresistance, optional skin effect and shell eddy currents;
- the field and the Lorentz forces;
- the stresses and displacements, from an axisymmetric FE model with resolved wires, yielding copper and everything bonded;
- the safety factors of the failure modes: axial gap, radial crushing, radial tension, fibre hoop and copper break
  (lowest value and average over the critical part).

You can use it through a browser GUI or from Python scripts.

easiest way to install: pip install coilsim-1.4.0-py3-none-any.whl, then coilsim-gui (or coilsim-dual-gui for two coils). OR: change run_example.py for your own coil. 

## Default settings

The defaults reproduce the measured laboratory coil (6 layers × 10 turns, MR24 Cu-NbTi) best:

| | value | |
|---|---|---|
| L_ext, R_ext | 2.8 µH, 13.7 mΩ | measured (bank + cables) |
| L_coil | 21 µH | measured |
| R of the cold coil | 6.9 mΩ at 77 K, of which 2.5 mΩ leads | measured reading; sets the coil resistance and the start temperature |
| magnetoresistance | on (Kohler, copper) | |
| shell eddy currents | off | they make the fit worse |
| skin effect | on for the best match (≈1.2 % rms on the traces), off for speed | |
| copper yielding | von Mises (J2) | `plasticity="hoop"` uses only yielding in hoop direction

## Install

Python 3.9 or newer. In a terminal:

```
pip install coilsim-1.4.0-py3-none-any.whl
```

(On Windows `py -m pip install ...` if `pip` is not found.) From the source folder: `pip install .`

## Python quick start

```python
from coilsim import Design, evaluate, summary
r = evaluate(Design(), B=45.0)          # laboratory coil at 45 T, fine mesh, von Mises
print(summary(r))
```

## Package layout (`src/coilsim`)

| module | content |
|---|---|
| `geometry.py` | `Design` (inputs) and the wire layout |
| `materials.py`, `data/` | material tables (CSV) and homogenised composites; sources in `data/SOURCES.txt` |
| `field.py` | field, inductance and Lorentz forces from the ring sum |
| `circuit.py`, `skin.py` | RLC pulse with heating, R(T), magnetoresistance, shell eddy currents; skin/proximity effect |
| `fem.py`, `prestress.py` | axisymmetric FE solver; rest state (cool-down, shrink fit, winding tension, bolt preload) |
| `safety.py`, `damage.py`, `history.py` | safety factors; progressive damage; load history over a shot series |
| `model.py` | `evaluate()` and `summary()`: everything for one operating point |
| `dual.py` | two nested coils with coupled banks |
| `measured.py`, `fit.py` | measured shots; circuit fit, resistance check, effect comparison, calibration |
| `optimize.py` | design search (differential evolution) |
| `plots.py`, `gui/` | plots; Streamlit GUI |

## Start the GUI

```
coilsim-gui          (single coil)
coilsim-dual-gui     (two coils)
```

The app opens in your browser at http://localhost:8501 and runs on your own computer. To stop it, press Ctrl+C in the terminal. If the command is not found, use `python -m coilsim.gui.launch` (single coil) or `python -m coilsim.gui.launch --dual` instead.

### Page "Design & run" (inputs in the sidebar)

- **Operating point:**
  - the centre field B, the peak current I or the charging voltage V (the other two are calculated);
  - or the charging voltage V0 of a measured shot. Upload a CSV or TXT file with a time column and a current column, then choose the columns and their units. The measured current is drawn over the model pulse, and the difference is listed in the results text.
- **Geometry:**
  - layers and turns per layer;
  - the floss gap, or the winding length (the gap then follows from it);
  - the interlayers: one value, or one value per interlayer separated by commas, from inside to out;
  - bore, liner (inner reinforcement, with an optional Kapton film), sleeve and steel shell.
- **Wire:** one from the wire table, or a custom wire. Custom wires can be round, square (`rect`) or flat (width along z × height along r, with curved short sides), with any insulation thickness.
- **Materials:** conductor, the fibre of the interlayers/sleeve/liner, the fibre of the floss gaps, resin, fibre volume fraction, wire insulation and shell.
- **Circuit:**
  - C, L_ext, R_ext, the crowbar resistor and the start temperature;
  - magnetoresistance and shell eddy currents, each on or off;
  - skin effect (current diffusion inside the wires) on or off, with the number of filaments across the wire;
  - optionally the measured inductance and the measured 300 K resistance of the coil, which replace the computed values;
  - the measured coil resistance before / after a shot (start temperature, check of the end temperature).
- **Rest state (before the pulse):** all off by default.
  - cool-down 293 K → 77 K (switch); the thermal contractions of the chosen materials are shown below the switch and come from the material tables;
  - shrink fit of the shell: radial interference δ in µm;
  - winding tension of the interlayers in N per mm of winding length: one value, or one value per interlayer separated by commas;
  - winding tension of the sleeve in N per mm;
  - axial preload of the bolted end plates at assembly, in kN. The end-plate frame (bolts, plates, epoxy) sets how much of the preload is lost or added during cool-down and the pulse.

  With a rest state, the results also show the safety factors before the pulse.
- **Mesh:** "fine" is the reference mesh and takes about 1–2 minutes; "medium" and "coarse" are quicker.
- **Yielding of the copper:** von Mises (default) or in the hoop direction only (tables of the thesis).

The **geometry check** at the top updates at once. It shows the length, diameters, field per ampere, inductance and resistance, together with a cross-section sketch. **Run calculation** then gives:
- the current, field, voltage and temperatures;
- the safety factors, overall and per interlayer;
- all plots: pulse, field maps and profiles, forces, stresses along z and along r, interlayers and gaps, displacement and deformation.

**Download all results** saves a zip with the plots, the results text, the pulse CSV and the settings.

**Save / load settings** stores every input in a small JSON file. Use it to keep a design or to send it to someone else.

### Page "Materials"

The material values that come with coilsim are never changed. Your own values are stored in a folder of yours:
- by default `~/coilsim_data` (on Windows `C:\Users\<you>\coilsim_data`);
- set the environment variable `COILSIM_DATA` to use another folder.

How your rows combine with the shipped ones:
- a row of yours with the **same `key`** replaces the shipped row;
- a **new `key`** adds a material, which then appears in the drop-downs.

What you can do on the page:
- **Edit** the table directly, then **save to my materials**. The table is checked before it is saved.
- **Upload a CSV** with the same columns. Its rows are added, or replace rows with the same key.
- **Download** a table as a CSV.
- **Reset** a table to the shipped values.

Units are part of the column names, e.g. `E_GPa`, `Yt_MPa`, `contraction_pct`. The thermal contraction (293 K → 77 K, used by the cool-down) is in the columns `contraction_pct`, `contraction_along_pct` and `contraction_across_pct`. The sources of the shipped values are in `SOURCES.txt`, which is also shown on that page.

## Scripts (without GUI)

Each script in `examples/` has a SETTINGS block or command-line options explained at its top. Run them inside `examples/`.

| script | purpose |
|---|---|
| `run_example.py`, `run_example_7x8.py` | one coil at 45 T (lab coil / 8 × 7 flat-wire design), all results and plots |
| `run_verification.py` | FE, field and skin model against analytic solutions |
| `run_convergence.py`, `run_sensitivity.py` | mesh convergence; sensitivity to uncertain inputs |
| `run_preload.py` | bolt torque → preload (VDI 2230) → safety factors |
| `run_damage.py`, `run_history.py` | progressive damage; shot series and back-calculated strengths |
| `run_dual.py` | the lab coil inside an outer coil with a second bank |
| `run_optimize.py`, `run_optimize_profile.py` | design search |
| `fit_circuit.py` | fit L_ext / R_ext / start temperature to measured shots |
| `run_resistance.py` | check of the resistances after the shots (late readings) |
| `run_effects.py`, `run_calibrate*.py` | which effects reproduce the shots; fit of MR, eddy and heat factors |

`measurements/` holds the measured shots of the lab coil (`shots.csv`: file, V0, peak current, R before / after, late-reading check).
The `results_*` folders contain the outputs referred to in the thesis.

## Limits of the model

The model covers one axisymmetric solenoid:
- every layer has the same number of turns, and the turns of all layers sit at the same height;
- the whole coil uses one wire type;
- one fibre composite is used for the interlayers, sleeve and liner (the floss gaps can use another fibre);
- the steel shell is glued to the sleeve.

The mechanics is quasi-static at the peak current.

The skin-effect model has no heat conduction inside the wire (the filament temperatures are an upper bound for the hot spots)
and treats the wire as solid copper with the average resistivity of the Cu/NbTi cross-section.
The design search runs without the skin effect. The two-coil model has no skin effect.

The damage model is a small-strain, element-by-element model: it does not contain shear failure, the flow of crushed material into
the corners between round wires, or contact between the turns. It reports how far each gap has closed, not when two turns touch, and
the extent of the damage depends somewhat on the mesh.

## Update

With the virtual environment active: `pip install --force-reinstall --no-deps coilsim-1.4.0-py3-none-any.whl`, then start `coilsim-gui` again. Your own materials in `coilsim_data` are kept.
