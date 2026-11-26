coilsim 1.4.0 - GUI for the pulsed-coil model (thesis F. Huber, UZH)

Install (Python 3.9 or newer):
    pip install coilsim-1.4.0-py3-none-any.whl          (Windows: py -m pip install ...)

Start:
    coilsim-gui          single coil  (pages: Design & run, Materials, About)
    coilsim-dual-gui     two nested coils with coupled capacitor banks

The app opens in the browser at http://localhost:8501 and runs locally; stop it with Ctrl+C.
If the command is not found:  python -m coilsim.gui.launch   (add --dual for the two-coil app)

Defaults = measured lab coil: L_ext 2.8 uH, R_ext 13.7 mOhm, L_coil 21 uH, 6.9 mOhm at 77 K incl. 2.5 mOhm leads,
magnetoresistance on, shell eddy currents off, von Mises yielding of the copper.
Hoop-only yielding (Calculation tab) reproduces the tables of the thesis. Skin effect (Circuit tab) gives the best
match to the measured shots but is slower.
