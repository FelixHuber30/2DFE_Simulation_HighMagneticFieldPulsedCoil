"""Bolted end plates on the lab coil: bolt torque -> preload -> plate force at rest (77 K) and at the 45 T peak, safety factors.

Frame: 2 G10 plates (20 mm thick, 100 x 100 mm), 8 x M6 on a 30 mm bolt-circle radius, epoxy (Stycast) between plate and winding:
8 mm on one side, 2 mm on the other. The plates press on the epoxy, the epoxy on the winding ends.

    python run_preload.py
"""
import sys

from coilsim import Design, evaluate, summary
from coilsim.circuit import Circuit
from coilsim.prestress import Frame, Prestress

# =================================================== SETTINGS ===================================================================
B_TARGET = 45.0                      # T
TORQUES = (1.0, 3.0, 10.0)           # Nm per bolt
PLATE_CONTRACTION = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0071   # G-10 through the thickness, 293 -> 77 K: 0.0071
                                     # as in the thesis (4 K value); NIST G-10CR at 77 K: 0.00642  (python run_preload.py 0.00642)
if len(sys.argv) > 2:
    TORQUES = tuple(float(x) for x in sys.argv[2:])
COOLDOWN = True                      # cool-down 293 -> 77 K before the pulse

# bolts M6 (ISO metric coarse thread)
N_BOLTS = 8
P = 1.0e-3                           # m, pitch
D2 = 5.350e-3                        # m, flank diameter
AS = 20.1e-6                         # m^2, stress area
D_KM = (10.0e-3 + 6.4e-3) / 2        # m, friction diameter under the head (head 10 mm, hole 6.4 mm)
MU_G, MU_K = 0.14, 0.14              # thread / head friction (lightly oiled steel; dry stainless 0.2, lubricated 0.1)

FRAME = Frame(
    n_bolts=N_BOLTS, bolt_As=AS, bolt_E=200e9, bolt_contraction=0.0028,   # steel bolts, 293 -> 77 K
    bolt_circle=0.030,                                                    # m, bolt-circle RADIUS
    plate_t=0.020, plate_E=25e9, plate_G=6e9, plate_nu=0.3, plate_contraction=PLATE_CONTRACTION,   # G10, thickness 20 mm each
    blocks_t=8e-3 + 2e-3, blocks_E=4.5e9, blocks_contraction=0.01035,    # epoxy: 8 mm + 2 mm (only the sum enters)
)
DESIGN = Design()                    # lab coil
CIRCUIT = Circuit()                  # lab bank (fitted L_ext, R_ext), magnetoresistance + shell eddy currents on
# ==================================================================================================================================


def bolt_preload(T: float) -> float:
    """VDI 2230: T = F (0.16 P + 0.58 mu_G d2 + mu_K D_Km / 2)  ->  preload of ONE bolt [N]."""
    return T / (0.16 * P + 0.58 * MU_G * D2 + MU_K * D_KM / 2)


if __name__ == "__main__":
    from coilsim.geometry import build_layout
    lay = build_layout(DESIGN)
    K = FRAME.stiffness(lay.r_wi, lay.r_sleeve, lay.length)
    dth = FRAME.thermal_stretch(lay.length)
    print(f"frame stiffness K = {K/1e6:.1f} N/um, thermal stretch bolts - (plates + epoxy) on cool-down = {dth*1e6:.1f} um "
          f"(-> {K*dth/1e3:.1f} kN, without the coil's own contraction)\n")
    for T in TORQUES:
        F1 = bolt_preload(T)
        F0 = N_BOLTS * F1
        print(f"=== torque {T:.1f} Nm: {F1/1e3:.2f} kN per bolt ({F1/AS/1e6:.0f} MPa in the bolt), {F0/1e3:.1f} kN in total")
        r = evaluate(DESIGN, mesh="fine", B=B_TARGET, circ=CIRCUIT, ps=Prestress(F_axial=F0, cooldown=COOLDOWN, frame=FRAME), plasticity="hoop")   # as in the thesis
        print(summary(r) + "\n", flush=True)
