"""coilsim GUI (Streamlit).  Start with:  coilsim-gui      (or: streamlit run app.py)

Page "Design & run": geometry, wire, materials, circuit, operating point (B, I or V, or a measured shot), rest state -> run ->
results, safety factors and all plots, download as zip.   Page "Materials": edit / upload your own material data.
"""
from __future__ import annotations

import io
import json
import math
import os
import tempfile
import zipfile
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import coilsim.materials as M
from coilsim import field, plots
from coilsim.circuit import Circuit
from coilsim.geometry import Design, build_layout
from coilsim.measured import compare, comparison_text, shot_from_arrays
from coilsim.model import evaluate, summary
from coilsim.prestress import Frame, Prestress
from coilsim.damage import Damage
from coilsim.gui.matdb import merged_df, save_user_rows, user_path

st.set_page_config(page_title="coilsim", page_icon="🧲", layout="wide")
st.markdown("<style>section[data-testid='stSidebar'] {width: 420px !important;}</style>", unsafe_allow_html=True)

# ================================================= presets / defaults ===========================================================
LAB = dict(
    n_layers=6, n_turns=10, len_mode="floss gap", t_floss=0.2727, length=15.73, wire="mr24", w_shape="round", w_d=1.25, w_w=1.53,
    w_h=0.85, w_edge=0.85, w_ins=25.0, il="0.09", bore=5.5, liner=0.0, liner_kapton=0.0, sleeve=2.0, shell=2.5,
    conductor="cu_nbti", reinf="zylon", floss="(same as interlayers)", matrix="stycast1266", insulation="kapton", shell_mat="steel304",
    vf=0.70, C=1580.0, R_ext=13.7, L_ext=2.8, R_cb=50.0, T0=77.0, mr=True, mr_scale=1.0, eddy=False, rho_shell=0.5, shell_len=21.0,
    L_coil=21.0, R300=None, op="B", B=45.0, I=12.0, V=1800.0, cooldown=False, shrink=0.0, F_il="0", F_sleeve=0.0,
    preload=0.0, n_bolts=8, bolt_As=20.1, bolt_circle=30.0,
    plate_t=20.0, plate_E=25.0, epoxy_t=10.0, epoxy_E=4.5, plate_contr=0.71, mesh="fine", name="lab45",
    skin=False, skin_n=6, plasticity="mises", dmg=False, dmg_Yt=1.0, dmg_Yc=1.0, dmg_Xt=1.0, dmg_plateau=1.0, dmg_lock=25.0,
    dmg_crack=1.0,
    R_ref=6.9, T_ref=77.0, R_lead=2.5, R_before=0.0, R_after=0.0, R_from_ref=True, fit_L=False, fit_R=False, fit_T=True,
    o_layers=6, o_turns=16, o_wire="mr24", o_floss=0.2727, o_il="0.09", o_sleeve=2.0, o_shell=3.0, o_clear=0.5, o_conductor="cu_nbti",
    o_reinf="zylon", o_C=1580.0, o_Lext=2.0, o_Rext=15.0, o_Rcb=50.0, o_T0=77.0, o_mr=True, o_eddy=True, d_Vin=1500.0, d_Vout=2000.0,
    d_delay_mode="align", d_delay=1.0, d_B=0.0, d_at="load", d_name="dual")
C78 = dict(LAB, n_layers=8, n_turns=7, wire="flat_153x085", len_mode="winding length", length=12.5, t_floss=0.2057,
           il="0.275, 0.175, 0.23, 0.295, 0.25, 0.225, 0.175", bore=5.0, liner=0.175, liner_kapton=0.025, sleeve=0.5, shell=1.0,
           R_ext=13.7, L_ext=4.3, shell_len=None, L_coil=19.35, R300=45.17, name="coil7x8")
PRESETS = {"Lab coil (6 x 10, round MR24)": LAB, "8 x 7 coil (flat 1.53 x 0.85)": C78}
KEYS = list(LAB)


def set_state(values: dict):
    for k, v in values.items():
        if k in LAB:
            st.session_state[k] = v


if "init" not in st.session_state:
    set_state(LAB)
    st.session_state.init = True
for _k in KEYS:                      # keep the inputs when another page is shown (Streamlit drops the state of hidden widgets)
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]


def load_preset():
    set_state(PRESETS[st.session_state.preset])
    st.session_state.pop("result", None)


def load_settings_file():
    f = st.session_state.get("settings_file")
    if f is not None:
        try:
            set_state(json.loads(f.getvalue().decode("utf-8")))
            st.session_state.pop("result", None)
            st.session_state.settings_msg = ("ok", f"loaded {f.name}")
        except Exception as e:
            st.session_state.settings_msg = ("err", f"could not read {f.name}: {e}")


# ================================================= building the model inputs =====================================================
def parse_il(text: str):
    vals = [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
    if any(v <= 0 for v in vals):
        raise ValueError("interlayer thickness must be > 0")
    if not vals:
        raise ValueError("interlayer: give one value or one per interlayer")
    return vals[0] * 1e-3 if len(vals) == 1 else tuple(v * 1e-3 for v in vals)


def make_design(s) -> Design:
    wire = dict(wire=s["wire"]) if s["wire"] != "custom" else dict(
        wire=None, wire_shape=s["w_shape"], wire_d=s["w_d"] * 1e-3, t_ins=s["w_ins"] * 1e-6,
        wire_w=s["w_w"] * 1e-3 if s["w_shape"] == "flat" else None, wire_h=s["w_h"] * 1e-3 if s["w_shape"] == "flat" else None,
        wire_edge_r=s["w_edge"] * 1e-3 if s["w_shape"] == "flat" else None)
    base = Design(n_layers=int(s["n_layers"]), n_turns=int(s["n_turns"]), t_floss=s["t_floss"] * 1e-3, **wire,
                  t_interlayer=parse_il(s["il"]), bore_d=s["bore"] * 1e-3, t_liner=s["liner"] * 1e-3,
                  t_liner_kapton=s["liner_kapton"] * 1e-3, t_sleeve=s["sleeve"] * 1e-3, t_shell=s["shell"] * 1e-3, vf=s["vf"],
                  reinforcement=s["reinf"], floss=None if s["floss"].startswith("(") else s["floss"], conductor=s["conductor"],
                  shell_mat=s["shell_mat"], insulation=s["insulation"], matrix=s["matrix"])
    if s["len_mode"] == "winding length":
        d_z = base.wire_w + 2 * base.t_ins
        t_floss = s["length"] * 1e-3 / base.n_turns - d_z
        if t_floss <= 0:
            raise ValueError(f"winding length too short: {base.n_turns} turns of {d_z*1e3:.3f} mm need more than "
                             f"{base.n_turns*d_z*1e3:.2f} mm")
        base = replace(base, t_floss=t_floss)
    if base.t_floss < 0:
        raise ValueError("floss gap must be >= 0")
    return base


def make_circuit(s) -> Circuit:
    return Circuit(C=s["C"] * 1e-6, R_ext=s["R_ext"] * 1e-3, L_ext=s["L_ext"] * 1e-6, R_crowbar=s["R_cb"], T0=s["T0"],
                   magnetoresistance=s["mr"], mr_scale=float(s.get("mr_scale", 1.0)), shell_eddy=s["eddy"], rho_shell=s["rho_shell"] * 1e-6,
                   shell_length=s["shell_len"] * 1e-3 if s["shell_len"] else None,
                   L_coil=s["L_coil"] * 1e-6 if s["L_coil"] else None, R_coil_300=s["R300"] * 1e-3 if s["R300"] else None,
                   skin_effect=bool(s["skin"]), skin_n_sub=int(s["skin_n"]),
                   R_ref=s["R_ref"] * 1e-3 if s["R_ref"] else None, T_ref=s["T_ref"], R_lead=s["R_lead"] * 1e-3,
                   R_before=s["R_before"] * 1e-3 if s["R_before"] else None, R_after=s["R_after"] * 1e-3 if s["R_after"] else None,
                   R_from_ref=bool(s["R_from_ref"]))


def contraction_table(s) -> pd.DataFrame:
    """thermal contraction 293 -> 77 K (percent) of the materials chosen in the sidebar"""
    pc = lambda v: "–" if v is None else f"{v*100:.3g} %"
    rows = []
    cu = M.CONDUCTORS[s["conductor"]]
    rows.append(("conductor", s["conductor"], f"{pc(cu.c_t)} / {pc(cu.c_r)}"))
    fibres = [("interlayers etc.", s["reinf"])]
    if not s["floss"].startswith("(") and s["floss"] != s["reinf"]:
        fibres.append(("floss gaps", s["floss"]))
    for part, k in fibres:
        u = M._UD[k]
        rows.append((part, f"{k} + resin", f"{pc(u[3])} / {pc(u[4])}"))
    for part, table, k in (("resin (neat)", M.MATRICES, s["matrix"]), ("insulation", M.INSULATIONS, s["insulation"]),
                           ("shell", M.SHELLS, s["shell_mat"])):
        m = table[k]
        rows.append((part, k, f"{pc(m.c_t)} / {pc(m.c_r)}"))
    return pd.DataFrame(rows, columns=["part", "material", "along / across"])


def parse_tension(text, n_il: int, length: float):
    """N/mm (one value or one per interlayer) -> total hoop force per interlayer [N]"""
    vals = [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]
    if not vals:
        return 0.0
    if any(v < 0 for v in vals):
        raise ValueError("winding tension must be >= 0")
    if len(vals) == 1:
        return vals[0] * length * 1e3
    if len(vals) != n_il:
        raise ValueError(f"winding tension of the interlayers: give one value or {n_il} values (one per interlayer)")
    return tuple(v * length * 1e3 for v in vals)


def make_prestress(s, d=None, lay=None) -> Prestress:
    fr = Frame(n_bolts=int(s["n_bolts"]), bolt_As=s["bolt_As"] * 1e-6, bolt_circle=s["bolt_circle"] * 1e-3,
               plate_t=s["plate_t"] * 1e-3, plate_E=s["plate_E"] * 1e9, plate_G=s["plate_E"] * 1e9 * 6 / 25,
               blocks_t=s["epoxy_t"] * 1e-3, blocks_E=s["epoxy_E"] * 1e9, plate_contraction=s["plate_contr"] * 1e-2)
    if s["shrink"] > 0 and s["shell"] <= 0:
        raise ValueError("shrink fit needs a shell (shell thickness > 0)")
    if s["F_sleeve"] > 0 and s["sleeve"] <= 0:
        raise ValueError("sleeve tension needs a sleeve (sleeve thickness > 0)")
    length = lay.length if lay is not None else build_layout(d).length
    F_il = parse_tension(s["F_il"], int(s["n_layers"]) - 1, length)
    return Prestress(cooldown=bool(s["cooldown"]), shrink_fit=s["shrink"] * 1e-6, F_interlayer=F_il,
                     F_sleeve=s["F_sleeve"] * length * 1e3,
                     F_axial=s["preload"] * 1e3, frame=fr)


# ================================================= cross-section sketch ==========================================================
def sketch(d: Design, lay) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
    zl = 0.5 * lay.length * 1e3
    rect = lambda r0, r1, c, **kw: ax.add_patch(Rectangle((r0 * 1e3, -zl), (r1 - r0) * 1e3, 2 * zl, fc=c, ec="none", **kw))
    if d.t_liner:
        rect(lay.r_wi, lay.r_w1, "#9ecae1")
    rect(lay.r_w1, lay.r_wo, "#f4cccc")                                     # interlayers / floss (composite)
    rect(lay.r_wo, lay.r_sleeve, "#e6a5a5")
    rect(lay.r_sleeve, lay.r_out, "#9a9a9a")
    wz, wr = lay.d_z * 1e3, lay.d_tot * 1e3
    for rl in lay.r_layer * 1e3:
        for z in lay.z * 1e3:
            if d.wire_shape == "round":
                ax.add_patch(Circle((rl, z), 0.5 * wr, fc="#c87533", ec="#7a4310", lw=0.4))
            else:
                pad = min(0.45 * min(wz, wr), (d.wire_edge_r or 0) * 1e3 * 0.5) if d.wire_shape == "flat" else 0.02
                ax.add_patch(FancyBboxPatch((rl - 0.5 * wr + pad, z - 0.5 * wz + pad), wr - 2 * pad, wz - 2 * pad,
                                            boxstyle=f"round,pad={pad}", fc="#c87533", ec="#7a4310", lw=0.4))
    ax.axvline(lay.r_wi * 1e3, color="k", lw=0.8)
    ax.set_xlim(0, lay.r_out * 1e3 * 1.05); ax.set_ylim(-zl * 1.15, zl * 1.15); ax.set_aspect("equal")
    ax.set_xlabel("r (mm)"); ax.set_ylabel("z (mm)")
    ax.set_title("copper, composite (red), liner (blue), sleeve, shell (grey)", fontsize=7.5)
    return fig


# ================================================= page: design & run ============================================================
def page_run():
    s = st.session_state
    with st.sidebar:
        st.header("Inputs")
        c1, c2 = st.columns([3, 1])
        c1.selectbox("preset", list(PRESETS), key="preset", label_visibility="collapsed")
        c2.button("load", on_click=load_preset, help="fill all inputs with this preset")
        with st.expander("save / load settings"):
            snapshot = {k: s[k] for k in KEYS if k in s}
            st.download_button("download settings (.json)", json.dumps(snapshot, indent=1), file_name=f"{s['name']}_settings.json",
                               mime="application/json")
            st.file_uploader("load settings (.json)", type=["json"], key="settings_file", on_change=load_settings_file)
            msg = s.pop("settings_msg", None)
            if msg:
                (st.success if msg[0] == "ok" else st.error)(msg[1])
        st.text_input("name of the run (file names)", key="name")

        st.subheader("Operating point")
        st.radio("set", ["B", "I", "V", "measured shot"], key="op", horizontal=True,
                 captions=None, help="B: centre field; I: peak current; V: charging voltage; measured shot: V0 of an uploaded I(t)")
        if s["op"] == "B":
            st.number_input("B centre (T)", min_value=0.1, step=1.0, key="B")
        elif s["op"] == "I":
            st.number_input("I peak (kA)", min_value=0.01, step=0.5, key="I")
        elif s["op"] == "V":
            st.number_input("V charging (V)", min_value=1.0, step=50.0, key="V")
        shot_inputs()

        st.subheader("Geometry")
        c1, c2 = st.columns(2)
        c1.number_input("layers", min_value=1, max_value=40, step=1, key="n_layers")
        c2.number_input("turns per layer", min_value=1, max_value=200, step=1, key="n_turns")
        st.radio("axial spacing given by", ["floss gap", "winding length"], key="len_mode", horizontal=True)
        if s["len_mode"] == "floss gap":
            st.number_input("floss gap between turns (mm)", min_value=0.0, step=0.01, format="%.4f", key="t_floss")
        else:
            st.number_input("winding length (mm)", min_value=0.1, step=0.1, format="%.3f", key="length")
        st.text_input("interlayer thickness (mm): one value, or one per interlayer (inside -> out, comma separated)", key="il")
        c1, c2 = st.columns(2)
        c1.number_input("bore diameter (mm)", min_value=0.1, step=0.1, format="%.3f", key="bore")
        c2.number_input("sleeve (mm)", min_value=0.0, step=0.1, format="%.3f", key="sleeve")
        c1.number_input("liner, inner reinforcement (mm)", min_value=0.0, step=0.05, format="%.3f", key="liner")
        c2.number_input("Kapton film of the liner (mm)", min_value=0.0, step=0.005, format="%.3f", key="liner_kapton",
                        help="part of the liner thickness, on the bore side")
        c1.number_input("steel shell (mm)", min_value=0.0, step=0.1, format="%.3f", key="shell")

        st.subheader("Wire")
        if s.get("wire") not in list(M.WIRES) + ["custom"]:
            s["wire"] = "custom"
        st.selectbox("wire (data/wires.csv) or custom", list(M.WIRES) + ["custom"], key="wire")
        if s["wire"] == "custom":
            st.selectbox("shape", ["round", "rect", "flat"], key="w_shape",
                         help="rect = square of side d; flat = width along z x height along r, short sides curved")
            c1, c2 = st.columns(2)
            if s["w_shape"] in ("round", "rect"):
                c1.number_input("bare size d (mm)", min_value=0.01, step=0.05, format="%.3f", key="w_d")
            else:
                c1.number_input("width along z (mm)", min_value=0.01, step=0.05, format="%.3f", key="w_w")
                c2.number_input("height along r (mm)", min_value=0.01, step=0.05, format="%.3f", key="w_h")
                c1.number_input("edge radius (mm, >= height/2)", min_value=0.005, step=0.05, format="%.3f", key="w_edge")
            c2.number_input("insulation per side (µm)", min_value=0.0, step=5.0, key="w_ins")
        else:
            w = M.WIRES[s["wire"]]
            st.caption(f"{w['wire_shape']}, {w['wire_w']*1e3:.3g} x {w['wire_h']*1e3:.3g} mm, insulation {w['t_ins']*1e6:.0f} µm")

        st.subheader("Materials")
        for k, table, extra in (("conductor", M.CONDUCTORS, ()), ("reinf", M.FIBERS, ()), ("floss", M.FIBERS, ("(same as interlayers)",)),
                                ("matrix", M.MATRICES, ()), ("insulation", M.INSULATIONS, ()), ("shell_mat", M.SHELLS, ())):
            if s.get(k) not in list(extra) + list(table):         # a material that was removed from the tables
                s[k] = (list(extra) + list(table))[0]
        st.selectbox("conductor", list(M.CONDUCTORS), key="conductor", format_func=lambda k: f"{k} — {M.CONDUCTORS[k].name}")
        st.selectbox("fibre of interlayers, sleeve, liner", list(M.FIBERS), key="reinf", format_func=lambda k: f"{k} — {M.FIBERS[k].name}")
        st.selectbox("fibre of the floss gaps", ["(same as interlayers)"] + list(M.FIBERS), key="floss")
        c1, c2 = st.columns(2)
        c1.selectbox("resin", list(M.MATRICES), key="matrix")
        c2.number_input("fibre volume fraction", min_value=0.05, max_value=0.9, step=0.05, format="%.2f", key="vf")
        c1.selectbox("wire insulation", list(M.INSULATIONS), key="insulation")
        c2.selectbox("shell", list(M.SHELLS), key="shell_mat")

        st.subheader("Circuit")
        c1, c2 = st.columns(2)
        c1.number_input("C (µF)", min_value=1.0, step=10.0, key="C")
        c2.number_input("crowbar R (Ω)", min_value=0.0, step=1.0, key="R_cb")
        c1.number_input("L_ext (µH)", min_value=0.0, step=0.1, format="%.3f", key="L_ext")
        c2.number_input("R_ext (mΩ)", min_value=0.0, step=0.5, format="%.2f", key="R_ext")
        c1.number_input("start temperature (K)", min_value=4.0, step=1.0, key="T0",
                        help="used when no resistance before the shot is given (below)")
        c2.number_input("ρ shell (µΩ m)", min_value=0.01, step=0.05, key="rho_shell")
        c1.checkbox("magnetoresistance", key="mr")
        c2.checkbox("shell eddy currents", key="eddy")
        c1.number_input("MR factor (× NIST copper Kohler)", min_value=0.0, step=0.5, key="mr_scale", disabled=not s["mr"],
                        help="1 = Kohler fit for pure copper. Fits of the measured shots without the skin effect need ~5 "
                             "(the missing heating of the skin/proximity effect is then taken up by the magnetoresistance); "
                             "with the skin effect 1 is fine (MR hardly matters then).")
        c2.write("")
        c1.number_input("measured L_coil (µH), empty = computed", min_value=0.0, step=0.1, key="L_coil")
        c2.number_input("measured R_coil 300 K (mΩ), empty = computed", min_value=0.0, step=0.1, key="R300")
        c1.number_input("shell length (mm), empty = winding length", min_value=0.0, step=0.5, key="shell_len")
        with st.expander("measured coil resistance (start temperature)", expanded=bool(s.get("R_before"))):
            st.caption("From the resistance measured before the shot the start temperature follows with the R(T) of the conductor: "
                       "(R − R_leads) / (R_ref − R_leads) = f(T) / f(T_ref). It replaces the start temperature above. The resistance "
                       "after the shot is compared with the model's temperature at the end of the pulse.")
            c3, c4 = st.columns(2)
            c3.number_input("reference R_ref (mΩ), 0 = none", min_value=0.0, step=0.1, format="%.3f", key="R_ref",
                            help="resistance of the fully cooled coil (lab coil: 6.9 mΩ at 77 K, including 2.5 mΩ of leads)")
            c4.number_input("at T_ref (K)", min_value=4.0, step=1.0, key="T_ref")
            c3.number_input("leads / contacts in the measurement (mΩ)", min_value=0.0, step=0.1, format="%.3f", key="R_lead")
            c4.checkbox("coil resistance of the model from R_ref", key="R_from_ref",
                        help="the pulse model uses the measured R_ref at T_ref (minus the leads) instead of the resistance computed "
                             "from the wire length; recommended when R_ref is a reliable measurement")
            c3.number_input("R before the shot (mΩ), 0 = not measured", min_value=0.0, step=0.1, format="%.3f", key="R_before")
            c4.number_input("R after the shot (mΩ), 0 = not measured", min_value=0.0, step=0.1, format="%.3f", key="R_after")
            try:
                from coilsim.circuit import temperature_from_resistance
                a = M.CONDUCTORS[s["conductor"]].alpha
                msg = []
                if s["R_ref"] and s["R_before"]:
                    msg.append(f"start temperature {temperature_from_resistance(s['R_before']*1e-3, s['R_ref']*1e-3, s['T_ref'], a, s['R_lead']*1e-3):.1f} K")
                if s["R_ref"] and s["R_after"]:
                    msg.append(f"temperature after the shot {temperature_from_resistance(s['R_after']*1e-3, s['R_ref']*1e-3, s['T_ref'], a, s['R_lead']*1e-3):.1f} K")
                if msg:
                    st.caption(" · ".join(msg) + f" (conductor {s['conductor']}, ρ77/ρ293 from the material table)")
                elif s["R_before"] and not s["R_ref"]:
                    st.warning("give R_ref to convert the resistance into a temperature")
            except Exception as e:
                st.error(str(e))
        st.checkbox("skin effect: current diffusion inside the wires", key="skin",
                    help="Off: the current density is uniform in every wire. On: every wire is divided into filaments; "
                         "the pulse, the heating (eddy currents, hot spots), the centre field and the Lorentz forces follow from the "
                         "real current distribution. With the measured lab bank (2.8 µH, 13.7 mΩ), L_coil 21 µH and no shell eddy "
                         "currents this reproduces the measured shots within about 1.2 % (rms). Slower (about 10 s per pulse).")
        if s["skin"]:
            st.number_input("filaments across the wire", min_value=2, max_value=12, step=2, key="skin_n",
                            help="4: quick (eddy loss 6 % low), 6: default (3 % low), 8: accurate (1 % low) but slow")
            n_fil = int(s["n_layers"]) * int(s["n_turns"]) * int(s["skin_n"]) ** 2 // 2
            if n_fil > 2500:
                st.warning(f"about {n_fil} filaments: the pulse will take several minutes. Use fewer filaments across the wire.")

        st.subheader("Rest state (before the pulse)")
        st.caption("All off = the coil is free of stress before the pulse. Rest state and pulse are solved together.")
        st.checkbox("cool-down 293 K → 77 K (thermal contraction of every part)", key="cooldown")
        with st.expander("thermal contraction of the chosen materials (293 → 77 K)"):
            st.dataframe(contraction_table(s), hide_index=True, width="stretch")
            st.caption("along = hoop / fibre direction, across = radial and axial. Change the values on the page 'Materials' "
                       "(columns contraction_pct, contraction_along_pct, contraction_across_pct).")
        st.number_input("shrink fit of the shell: radial interference δ (µm)", min_value=0.0, step=5.0, key="shrink",
                        help="the inner radius of the shell is smaller than the outer radius of the sleeve by δ")
        st.text_input("winding tension of the interlayers (N per mm of winding length): one value, or one per interlayer "
                      "(inside → out, comma separated)", key="F_il",
                      help="hoop force with which the interlayer is wound, divided by the winding length; 0 = off")
        c1, c2 = st.columns(2)
        c1.number_input("winding tension of the sleeve (N per mm)", min_value=0.0, step=5.0, key="F_sleeve")
        c2.number_input("axial preload at assembly (kN), 0 = off", min_value=0.0, step=1.0, key="preload",
                        help="total force of the bolted end plates at room temperature")
        with st.expander("end-plate frame (sets how the preload changes in the pulse)"):
            c1, c2 = st.columns(2)
            c1.number_input("bolts", min_value=1, step=1, key="n_bolts")
            c2.number_input("bolt stress area (mm²)", min_value=1.0, step=1.0, key="bolt_As", help="M6: 20.1, M8: 36.6")
            c1.number_input("bolt-circle radius (mm)", min_value=1.0, step=1.0, key="bolt_circle")
            c2.number_input("plate thickness, each (mm)", min_value=1.0, step=1.0, key="plate_t")
            c1.number_input("plate E (GPa)", min_value=1.0, step=1.0, key="plate_E", help="G-10: 25")
            c2.number_input("epoxy between plates and coil, both sides (mm)", min_value=0.0, step=1.0, key="epoxy_t")
            c1.number_input("epoxy E (GPa)", min_value=0.1, step=0.5, key="epoxy_E")
            c2.number_input("plate contraction 293 → 77 K (%)", min_value=0.0, step=0.01, format="%.3f", key="plate_contr",
                            help="through the thickness. 0.71 was used in the thesis (that is the 4 K value); the NIST fit for "
                                 "G-10CR gives 0.642 % at 77 K")

        st.subheader("Calculation")
        st.radio("mesh", ["fine", "medium", "wire"], key="mesh", horizontal=True,
                 format_func=lambda m: {"fine": "fine (reference, ~1–2 min)", "medium": "medium", "wire": "coarse (quick preview)"}[m])
        st.radio("yielding of the copper", ["hoop", "mises"], key="plasticity", horizontal=True,
                 format_func=lambda m: "hoop direction only (thesis tables)" if m == "hoop" else "von Mises (all directions, default)",
                 help="hoop: the measured tensile curve acts in the hoop direction, the other directions stay elastic. von Mises: "
                      "J2 deformation theory with the same curve; the axial compression and the hoop tension yield the copper "
                      "together. Slower (about 3 x).")
        st.checkbox("progressive damage of the composites", key="dmg",
                    help="Off: the composites stay elastic and bonded; a safety factor below 1 only marks where the strength is "
                         "exceeded. On: elements beyond their strength crack (transverse tension), crush (transverse compression: the "
                         "stress stays at a plateau until the material is compacted) or lose their fibres (hoop tension), and the "
                         "model is solved again until nothing changes. The load moves to the neighbours; the closure of every floss "
                         "gap is reported. 10 to 100 x slower: use the coarse or medium mesh first.")
        if s["dmg"]:
            with st.expander("damage settings", expanded=False):
                c1, c2, c3 = st.columns(3)
                c1.number_input("Y_t x", min_value=0.05, step=0.1, format="%.2f", key="dmg_Yt",
                                help="factor on the transverse tensile strength of the database")
                c2.number_input("Y_c x", min_value=0.05, step=0.1, format="%.2f", key="dmg_Yc",
                                help="factor on the transverse compressive strength (crushing)")
                c3.number_input("X_t x", min_value=0.05, step=0.1, format="%.2f", key="dmg_Xt", help="factor on the fibre strength")
                c1.number_input("crush plateau (x Y_c)", min_value=0.1, max_value=1.0, step=0.1, format="%.2f", key="dmg_plateau",
                                help="stress carried while the composite crushes, as a fraction of Y_c")
                c2.number_input("compaction strain (%)", min_value=1.0, max_value=60.0, step=5.0, key="dmg_lock",
                                help="compressive strain at which the crushed composite is compacted and stops softening")
                c3.number_input("stiffness left after a crack (%)", min_value=0.1, max_value=50.0, step=0.5, key="dmg_crack",
                                help="across a crack and in shear; the same for broken fibres along the hoop direction")

    # ---------------- main area ----------------
    st.title("coilsim — pulsed coil model")
    try:
        d = make_design(s)
        lay = build_layout(d)
        circ = make_circuit(s)
        ps = make_prestress(s, d, lay)
        kB = field.axis_field_per_amp(lay.r_layer, lay.z)
        L_calc = field.total_inductance(lay.r_layer, lay.z, lay.a_eq)
        cu = d.materials()["conductor"]
        R20 = cu.resistivity * lay.wire_length / lay.cu_area
        ok = True
    except Exception as e:
        st.error(f"input problem: {e}")
        ok = False
    if ok:
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.subheader("Geometry check")
            st.markdown(f"**{d.label()}**")
            g = pd.DataFrame({
                "": ["turns", "winding length", "floss gap", "winding inner / outer diameter", "outer diameter (sleeve / shell)",
                     "field per ampere B/I", "inductance (computed)", "R coil 293 K (computed)", "wire length", "copper area"],
                "value": [f"{lay.n_layers * lay.n_turns}", f"{lay.length*1e3:.3f} mm", f"{d.t_floss*1e3:.4f} mm",
                          f"{2*lay.r_w1*1e3:.2f} / {2*lay.r_wo*1e3:.2f} mm", f"{2*lay.r_sleeve*1e3:.2f} / {2*lay.r_out*1e3:.2f} mm",
                          f"{kB*1e3:.4f} mT/A", f"{L_calc*1e6:.2f} µH" + (f" (measured {s['L_coil']:.2f} µH used)" if s["L_coil"] else ""),
                          f"{R20*1e3:.2f} mΩ" + (f" (measured {s['R300']:.2f} mΩ at 300 K used)" if s["R300"] else ""),
                          f"{lay.wire_length:.2f} m", f"{lay.cu_area*1e6:.3f} mm²"]})
            st.dataframe(g, hide_index=True, width="stretch")
            if s["op"] == "B":
                st.caption(f"B = {s['B']:.2f} T needs I = {s['B']/kB/1e3:.2f} kA; the voltage is solved from the circuit.")
            elif s["op"] == "I":
                st.caption(f"I = {s['I']:.2f} kA gives B = {s['I']*1e3*kB:.2f} T; the voltage is solved from the circuit.")
            if ps.active:
                msg = "rest state: " + ps.label()
                F = ps.F_interlayer
                if lay.n_layers > 1 and (F and not isinstance(F, (int, float)) or (isinstance(F, (int, float)) and F > 0)):
                    Fs = [F] * (lay.n_layers - 1) if isinstance(F, (int, float)) else list(F)
                    sig = [f / (t * lay.length) / 1e6 for f, t in zip(Fs, d.interlayers())]
                    Xt = d.materials()["interlayer"].Xt
                    msg += "  ·  initial hoop stress of the interlayers: " + " / ".join(f"{x:.0f}" for x in sig) + " MPa"
                    if Xt and max(sig) > 0.5 * Xt / 1e6:
                        st.warning(f"The winding tension gives up to {max(sig):.0f} MPa in an interlayer, more than half of its "
                                   f"fibre strength ({Xt/1e6:.0f} MPa). Check the value.")
                st.caption(msg)
        with c2:
            fig = sketch(d, lay)
            st.pyplot(fig, width="stretch"); plt.close(fig)

        shot = s.get("shot_obj")
        if s["op"] == "measured shot" and shot is None:
            st.warning("operating point 'measured shot': upload a shot file in the sidebar first.")
        if st.button("▶  Run calculation", type="primary", disabled=(s["op"] == "measured shot" and shot is None)):
            run(d, circ, ps, shot)
    show_result()


def shot_inputs():
    s = st.session_state
    with st.expander("measured shot I(t) (optional)", expanded=s["op"] == "measured shot"):
        f = st.file_uploader("CSV / TXT with time and current columns", type=["csv", "txt", "dat"], key="shot_file")
        if f is None:
            s["shot_obj"] = None
            return
        hdr = st.checkbox("first row is a header", value=True, key="shot_hdr")
        try:
            df = pd.read_csv(io.BytesIO(f.getvalue()), sep=None, engine="python", header=0 if hdr else None)
            df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all", axis=1).dropna()
            cols = [str(c) for c in df.columns]
            df.columns = cols
            c1, c2 = st.columns(2)
            tc = c1.selectbox("time column", cols, index=0, key="shot_tc")
            guess = next((i for i, c in enumerate(cols) if c.strip().lower().startswith("i") or "curr" in c.lower()), min(1, len(cols) - 1))
            ic = c2.selectbox("current column", cols, index=guess, key="shot_ic")
            tu = c1.selectbox("time unit", ["s", "ms", "µs"], key="shot_tu")
            iu = c2.selectbox("current unit", ["A", "kA"], key="shot_iu")
            V0 = c1.number_input("charging voltage V0 of this shot (V)", min_value=1.0, value=1800.0, step=10.0, key="shot_V0")
            thr = c2.number_input("start threshold (A)", min_value=0.0, value=200.0, step=50.0, key="shot_thr")
            tmax = c1.number_input("keep after the start (ms)", min_value=0.05, value=1.2, step=0.1, key="shot_tmax")
            t = df[tc].to_numpy() * {"s": 1.0, "ms": 1e-3, "µs": 1e-6}[tu]
            I = df[ic].to_numpy() * {"A": 1.0, "kA": 1e3}[iu]
            shot = shot_from_arrays(t, I, V0, thr, tmax * 1e-3, name=f"measured ({f.name}, {V0:.0f} V)")
            s["shot_obj"] = shot
            st.caption(f"peak {shot.I_peak/1e3:.2f} kA at {shot.t_peak*1e3:.3f} ms, end {shot.t_end*1e3:.3f} ms")
            st.line_chart(pd.DataFrame({"I (kA)": shot.I / 1e3}, index=pd.Index(shot.t * 1e3, name="t (ms)")), height=150)
            fit_block(shot)
        except Exception as e:
            s["shot_obj"] = None
            st.error(f"could not read the shot: {e}")


def _apply_fit():
    s = st.session_state
    f = s.get("fit_result")
    if not f:
        return
    s["L_ext"], s["R_ext"] = round(f["L_ext"] * 1e6, 4), round(f["R_ext"] * 1e3, 3)
    if f.get("T0") is not None:
        s["T0"], s["R_before"] = round(f["T0"], 2), 0.0
    s["fit_applied"] = True


def fit_block(shot):
    """fit L_ext, R_ext (and the start temperature) of the circuit to the uploaded shot"""
    s = st.session_state
    st.markdown("**Fit the circuit to this shot**")
    c1, c2, c3 = st.columns(3)
    c1.checkbox("L_ext", key="fit_L"); c2.checkbox("R_ext", key="fit_R"); c3.checkbox("start temperature", key="fit_T")
    if s["fit_T"] and s["fit_R"]:
        st.caption("Start temperature and R_ext can hardly be told apart from one trace (a colder coil with more external "
                   "resistance gives nearly the same pulse): fix one of them, e.g. R_ext at the measured bank resistance.")
    if s["fit_T"] and s.get("R_before"):
        st.caption("The resistance before the shot is given: the fitted start temperature is compared with it, and replaces it "
                   "when applied.")
    if st.button("fit", disabled=not (s["fit_L"] or s["fit_R"] or s["fit_T"])):
        try:
            from coilsim.fit import fit_circuit, fit_text
            d = make_design(s)
            c = make_circuit(s)
            shot.R_before = c.R_before; shot.R_after = c.R_after
            with st.spinner("fitting (each step is one pulse, about 10–60 s; with the skin effect several minutes) …"):
                f = fit_circuit(d, [shot], c, log=None, fit_T0=bool(s["fit_T"]), fit_R_ext=bool(s["fit_R"]), fit_L_ext=bool(s["fit_L"]))
            s["fit_result"] = dict(L_ext=f["L_ext"], R_ext=f["R_ext"], T0=f["T0"], text=fit_text(f))
            s["fit_applied"] = False
        except Exception as e:
            st.error(f"fit failed: {e}")
    fr = s.get("fit_result")
    if fr:
        st.code(fr["text"], language=None)
        st.button("apply the fitted values to the circuit", on_click=_apply_fit, disabled=bool(s.get("fit_applied")))
    if s.get("R_before") and s.get("R_after") and s.get("R_ref"):
        st.markdown("**Check the resistance measured after the shot**")
        st.caption("The end of the pulse is computed from the MEASURED current (adiabatic heating with magnetoresistance, start "
                   "temperature from R before). A reading taken some time after the pulse is too low because the coil has already "
                   "cooled. For the 6×10 coil the good readings lie between about −3 % and +8 % of the model; a value clearly below "
                   "that of the neighbouring shots was probably taken late (examples/run_resistance.py checks a whole series).")
        if st.button("check R after"):
            try:
                from coilsim.fit import resistance_check
                c = make_circuit(s)
                shot.R_before = c.R_before; shot.R_after = c.R_after
                r = resistance_check(make_design(s), [shot], c)["rows"][0]
                s["r_check"] = (f"start {r['T0']:.1f} K (from R before {r['R_before']*1e3:.2f} mΩ) → end of the pulse {r['T_end']:.1f} K, "
                                f"model R right after the pulse {r['R_end']*1e3:.2f} mΩ; measured {r['R_after']*1e3:.2f} mΩ "
                                f"({r['d']*100:+.1f} %); the measured value corresponds to a start at "
                                + (f"{r['T0_from_after']:.1f} K" if r.get("T0_from_after") else "–"))
            except Exception as e:
                st.error(f"check failed: {e}")
        if s.get("r_check"):
            st.info(s["r_check"])


# ================================================= run and results ===============================================================
GROUPS = [("Damage", ["damage"]), ("Pulse", ["pulse"]), ("Skin effect", ["skin"]), ("Field", ["field", "field_profiles"]), ("Forces", ["forces"]),
          ("Stress along z", ["z_axial", "z_radial", "z_hoop"]), ("Stress along r", ["r_axial", "r_radial", "r_hoop"]),
          ("Interlayers & gaps", ["interlayers_z", "gaps_r"]),
          ("Displacement", ["deformation", "displacement_lines", "displacement"])]
MODES = ["axial gap", "radial crushing", "radial tension", "fibre hoop", "Cu", "Cu yield"]


def run(d, circ, ps, shot):
    s = st.session_state
    B = V = None
    if s["op"] == "B":
        B = s["B"]
    elif s["op"] == "I":
        lay = build_layout(d)
        B = s["I"] * 1e3 * field.axis_field_per_amp(lay.r_layer, lay.z)
    else:
        V = s["V"] if s["op"] == "V" else shot.V0
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s["name"]) or "coil"
    with st.status("running …", expanded=True) as status:
        st.write("pulse, operating point, Lorentz forces and FE stresses (fine mesh: about 1–2 minutes; with damage much longer) …")
        try:
            dmg = (Damage(scale_Yt=s["dmg_Yt"], scale_Yc=s["dmg_Yc"], scale_Xt=s["dmg_Xt"], crush_plateau=s["dmg_plateau"],
                          crush_lock=s["dmg_lock"] / 100, d_tension=s["dmg_crack"] / 100, d_fibre=s["dmg_crack"] / 100)
                   if s["dmg"] else None)
            r = evaluate(d, mesh=s["mesh"], B=B, V=V, circ=circ, ps=ps, plasticity=s["plasticity"], damage=dmg)
        except Exception as e:
            status.update(label="calculation failed", state="error")
            st.exception(e)
            return
        st.write("plots …")
        tmp = tempfile.mkdtemp(prefix="coilsim_")
        prefix = os.path.join(tmp, name)
        plots.plot_all(r, prefix)
        text = summary(r)
        if shot is not None:
            plots.plot_pulse(r, prefix, measured=shot)
            text += "\n" + comparison_text(compare(r["pulse"], shot))
        text += ("\n\nper interlayer (1 = innermost): (crushing SF, tension SF)\n"
                 + "\n".join(f"  IL {i+1}|{i+2}: {c:.3f}, {t:.3f}" for i, (c, t) in enumerate(r["per_il"])))
        p = r["pulse"]
        csv = io.StringIO()
        np.savetxt(csv, np.column_stack([p.t, p.I, r["kB"] * p.I, p.T, p.R]), delimiter=",",
                   header="t [s], I [A], B_centre [T], T_copper [K], R_coil [Ohm]", comments="")
        imgs = {}
        for fn in sorted(os.listdir(tmp)):
            if fn.endswith(".png"):
                imgs[fn[len(name) + 1:-4]] = open(os.path.join(tmp, fn), "rb").read()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{name}/{name}_results.txt", text + "\n")
            z.writestr(f"{name}/{name}_pulse.csv", csv.getvalue())
            z.writestr(f"{name}/{name}_settings.json", json.dumps({k: s[k] for k in KEYS if k in s}, indent=1))
            for k, b in imgs.items():
                z.writestr(f"{name}/{name}_{k}.png", b)
        s["result"] = dict(name=name, text=text, imgs=imgs, zip=buf.getvalue(), sf=r["sf"], per_il=r["per_il"],
                           I=r["I"], B=r["B"], V=r["V"], T_peak=p.T_peak, T_end=p.T_end, L=r["L"],
                           R20=r["R20"], eps_p=r["eps_p"], F_rest=r.get("F_plate_rest") if ps.F_axial else None, F_pulse=r.get("F_plate"),
                           sf_rest=r.get("sf_rest"), ps_label=ps.label() if ps.active else None,
                           label=d.label(), mesh={"fine": "fine", "medium": "medium", "wire": "coarse"}[s["mesh"]],
                           B_fail=r["B_fail"], plasticity=r["plasticity"], skin=skin_numbers(r),
                           damage_text=r.get("damage_text"), damage_text_rest=r.get("damage_text_rest"),
                           damage_sum=r.get("damage_summary"), damage_label=r["damage"].label() if r.get("damage") else None)
        status.update(label="done", state="complete", expanded=False)


def skin_numbers(r):
    sk = r.get("skin")
    if sk is None:
        return None
    return dict(J_ratio=sk.J_ratio, kB_peak=sk.kB_peak, kB_uniform=sk.kB_uniform, E_coil=sk.E_coil, E_eddy=max(sk.E_coil - sk.E_dc, 0.0),
                E_shell=sk.E_shell, T_turn=float(np.nanmax(np.nanmean(sk.T_sub, axis=(2, 3)))), T_fil=float(np.nanmax(sk.T_sub)),
                n=f"{sk.fil.ns_r} x {sk.fil.ns_z}")


def show_result():
    res = st.session_state.get("result")
    if not res:
        return
    st.divider()
    st.subheader(f"Results — {res['label']}  ({res['mesh']} mesh)")
    c = st.columns(3)
    c[0].metric("peak current", f"{res['I']/1e3:.2f} kA")
    c[1].metric("centre field", f"{res['B']:.2f} T")
    c[2].metric("charging voltage", f"{res['V']:.0f} V")
    c = st.columns(3)
    c[0].metric("copper temperature peak / end", f"{res['T_peak']:.0f} / {res['T_end']:.0f} K")
    c[1].metric("coil inductance used", f"{res['L']*1e6:.2f} µH")
    c[2].metric("max plastic strain of the copper", f"{res['eps_p']*100:.2f} %")
    if res["T_end"] > 293.0:
        st.warning(f"The copper ends at {res['T_end']:.0f} K. The resistance law of the model is meant for 77–293 K, and the insulation "
                   "and the resin may not survive this temperature: the pulse is too hard for this coil.")
    sk = res.get("skin")
    if sk:
        c = st.columns(3)
        c[0].metric("largest / mean current density at the peak", f"{sk['J_ratio']:.2f}")
        c[1].metric("hottest turn / filament at the end", f"{sk['T_turn']:.0f} / {sk['T_fil']:.0f} K")
        c[2].metric("heat in the wires, of which eddy currents", f"{sk['E_coil']:.0f} / {sk['E_eddy']:.0f} J")
        st.caption(f"skin effect on ({sk['n']} filaments per wire): field per ampere at the peak {sk['kB_peak']*1e3:.3f} mT/A "
                   f"(uniform current, no shell currents: {sk['kB_uniform']*1e3:.3f}); heat in the shell {sk['E_shell']:.0f} J. "
                   "The filament temperature is adiabatic (no heat conduction inside the wire): an upper bound for the hot spot.")
        if sk["T_turn"] > 293.0:
            st.warning(f"The hottest turn ends at {sk['T_turn']:.0f} K, above room temperature.")
    if res.get("plasticity") == "mises":
        st.caption("copper: von Mises yielding; the plastic strain shown is the equivalent plastic strain.")
    if res.get("ps_label"):
        st.caption("rest state: " + res["ps_label"])
    if res["F_rest"] is not None:
        st.caption(f"end plates: {res['F_rest']/1e3:.2f} kN before the pulse -> {res['F_pulse']/1e3:.2f} kN at the peak"
                   + (" (plates lifted off)" if res["F_pulse"] <= 0 else ""))
    if res.get("damage_text"):
        ds = res["damage_sum"]
        gr = ds["gap_closure_rel"]
        c = st.columns(3)
        c[0].metric("largest closure of a floss gap", f"{np.nanmax(gr)*100:.0f} % of the gap")
        c[1].metric("floss-gap elements crushed", f"{ds['gaps_crushed_z']} of {ds['gap_elements']}")
        c[2].metric("elements with broken fibres", f"{ds['fibre_elements']}")
        if not ds["converged"]:
            st.warning("The damage iteration did not converge: the damage pattern is not final. Try the medium mesh or a smaller load.")
        st.markdown("**Progressive damage** — " + res["damage_label"])
        st.code((("before the pulse:\n" + res["damage_text_rest"] + "\nat the peak:\n") if res.get("damage_text_rest") else "")
                + res["damage_text"], language=None)
        st.caption("With damage, the safety factors below are those of the damaged coil: crushed elements carry the plateau stress, "
                   "cracked elements carry (almost) nothing, so failed parts can show SF ≈ 1 or above. The damage list and the gap "
                   "closures are the result to read. Compacted gaps (closure at the compaction strain) are where the turns approach "
                   "each other; whether they touch depends on flow of the crushed material, which the model does not contain.")
    c1, c2 = st.columns([1, 1])
    modes = [k for k in res["sf"] if k != "Cu yield"]
    sf = pd.DataFrame({"failure mode": [("Cu (copper break)" if k == "Cu" else k) for k in modes],
                       "safety factor": [f"{res['sf'][k]:.3f}" for k in modes]})
    sf["status"] = ["OK" if res["sf"][k] >= 1 else "FAILS" for k in modes]
    bf = res.get("B_fail") or {}
    fb = lambda v: "at rest" if v == 0 else "–" if not math.isfinite(v) else f"{v:.1f} T"
    sf.insert(2, "field at SF = 1", [fb(bf.get(k, float("inf"))) for k in modes])
    if res.get("sf_rest"):
        fr = lambda v: "– (not loaded)" if not math.isfinite(v) or v > 999 else f"{v:.3f}"
        sf.insert(1, "before the pulse", [fr(res["sf_rest"][k]) for k in modes])
        sf = sf.rename(columns={"safety factor": "at the peak"})
        sf["status"] = ["OK" if min(res["sf"][k], res["sf_rest"][k]) >= 1 else "FAILS" for k in modes]
    color = lambda v: "color: #b00020; font-weight: 600" if v == "FAILS" else "color: #1b7f3b"
    c1.markdown("**Safety factors** (≥ 1 holds)" if res.get("sf_rest") else "**Safety factors at the peak current** (≥ 1 holds)")
    c1.dataframe(sf.style.map(color, subset=["status"]), hide_index=True, width="stretch")
    f3 = lambda v: "– (not loaded)" if not math.isfinite(v) else f"{v:.3f}"
    il = pd.DataFrame([(f"IL {i+1}|{i+2}", f3(cr), f3(te)) for i, (cr, te) in enumerate(res["per_il"])],
                      columns=["interlayer", "crushing SF", "tension SF"])
    c2.markdown("**Per interlayer** (1 = innermost)" + (" — database strengths" if res.get("damage_text") else ""))
    c2.dataframe(il, hide_index=True, width="stretch")
    st.caption("The copper is allowed to yield (modelled with its hardening law); the yield margin is listed in the results text only. "
               "'Field at SF = 1' is an estimate: the Lorentz stresses grow with B², so B_fail = B √SF (with a rest state only the "
               "pulse part is scaled). A safety factor is only as good as the strength behind it: the transverse strengths of the "
               "Zylon composite are extrapolated values and conservative (the lab coil survived 45 T).")
    st.download_button("⬇  download all results (zip: plots, results text, pulse CSV, settings)", res["zip"],
                       file_name=f"{res['name']}_results.zip", mime="application/zip")
    with st.expander("results text"):
        st.code(res["text"], language=None)
    groups = [(g, keys) for g, keys in GROUPS if any(k in res["imgs"] for k in keys)]
    tabs = st.tabs([g for g, _ in groups])
    for tab, (_, keys) in zip(tabs, groups):
        with tab:
            for k in keys:
                if k in res["imgs"]:
                    st.image(res["imgs"][k], width="stretch")


# ================================================= page: materials ===============================================================
HELP = {
    "conductors.csv": "E_GPa, nu; hardening law either yield_MPa + hardening_GPa (bilinear) or yield_points_MPa + slopes_GPa "
                      "(multilinear, space-separated, same count); elong_break_pct; density_kg_m3; rho293_nOhm_m; rho77_over_rho293; "
                      "cp293_J_kgK; contraction_pct (293 -> 77 K).",
    "fibres.csv": "fibre: E1_GPa (along), E2_GPa (across), nu12, strength_GPa, G23_GPa; composite: eta_t (strength efficiency), "
                  "Yt_MPa / Yc_MPa (transverse tension / compression of the UD composite), contraction_along_pct / _across_pct.",
    "other.csv": "role = matrix (resin), insulation or shell; E_GPa, nu, contraction_pct (and contraction_across_pct).",
    "wires.csv": "shape = round | rect | flat; width_mm (along z), height_mm (along r), edge_radius_mm (flat: radius of the short "
                 "sides, >= height/2), t_ins_um (insulation per side).",
}


# ================================================= page: two coils ================================================================
def make_outer(s, inner: Design) -> Design:
    from coilsim.dual import outer_design
    d = Design(n_layers=int(s["o_layers"]), n_turns=int(s["o_turns"]), wire=s["o_wire"], t_floss=s["o_floss"] * 1e-3,
               t_interlayer=parse_il(s["o_il"]), t_sleeve=s["o_sleeve"] * 1e-3, t_shell=s["o_shell"] * 1e-3, vf=s["vf"],
               reinforcement=s["o_reinf"], conductor=s["o_conductor"], shell_mat=s["shell_mat"], insulation=s["insulation"],
               matrix=s["matrix"])
    return outer_design(inner, d, s["o_clear"] * 1e-3)


def page_dual():
    from coilsim.dual import DualSystem, evaluate_dual, plot_dual_all, summary_dual
    s = st.session_state
    st.title("Two coils: an outer coil around the inner one")
    st.markdown("The **inner coil** is the design of the page *Design & run* (geometry, wire, materials, its circuit, rest state, "
                "mesh, yielding and damage settings). The **outer coil** sits around it; its bore follows from the outer diameter "
                "of the inner coil plus the clearance. Each coil has its own capacitor bank. The two circuits are coupled through "
                "the mutual inductance and the eddy currents in both shells. By default the inner bank is fired with the delay "
                "that gives the largest total centre field, so the maxima of the two coils overlap.")
    with st.sidebar:
        st.header("Outer coil")
        c1, c2 = st.columns(2)
        c1.number_input("layers", min_value=1, max_value=60, step=1, key="o_layers")
        c2.number_input("turns per layer", min_value=1, max_value=400, step=1, key="o_turns")
        if s.get("o_wire") not in M.WIRES:
            s["o_wire"] = list(M.WIRES)[0]
        st.selectbox("wire (data/wires.csv)", list(M.WIRES), key="o_wire")
        c1, c2 = st.columns(2)
        c1.number_input("floss gap (mm)", min_value=0.0, step=0.01, format="%.4f", key="o_floss")
        c2.text_input("interlayers (mm), one or one per interlayer", key="o_il")
        c1.number_input("sleeve (mm)", min_value=0.0, step=0.1, format="%.3f", key="o_sleeve")
        c2.number_input("steel shell (mm)", min_value=0.0, step=0.1, format="%.3f", key="o_shell")
        c1.number_input("radial clearance to the inner coil (mm)", min_value=0.0, step=0.1, format="%.2f", key="o_clear")
        for k, table in (("o_conductor", M.CONDUCTORS), ("o_reinf", M.FIBERS)):
            if s.get(k) not in table:
                s[k] = list(table)[0]
        st.selectbox("conductor", list(M.CONDUCTORS), key="o_conductor")
        st.selectbox("fibre (interlayers, sleeve, floss)", list(M.FIBERS), key="o_reinf")
        st.caption("resin, fibre volume fraction, insulation and shell material as for the inner coil")
        st.subheader("Bank of the outer coil")
        c1, c2 = st.columns(2)
        c1.number_input("C (µF)", min_value=1.0, step=100.0, key="o_C")
        c2.number_input("crowbar R (Ω)", min_value=0.0, step=1.0, key="o_Rcb")
        c1.number_input("L_ext (µH)", min_value=0.0, step=0.1, format="%.3f", key="o_Lext")
        c2.number_input("R_ext (mΩ)", min_value=0.0, step=0.5, format="%.2f", key="o_Rext")
        c1.number_input("start temperature (K)", min_value=4.0, step=1.0, key="o_T0")
        c2.checkbox("magnetoresistance", key="o_mr")
        c2.checkbox("shell eddy currents", key="o_eddy")
        st.subheader("Operating point")
        c1, c2 = st.columns(2)
        c1.number_input("V inner bank (V)", min_value=0.0, step=50.0, key="d_Vin")
        c2.number_input("V outer bank (V)", min_value=0.0, step=50.0, key="d_Vout")
        st.number_input("target total centre field (T), 0 = off: both voltages are scaled with their ratio kept", min_value=0.0,
                        step=1.0, key="d_B")
        st.radio("trigger delay of the inner bank", ["align", "given"], key="d_delay_mode", horizontal=True,
                 format_func=lambda m: "largest total field" if m == "align" else "given value")
        if s["d_delay_mode"] == "given":
            st.number_input("inner bank fired after the outer bank (ms, negative = before)", step=0.05, format="%.3f", key="d_delay")
        st.radio("stresses of each coil", ["load", "field"], key="d_at", horizontal=True,
                 format_func=lambda m: "at its own largest load" if m == "load" else "at the largest total field")
        st.text_input("name of the run", key="d_name")
    try:
        inner = make_design(s)
        circ_in = replace(make_circuit(s), skin_effect=False)
        outer = make_outer(s, inner)
        circ_out = Circuit(C=s["o_C"] * 1e-6, L_ext=s["o_Lext"] * 1e-6, R_ext=s["o_Rext"] * 1e-3, R_crowbar=s["o_Rcb"], T0=s["o_T0"],
                           magnetoresistance=s["o_mr"], shell_eddy=s["o_eddy"], rho_shell=s["rho_shell"] * 1e-6, shell_length=None)
        ps_in = make_prestress(s, inner)
        sysm = DualSystem(inner, outer, circ_in, circ_out)
        ok = True
    except Exception as e:
        st.error(f"input problem: {e}")
        ok = False
    if not ok:
        return
    l1, l2 = sysm.l1, sysm.l2
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.subheader("Geometry check")
        g = pd.DataFrame({"": ["layers x turns", "bore / outer diameter", "winding length", "field per ampere", "inductance",
                               "wire length", "bank"],
                          "inner coil": [f"{l1.n_layers} x {l1.n_turns}", f"{2*l1.r_wi*1e3:.2f} / {2*l1.r_out*1e3:.2f} mm",
                                         f"{l1.length*1e3:.2f} mm", f"{sysm.kB1*1e3:.3f} mT/A", f"{sysm.L1*1e6:.2f} µH",
                                         f"{l1.wire_length:.2f} m", f"{circ_in.C*1e6:.0f} µF"],
                          "outer coil": [f"{l2.n_layers} x {l2.n_turns}", f"{2*l2.r_wi*1e3:.2f} / {2*l2.r_out*1e3:.2f} mm",
                                         f"{l2.length*1e3:.2f} mm", f"{sysm.kB2*1e3:.3f} mT/A", f"{sysm.L2*1e6:.2f} µH",
                                         f"{l2.wire_length:.2f} m", f"{circ_out.C*1e6:.0f} µF"]})
        st.dataframe(g, hide_index=True, width="stretch")
        st.caption(f"mutual inductance {sysm.M12*1e6:.2f} µH (coupling factor {sysm.M12/np.sqrt(sysm.L1*sysm.L2):.3f}). "
                   "The inner coil's circuit, rest state and the mesh / yielding / damage settings are taken from 'Design & run'; "
                   "the skin effect is not available here.")
    with c2:
        fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
        for lay, col in ((l1, "#c87533"), (l2, "#e0a060")):
            zl = 0.5 * lay.length * 1e3
            ax.add_patch(Rectangle((lay.r_w1 * 1e3, -zl), (lay.r_wo - lay.r_w1) * 1e3, 2 * zl, fc=col, ec="none"))
            ax.add_patch(Rectangle((lay.r_wo * 1e3, -zl), (lay.r_sleeve - lay.r_wo) * 1e3, 2 * zl, fc="#e6a5a5", ec="none"))
            ax.add_patch(Rectangle((lay.r_sleeve * 1e3, -zl), (lay.r_out - lay.r_sleeve) * 1e3, 2 * zl, fc="#9a9a9a", ec="none"))
        zl = 0.6 * max(l1.length, l2.length) * 1e3
        ax.set_xlim(0, l2.r_out * 1e3 * 1.05); ax.set_ylim(-zl, zl); ax.set_aspect("equal")
        ax.set_xlabel("r (mm)"); ax.set_ylabel("z (mm)"); ax.set_title("winding, sleeve, shell of both coils", fontsize=8)
        st.pyplot(fig, width="stretch"); plt.close(fig)
    if st.button("▶  Run the two-coil calculation", type="primary"):
        dmg = (Damage(scale_Yt=s["dmg_Yt"], scale_Yc=s["dmg_Yc"], scale_Xt=s["dmg_Xt"], crush_plateau=s["dmg_plateau"],
                      crush_lock=s["dmg_lock"] / 100, d_tension=s["dmg_crack"] / 100, d_fibre=s["dmg_crack"] / 100) if s["dmg"] else None)
        with st.status("running …", expanded=True) as status:
            st.write("coupled pulse" + (", search of the trigger delay" if s["d_delay_mode"] == "align" else "")
                     + ", forces and FE stresses of both coils …")
            try:
                r = evaluate_dual(inner, outer, s["d_Vin"], s["d_Vout"], circ_in, circ_out,
                                  delay="align" if s["d_delay_mode"] == "align" else s["d_delay"] * 1e-3, clearance=None,
                                  mesh=s["mesh"], ps_in=ps_in, plasticity=s["plasticity"], damage=dmg,
                                  B_target=s["d_B"] if s["d_B"] > 0 else None, at=s["d_at"])
            except Exception as e:
                status.update(label="calculation failed", state="error")
                st.exception(e)
                return
            st.write("plots …")
            name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s["d_name"]) or "dual"
            tmp = tempfile.mkdtemp(prefix="coilsim_dual_")
            plot_dual_all(r, os.path.join(tmp, name))
            imgs = {fn[len(name) + 1:-4]: open(os.path.join(tmp, fn), "rb").read() for fn in sorted(os.listdir(tmp)) if fn.endswith(".png")}
            text = summary_dual(r)
            p = r["pulse"]
            csv = io.StringIO()
            np.savetxt(csv, np.column_stack([p.t, p.I1, p.I2, p.B0, p.B1, p.B2, p.T1, p.T2]), delimiter=",",
                       header="t [s], I_inner [A], I_outer [A], B_total [T], B_inner [T], B_outer [T], T_inner [K], T_outer [K]", comments="")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(f"{name}/{name}_results.txt", text + "\n")
                z.writestr(f"{name}/{name}_pulse.csv", csv.getvalue())
                z.writestr(f"{name}/{name}_settings.json", json.dumps({k: s[k] for k in KEYS if k in s}, indent=1))
                for k, b in imgs.items():
                    z.writestr(f"{name}/{name}_{k}.png", b)
            s["dual_result"] = dict(text=text, imgs=imgs, zip=buf.getvalue(), name=name, B=r["B"], t=p.t_peak, delay=r["delay"],
                                    V_in=r["V_in"], V_out=r["V_out"], I_in=r["I_in"], I_out=r["I_out"], T1=p.T1[-1], T2=p.T2[-1],
                                    sf_in=r["inner"]["sf"], sf_out=r["outer"]["sf"], clear=r["clearance_peak"],
                                    state_in=r["inner"]["state"], state_out=r["outer"]["state"],
                                    dmg_in=r["inner"].get("damage_text"), dmg_out=r["outer"].get("damage_text"))
            status.update(label="done", state="complete", expanded=False)
    res = s.get("dual_result")
    if not res:
        return
    st.divider()
    c = st.columns(4)
    c[0].metric("largest total centre field", f"{res['B']:.2f} T")
    c[1].metric("at", f"{res['t']*1e3:.3f} ms")
    c[2].metric("inner bank fired after the outer", f"{res['delay']*1e3:+.3f} ms")
    c[3].metric("charging voltages inner / outer", f"{res['V_in']:.0f} / {res['V_out']:.0f} V")
    c = st.columns(4)
    c[0].metric("currents at the field peak inner / outer", f"{res['I_in']/1e3:.2f} / {res['I_out']/1e3:.2f} kA")
    c[1].metric("copper at the end inner / outer", f"{res['T1']:.0f} / {res['T2']:.0f} K")
    c[2].metric("radial clearance under load", f"{res['clear']*1e6:.0f} µm")
    if res["clear"] <= 0:
        st.error("The inner coil expands into the outer coil: the coils touch under load (not modelled).")
    modes = [k for k in res["sf_in"] if k != "Cu yield"]
    sf = pd.DataFrame({"failure mode": modes, "inner coil": [f"{res['sf_in'][k]:.3f}" for k in modes],
                       "outer coil": [f"{res['sf_out'][k]:.3f}" for k in modes]})
    st.markdown("**Safety factors** (≥ 1 holds)")
    st.dataframe(sf, hide_index=True, width="stretch")
    st.caption(f"inner coil: {res['state_in']}.  outer coil: {res['state_out']}.")
    for nm, key in (("inner", "dmg_in"), ("outer", "dmg_out")):
        if res.get(key):
            st.markdown(f"**Damage, {nm} coil**"); st.code(res[key], language=None)
    st.download_button("⬇  download all results (zip)", res["zip"], file_name=f"{res['name']}_results.zip", mime="application/zip")
    with st.expander("results text"):
        st.code(res["text"], language=None)
    groups = [("Pulse & field", ["dual_pulse", "dual_field"])]
    for nm in ("inner", "outer"):
        groups.append((f"{nm.capitalize()} coil", [f"{nm}_{k}" for k in ("damage", "forces", "z_axial", "z_radial", "z_hoop", "r_axial",
                                                                          "r_radial", "r_hoop", "interlayers_z", "gaps_r",
                                                                          "deformation", "displacement_lines", "displacement")]))
    tabs = st.tabs([g for g, _ in groups])
    for tab, (_, keys) in zip(tabs, groups):
        with tab:
            for k in keys:
                if k in res["imgs"]:
                    st.image(res["imgs"][k], width="stretch")


def page_materials():
    st.title("Material database")
    st.markdown(f"The shipped values are never changed. Your changes and new materials are stored in **`{M.USER_DATA_DIR}`** "
                "(set the environment variable `COILSIM_DATA` to use another folder). A row of yours with the same `key` replaces "
                "the shipped row; a new `key` adds a material, which then appears in the drop-downs. Units are in the column names.")
    table = st.radio("table", list(HELP), horizontal=True, key="mat_table")
    st.caption(HELP[table])
    df, cols = merged_df(table)
    edited = st.data_editor(df, num_rows="dynamic", width="stretch", key=f"ed_{table}",
                            disabled=["origin"], hide_index=True)
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("💾 save to my materials", type="primary"):
        ok, msg = save_user_rows(table, edited, cols)
        (st.success if ok else st.error)(msg)
        if ok:
            st.rerun()
    c2.download_button("⬇ download this table (CSV)", edited.drop(columns=["origin"]).to_csv(index=False), file_name=table, mime="text/csv")
    up = c3.file_uploader("upload a CSV (same columns): rows are added / replace by key", type=["csv"], key=f"up_{table}")
    if up is not None and c3.button("add uploaded rows"):
        try:
            new = pd.read_csv(io.BytesIO(up.getvalue()), dtype=str, keep_default_na=False)
            if "key" not in new.columns or "name" not in new.columns and table != "wires.csv":
                raise ValueError("the file needs the columns 'key' and 'name' (see the column names of this table)")
            rows = {r["key"]: r for r in df.drop(columns=["origin"]).to_dict("records")}
            for r in new.to_dict("records"):
                if str(r.get("key", "")).strip():
                    rows[r["key"]] = {**rows.get(r["key"], {}), **r}
            ok, msg = save_user_rows(table, pd.DataFrame(list(rows.values())), cols + [c for c in new.columns if c not in cols])
            (st.success if ok else st.error)(msg)
        except Exception as e:
            st.error(f"could not read the file: {e}")
    with c4:
        confirm = st.checkbox("confirm reset", key=f"cf_{table}")
        if st.button("↺ reset this table to the shipped values", disabled=not confirm):
            if os.path.exists(user_path(table)):
                os.remove(user_path(table))
            M.load_database()
            st.rerun()
    with st.expander("sources of the shipped values (SOURCES.txt)"):
        st.text(open(os.path.join(M.DATA_DIR, "SOURCES.txt"), encoding="utf-8").read())


def page_help():
    st.title("About the model")
    st.markdown("""
**What is calculated** (for the design entered on the first page):
1. field per ampere, inductance and resistance of the coil from the geometry (or the measured L and R if given);
2. the capacitor-bank pulse I(t) with adiabatic copper heating, R(T), magnetoresistance and (optionally) eddy currents in the steel shell —
   either for a given voltage, or the voltage that gives the requested field / current; optionally with the **skin effect**:
   every wire is divided into filaments, so the current can redistribute inside the wire during the pulse (eddy-current heating,
   hot spots, centre field and Lorentz forces of the real current distribution);
3. Lorentz forces of every turn at the peak current;
4. stresses and displacements with an axisymmetric finite-element model (resolved wires, yielding copper, everything bonded,
   quasi-static at the peak), optionally with a rest state: cool-down to 77 K, shrink fit of the shell, winding tension of the
   interlayers and the sleeve, axial preload of bolted end plates;
5. safety factors: axial gap (compression of the floss gaps), radial crushing and radial tension of the interlayers, fibre hoop
   (tension along the fibres), Cu (copper break), and for each the field at which it would reach one (B √SF).

**Defaults:** the laboratory coil with the measured circuit (L_ext 2.8 µH, R_ext 13.7 mΩ, L_coil 21 µH, resistance reading 6.9 mΩ
at 77 K including 2.5 mΩ of leads), no shell eddy currents, von Mises yielding of the copper. The tables of the thesis use
hoop-only yielding (Calculation → yielding of the copper: hoop).

**Options:** skin effect (Circuit), progressive damage of the composites (Calculation), yield model of the copper (Calculation),
mesh (fine / medium / wire), rest state (cool-down, shrink fit, winding tension, bolted end plates).
The package also contains scripts for the verification against analytic solutions, the mesh convergence, the sensitivity to
uncertain inputs, the comparison with the measured shots and the design search (`examples/`).

**Two coils** (separate application `coilsim-dual-gui`): an outer coil around the inner one, each with its own capacitor bank. The two circuits are coupled
through the mutual inductance and the shell eddy currents; the inner bank is fired with the delay that gives the largest total
centre field. Each coil's stresses are computed at the instant of its own largest load, in the field of both coils.

**Limits of the model:** one axisymmetric solenoid; the same number of turns in every layer, the turns of all layers at the same
height; one wire type; one fibre composite for interlayers, sleeve and liner (the floss can be another fibre); one steel shell
glued to the sleeve. Strength values of the composites are taken from the material tables.

**Inputs in a file:** "save / load settings" in the sidebar stores every input as a small JSON file, e.g. to send a design to
someone else.
""")


st.session_state.setdefault("result", None)
_first = os.environ.get("COILSIM_PAGE", "run")                     # start page (used by the automatic tests)
_app = os.environ.get("COILSIM_APP", "dual" if _first == "dual" else "single")   # single-coil or dual-coil application
if _app == "dual":
    pg = st.navigation([st.Page(page_dual, title="Two coils", icon="🧲", default=True),
                        st.Page(page_materials, title="Materials", icon="🧪"),
                        st.Page(page_help, title="About the model", icon="ℹ️")])
else:
    pg = st.navigation([st.Page(page_run, title="Design & run", icon="🧲", default=True),
                        st.Page(page_materials, title="Materials", icon="🧪"),
                        st.Page(page_help, title="About the model", icon="ℹ️")])
pg.run()
