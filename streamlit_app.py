"""OHM web application: rate constants of hydroxyl and sulfate radicals with organic compounds in water, as a
function of pH and temperature, from a graph network whose output is computed by the kinetic laws.

Run locally:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import html
import json
import math
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from ohm_web.chem import R_KJ, T0, canon, mol_from, water_viscosity_mPas
from ohm_web.pka import with_user_pkas
from ohm_web.predictor import PH_MAX, T_RANGE, Predictor

APP_VERSION = "1.1"
HERE = Path(__file__).resolve().parent
COBALT, VERMILION, TEAL, GOLD, PLUM, INK, INK3, MIST = ("#1f62b0", "#e1532f", "#119e86", "#e3a627", "#8b55a6",
                                                         "#1a1a1a", "#8a8a8a", "#f2f4f7")
STATE_COLORS = ["#2f6db3", "#e1532f", "#119e86", "#8b55a6", "#e3a627", "#56616d", "#b9529b"]
OX_LABEL = {"OH": "•OH", "SO4": "SO₄•⁻"}

st.set_page_config(page_title="OHM · radical kinetics in water", page_icon="💧", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px;}
.hero {background: linear-gradient(115deg, #0e2a52 0%, #1b5fb4 58%, #3fa7c9 100%); border-radius: 16px;
       padding: 16px 24px 15px 24px; color: #fff; margin-bottom: 14px; display: flex; gap: 30px;
       align-items: center; justify-content: space-between; flex-wrap: wrap;}
.hero .txt {flex: 1 1 380px;}
.hero h1 {color: #fff; font-size: 1.55rem; margin: 0 0 3px 0; padding: 0; font-weight: 700; letter-spacing: -0.01em;}
.hero p {color: #e6eef8; margin: 0; font-size: 0.92rem; line-height: 1.4;}
.hero .stats {display: flex; gap: 22px;}
.hero .stat b {font-size: 1.30rem; display: block; color: #fff; line-height: 1.2;}
.hero .stat span {font-size: 0.76rem; color: #cfe0f3; display: block; max-width: 7.5rem; line-height: 1.25;}
.cards {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 2px 0 12px 0;}
@media (max-width: 760px) {.cards {grid-template-columns: repeat(2, 1fr);}}
.card {background: #f6f8fb; border: 1px solid #e3e8ef; border-radius: 12px; padding: 11px 14px;}
.card.main {background: #eaf1fb; border-color: #c9dbf3;}
.card .lab {font-size: 0.80rem; color: #5b6573;}
.card .val {font-size: 1.32rem; font-weight: 700; color: #102a4c; margin-top: 1px; line-height: 1.25;}
.card .sub {font-size: 0.78rem; color: #5b6573; margin-top: 3px; line-height: 1.35;}
.pill {display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 600;
       margin: 0 6px 4px 0;}
.pill.ok {background: #e3f4ee; color: #0d7a63;} .pill.warn {background: #fff2dc; color: #a2620b;}
.pill.bad {background: #fde6e2; color: #b2321c;} .pill.info {background: #e7effa; color: #1f4f8f;}
.name {font-size: 1.30rem; font-weight: 700; margin-right: 10px;}
.small {font-size: 0.82rem; color: #5b6573;}
.molbox {background: #fff; border: 1px solid #e3e8ef; border-radius: 12px; padding: 6px;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading the OHM ensembles ...")
def predictor() -> Predictor:
    return Predictor()


@st.cache_data(show_spinner=False)
def examples():
    ex = json.loads((HERE / "data" / "examples.json").read_text(encoding="utf-8"))
    extra = [{"name": "phenol", "smiles": "Oc1ccccc1"}, {"name": "glycine", "smiles": "NCC(=O)O"},
             {"name": "benzoic acid", "smiles": "OC(=O)c1ccccc1"}, {"name": "ethanol", "smiles": "CCO"}]
    return extra + ex


@st.cache_data(show_spinner=False, ttl=86400)
def pubchem_smiles(name: str):
    for props in ("SMILES,Title", "IsomericSMILES,Title"):
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + urllib.parse.quote(name)
               + f"/property/{props}/JSON")
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                p = json.load(r)["PropertyTable"]["Properties"][0]
            smi = p.get("SMILES") or p.get("IsomericSMILES") or p.get("CanonicalSMILES")
            if smi:
                return smi, p.get("Title", name)
        except Exception:  # noqa: BLE001
            continue
    return None, None


def sci(k, digits=2):
    if k is None or not np.isfinite(k) or k <= 0:
        return "–"
    e = int(math.floor(math.log10(k)))
    m = k / 10 ** e
    sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m:.{digits - 1}f} × 10{sup}"


def duration(s):
    if not np.isfinite(s):
        return "–"
    for unit, f in (("days", 86400), ("h", 3600), ("min", 60)):
        if s >= f:
            return f"{s / f:.3g} {unit}"
    return f"{s:.3g} s"


def cards(rows):
    st.markdown('<div class="cards">' + "".join(
        f'<div class="card{" main" if i == 0 else ""}"><div class="lab">{lab}</div><div class="val">{val}</div>'
        f'<div class="sub">{sub}</div></div>' for i, (lab, val, sub) in enumerate(rows)) + "</div>",
        unsafe_allow_html=True)


def show_plot(fig):
    try:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def state_name(smiles):
    """Cation, neutral, zwitterion, anion ... from the formal charges of a protonation state."""
    m = mol_from(smiles)
    if m is None:
        return "state"
    pos = sum(a.GetFormalCharge() > 0 for a in m.GetAtoms())
    neg = sum(a.GetFormalCharge() < 0 for a in m.GetAtoms())
    z = Chem.GetFormalCharge(m)
    if z == 0:
        return "zwitterion" if pos and neg else "neutral"
    base = "cation" if z > 0 else "anion"
    return {1: base, 2: "di" + base, 3: "tri" + base}.get(abs(z), f"{base} ({z:+d})")


def share_color(q):
    """Pale amber -> vermilion (semi-transparent) for relative channel shares 0..1."""
    stops = [(0.0, (1.0, 0.93, 0.80)), (0.4, (0.98, 0.70, 0.42)), (1.0, (0.88, 0.33, 0.18))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if q <= b:
            t = (q - a) / (b - a) if b > a else 0.0
            return tuple(ca[i] + t * (cb[i] - ca[i]) for i in range(3)) + (0.85,)
    return stops[-1][1] + (0.85,)


def responsive(svg):
    """Let an RDKit SVG scale with its container."""
    m = re.search(r"width='(\d+)px' height='(\d+)px'", svg)
    if m:
        w, h = m.groups()
        svg = svg.replace(m.group(0), f"width='100%' viewBox='0 0 {w} {h}' preserveAspectRatio='xMidYMid meet'", 1)
    return svg


def mol_svg(smiles, shares=None, w=430, h=None, legend=""):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    rdDepictor.Compute2DCoords(m)
    rdDepictor.NormalizeDepiction(m)                              # long axis horizontal
    rdDepictor.StraightenDepiction(m)
    if h is None:                                                 # height of the box from the shape of the molecule
        xy = m.GetConformer().GetPositions()[:, :2]
        span = xy.max(axis=0) - xy.min(axis=0) + 2.6
        h = int(np.clip(w * span[1] / span[0], 190, 360))
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    o = d.drawOptions()
    o.clearBackground = False
    o.padding = 0.05
    o.bondLineWidth = 2
    o.annotationFontScale = 0.80
    o.legendFontSize = 15
    o.fillHighlights = True
    hl, colors, radii = [], {}, {}
    if shares is not None:
        top = max(float(shares.max()), 1e-9)
        for a in m.GetAtoms():
            q = float(shares[a.GetIdx()])
            if q >= 0.01:
                hl.append(a.GetIdx())
                colors[a.GetIdx()] = share_color(min(1.0, q / top))
                radii[a.GetIdx()] = 0.20 + 0.22 * math.sqrt(q / top)
            if q >= 0.03:
                a.SetProp("atomNote", f"{100 * q:.0f}%")
    rdMolDraw2D.PrepareAndDrawMolecule(d, m, legend=legend, highlightAtoms=hl, highlightAtomColors=colors,
                                       highlightAtomRadii=radii, highlightBonds=[])
    d.FinishDrawing()
    return responsive(d.GetDrawingText())


def parse_input(text):
    """SMILES, or a name resolved through PubChem."""
    text = (text or "").strip()
    if not text:
        return None, None, "empty"
    for e in examples():
        if e["name"].lower() == text.lower():
            return canon(e["smiles"]), e["name"], "example"
    m = Chem.MolFromSmiles(text) if re.fullmatch(r"[A-Za-z0-9@+\-\[\]\(\)=#$%/\\.:*~]+", text) else None
    if m is not None and m.GetNumAtoms() > 0:
        return Chem.MolToSmiles(m), text, "smiles"
    smi, title = pubchem_smiles(text)
    if smi:
        return canon(smi), title, "pubchem"
    return None, None, "not found"


# ---------------------------------------------------------------------------------------------- analysis
def analyse(smiles, oxidant, which, pH, T, user_pkas=None):
    P = predictor()
    parent = P.parent_of(smiles)
    if parent is None:
        return None
    sp = P.speciation(parent, oxidant)
    if user_pkas is not None and len(user_pkas) == len(sp.pkas) and len(sp.pkas):
        sp = with_user_pkas(sp, user_pkas)
    ph_grid = np.round(np.arange(0.0, 14.0001, 0.05), 3)
    T_grid = np.arange(273.15, 373.16, 1.0)
    at_point = P.rates(sp, [pH], [T], oxidant, which)
    vs_ph = P.rates(sp, ph_grid, [T], oxidant, which)
    vs_T = P.rates(sp, [pH], T_grid, oxidant, which)
    states_T = P.rates(sp, [pH], [T], oxidant, which)
    # dominant state at the chosen pH, and its channel shares at T
    j = int(np.argmax(at_point.alpha[0]))
    dom = at_point.states[j]
    sh_mean, sh_sd, barrier = P.site_shares(dom, T, oxidant, which)
    lnk298, E = P.ensemble(oxidant, which).atoms(dom)
    ad = P.applicability(parent, oxidant)
    # apparent activation energy and its two parts at T: Ea = (1 - r) E_chem + r E_D  (paper eq. 1)
    dT = 0.5
    rp = P.rates(sp, [pH], [T - dT, T + dT], oxidant, which)
    ea_app = float(np.mean(-R_KJ * (rp.log10_kobs[:, 0, 1] - rp.log10_kobs[:, 0, 0]) * math.log(10)
                           / (1 / (T + dT) - 1 / (T - dT))))
    eta1, eta2 = water_viscosity_mPas(T - dT), water_viscosity_mPas(T + dT)
    e_D = -R_KJ * (math.log((T + dT) / eta2) - math.log((T - dT) / eta1)) / (1 / (T + dT) - 1 / (T - dT))
    k_mix = 10 ** at_point.mean()[0, 0]
    kd_mix = float(np.sum(at_point.alpha[0] * 10 ** at_point.log10_kD[:, 0]))
    r = min(1.0, k_mix / kd_mix)
    return dict(parent=parent, sp=sp, ph_grid=ph_grid, T_grid=T_grid, at=at_point, vs_ph=vs_ph, vs_T=vs_T,
                states_T=states_T, dom=dom, shares=sh_mean, shares_sd=sh_sd, barrier=barrier,
                lnk298=lnk298.mean(axis=0), ad=ad, ea_app=ea_app, e_D=e_D, r=r, k=k_mix, kd=kd_mix)


# ---------------------------------------------------------------------------------------------- figures
def _layout(fig, h=430):
    fig.update_layout(height=h, margin=dict(l=56, r=12, t=26, b=44), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="Inter, Helvetica, Arial, sans-serif", size=13, color=INK),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12)),
                      hovermode="x unified")
    fig.update_xaxes(showline=True, linecolor="#3b3b3b", ticks="outside", gridcolor="#eef1f5", zeroline=False)
    fig.update_yaxes(showline=True, linecolor="#3b3b3b", ticks="outside", gridcolor="#eef1f5", zeroline=False)
    return fig


def fig_ph(res, oxidant, pH, T, band, offset=0.0):
    R = res["vs_ph"]
    x = R.ph
    mu, sd = R.mean()[:, 0] + offset, R.sd()[:, 0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.05)
    if band:
        kd = np.log10(np.sum(R.alpha * 10 ** R.log10_kD[:, 0], axis=1))
        lo90, hi90 = predictor().interval(mu, band["q90"], kd)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi90, lo90[::-1]], fill="toself",
                                 fillcolor="rgba(31,98,176,0.08)", line=dict(width=0), hoverinfo="skip",
                                 name="90% interval"), row=1, col=1)
    fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[mu + sd, (mu - sd)[::-1]], fill="toself",
                             fillcolor="rgba(31,98,176,0.22)", line=dict(width=0), hoverinfo="skip",
                             name="ensemble s.d."), row=1, col=1)
    for i, s in enumerate(R.states):
        ks = R.log10_k_state[:, i, 0].mean()
        fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[ks, ks], mode="lines",
                                 line=dict(color=STATE_COLORS[i % 7], width=1.2, dash="dot"),
                                 name=state_name(s), hovertemplate=f"{state_name(s)}: log k = {ks:.2f}<extra></extra>"),
                      row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=mu, mode="lines", line=dict(color=COBALT, width=3), name="k (OHM)",
                             hovertemplate="pH %{x:.2f}: log k = %{y:.2f}<extra></extra>"), row=1, col=1)
    for i, s in enumerate(R.states):
        fig.add_trace(go.Scatter(x=x, y=R.alpha[:, i], mode="lines", line=dict(color=STATE_COLORS[i % 7], width=2.2),
                                 fill="tozeroy", fillcolor=_rgba(STATE_COLORS[i % 7], 0.10), showlegend=False,
                                 name=state_name(s), hovertemplate=f"{state_name(s)}: %{{y:.2f}}<extra></extra>"),
                      row=2, col=1)
    phmax = PH_MAX[oxidant]
    for row in (1, 2):
        fig.add_vrect(x0=phmax, x1=14, fillcolor="#9aa3ad", opacity=0.12, line_width=0, row=row, col=1)
        fig.add_vline(x=pH, line=dict(color=INK, width=1, dash="dash"), row=row, col=1)
    fig.add_annotation(x=(phmax + 14) / 2, y=0.98, xref="x2", yref="y2 domain", showarrow=False,
                       text="oxidant changes<br>(not modelled)", font=dict(size=11, color=INK3))
    fig.update_yaxes(title_text=f"log₁₀ k  (M⁻¹ s⁻¹), {T - 273.15:.0f} °C", row=1, col=1)
    fig.update_yaxes(title_text="fraction", range=[0, 1.05], row=2, col=1)
    fig.update_xaxes(title_text="pH", range=[0, 14], row=2, col=1)
    return _layout(fig, 410)


def _rgba(hexc, a):
    hexc = hexc.lstrip("#")
    return f"rgba({int(hexc[0:2], 16)},{int(hexc[2:4], 16)},{int(hexc[4:6], 16)},{a})"


def fig_T(res, oxidant, pH, T, offset=0.0):
    R = res["vs_T"]
    tc = R.T - 273.15
    mu, sd = R.mean()[0] + offset, R.sd()[0]
    alpha = R.alpha[0]
    kd = np.log10(np.sum(alpha[:, None] * 10 ** R.log10_kD, axis=0))
    kact = np.log10(np.sum(alpha[None, :, None] * 10 ** R.log10_kact, axis=1)).mean(axis=0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=tc, y=kd, mode="lines", line=dict(color=VERMILION, width=2, dash="dash"),
                             name="encounter limit k_D", hovertemplate="%{x:.0f} °C: log k_D = %{y:.2f}<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=tc, y=kact, mode="lines", line=dict(color=GOLD, width=2, dash="dot"),
                             name="chemical step k_act", hovertemplate="%{x:.0f} °C: log k_act = %{y:.2f}<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=np.r_[tc, tc[::-1]], y=np.r_[mu + sd, (mu - sd)[::-1]], fill="toself",
                             fillcolor="rgba(31,98,176,0.22)", line=dict(width=0), hoverinfo="skip",
                             name="ensemble s.d."), row=1, col=1)
    fig.add_trace(go.Scatter(x=tc, y=mu, mode="lines", line=dict(color=COBALT, width=3), name="k (OHM)",
                             hovertemplate="%{x:.0f} °C: log k = %{y:.2f}<extra></extra>"), row=1, col=1)
    ea = -R_KJ * np.gradient(R.log10_kobs[:, 0, :] * math.log(10), 1.0 / R.T, axis=1)
    eD = -R_KJ * np.gradient(np.log(R.T / np.array([water_viscosity_mPas(t) for t in R.T])), 1.0 / R.T)
    fig.add_trace(go.Scatter(x=tc, y=ea.mean(axis=0), mode="lines", line=dict(color=COBALT, width=2.4),
                             name="apparent Eₐ", hovertemplate="%{x:.0f} °C: Eₐ = %{y:.1f} kJ/mol<extra></extra>"),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=tc, y=eD, mode="lines", line=dict(color=VERMILION, width=1.6, dash="dash"),
                             name="diffusion in water, E_D", hovertemplate="%{x:.0f} °C: E_D = %{y:.1f}<extra></extra>"),
                  row=2, col=1)
    lo, hi = T_RANGE[oxidant]
    for row in (1, 2):
        fig.add_vrect(x0=0, x1=lo - 273.15, fillcolor="#9aa3ad", opacity=0.10, line_width=0, row=row, col=1)
        fig.add_vrect(x0=hi - 273.15, x1=100, fillcolor="#9aa3ad", opacity=0.10, line_width=0, row=row, col=1)
        fig.add_vline(x=T - 273.15, line=dict(color=INK, width=1, dash="dash"), row=row, col=1)
    fig.update_yaxes(title_text=f"log₁₀ k  (M⁻¹ s⁻¹), pH {pH:.1f}", row=1, col=1)
    fig.update_yaxes(title_text="Eₐ (kJ mol⁻¹)", row=2, col=1, rangemode="tozero")
    fig.update_xaxes(title_text="temperature (°C)", range=[0, 100], row=2, col=1)
    return _layout(fig, 450)


# ---------------------------------------------------------------------------------------------- header, settings
def _qp(name, cast, default, lo, hi):
    """Initial value from the URL (?q=...&ph=...&t=...), so that predictions can be shared as links."""
    try:
        v = cast(st.query_params.get(name, default))
        return min(max(v, lo), hi)
    except (TypeError, ValueError):
        return default


st.markdown("""
<div class="hero">
  <div class="txt">
    <h1>OHM · radical reactivity in water</h1>
    <p>Rate constants of organic compounds as a function of pH and temperature, and the atoms that react, from a graph
    network whose output is computed by the laws of aqueous kinetics.</p>
  </div>
  <div class="stats">
    <div class="stat"><b>1,195</b><span>training compounds</span></div>
    <div class="stat"><b>2,798</b><span>audited rate constants</span></div>
    <div class="stat"><b>0.20</b><span>log units, mean error for unseen compounds</span></div>
  </div>
</div>""", unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns([3.1, 3.4, 3.4, 2.1], vertical_alignment="center", gap="medium")
with s1:
    oxidant = st.radio("Oxidant", ["OH", "SO4"], horizontal=True, key="oxidant",
                       format_func=lambda o: {"OH": "•OH", "SO4": "SO₄•⁻ (beta)"}[o])
with s2:
    pH = st.slider("pH", 0.0, 14.0, _qp("ph", float, 7.0, 0.0, 14.0), 0.1, key="pH")
with s3:
    t_c = st.slider("Temperature (°C)", 0, 100, _qp("t", int, 25, 0, 100), 1, key="t_c")
with s4:
    with st.popover("More settings", use_container_width=True):
        if oxidant == "OH":
            which = st.radio("Model", ["sites", "rates"], key="which", format_func=lambda w: {
                "sites": "OHM + site observations (default)", "rates": "OHM, rate constants only"}[w],
                help="Both ensembles predict rate constants equally well in cross-validation; the default one was "
                     "also trained on the measured site distributions of 48 compounds and gives better site shares.")
        else:
            which = "rates"
            st.caption("SO₄•⁻: OHM initialised with the •OH encoder, 3 seeds, trained on 772 rate constants of "
                       "394 compounds; mean error on unseen compounds 0.41 log units.")
        oh_ss = st.number_input(f"Steady-state [{OX_LABEL[oxidant]}] for half-lives (M)", min_value=1e-20,
                                max_value=1e-6, value=1e-12, format="%.1e", key="oh_ss")
        removal = st.slider("Target removal for the exposure (%)", 50, 99, 90, 1, key="removal")
T = t_c + 273.15
if pH > PH_MAX[oxidant]:
    st.warning(f"Above pH {PH_MAX[oxidant]} the oxidant itself changes "
               + ("(•OH ⇌ O•⁻, pKa 11.9)" if oxidant == "OH" else "(SO₄•⁻ + OH⁻ → •OH)")
               + "; the model was not trained there.")
lo, hi = T_RANGE[oxidant]
if not lo <= T <= hi:
    st.info(f"Training temperatures span {lo - 273.15:.0f}–{hi - 273.15:.0f} °C. Outside this range the predictions "
            "stay within the encounter limit, but they are extrapolations.")

tab_one, tab_batch, tab_about = st.tabs(["Single compound", "Batch prediction", "About the model"])

# ---------------------------------------------------------------------------------------------- single compound
with tab_one:
    ex = examples()
    names = [e["name"] for e in ex]
    if "query" not in st.session_state:
        st.session_state["query"] = str(st.query_params.get("q", "carbamazepine"))[:300]

    def _pick():
        if st.session_state.get("example", "—") != "—":
            st.session_state["query"] = st.session_state["example"]

    c1, c2 = st.columns([3, 2])
    with c1:
        query = st.text_input("SMILES or compound name", key="query",
                              help="Names are resolved through PubChem; SMILES are used as given (salts and "
                                   "charges are reduced to the neutral parent compound).")
    with c2:
        st.selectbox("…or pick an example (micropollutants and classic cases)", ["—"] + names, key="example",
                     on_change=_pick)
    smiles, title, how = parse_input(query)
    if smiles is None:
        st.error("The input is neither a valid SMILES nor a name PubChem can resolve.")
        st.stop()
    results, options = st.container(), st.container()          # the options are read first and shown last
    res0 = analyse(smiles, oxidant, which, pH, T)
    if res0 is None:
        st.error("This structure could not be processed.")
        st.stop()
    sp0 = res0["sp"]
    user_pkas = None
    with options.expander(f"Protonation states and pKa values  ·  source: {sp0.source}", expanded=False):
        st.markdown(f"<span class='small'>parent compound: <code>{res0['parent']}</code></span>", unsafe_allow_html=True)
        if sp0.pkas:
            st.caption("Stepwise pKa at 25 °C of the fully protonated form (ascending). Training compounds use "
                       "the values the model was trained with; other compounds use the IUPAC Digitized pKa "
                       "Dataset where it lists the compound, and site-environment estimates otherwise "
                       "(mean error 0.86 pKa units). Edit the values to use your own.")
            cols = st.columns(min(len(sp0.pkas), 6))
            vals = []
            for i, p in enumerate(sp0.pkas):
                with cols[i % len(cols)]:
                    vals.append(st.number_input(f"pKa{i + 1}", value=float(round(p, 2)), step=0.1, format="%.2f",
                                                key=f"pka_{res0['parent']}_{i}"))
            if any(abs(v - p) > 1e-6 for v, p in zip(vals, sp0.pkas)):
                user_pkas = vals
            st.markdown("<span class='small'>" + " → ".join(
                f"{state_name(s) if s else 'state'}: <code>{s or 'graph unknown'}</code>" for i, s in enumerate(sp0.states)) + "</span>",
                unsafe_allow_html=True)
            if sp0.note:
                st.caption(sp0.note)
        else:
            st.write("No ionisable group in the pH range 0–14: the compound reacts as one state at every pH.")
    res = analyse(smiles, oxidant, which, pH, T, user_pkas) if user_pkas else res0
    with options.expander("Anchor to a measured rate constant (recommended when you have one)", expanded=False):
        st.caption("The measurement fixes the level; the model supplies only how the rate constant changes with pH "
                   "and temperature. Typical use: correct a value measured at 25 °C to cold water, or a value "
                   "measured at one pH to another. For treatment calculations correct the rate constants of the "
                   "scavengers (organic matter, carbonate) as well: they also fall in cold water, and correcting "
                   "only the micropollutant overstates the oxidant demand.")
        c_a, c_b, c_c, c_d = st.columns([2, 1, 1, 1])
        with c_a:
            k_meas = st.number_input("measured k (M⁻¹ s⁻¹)", min_value=0.0, value=0.0, format="%.3e",
                                     key=f"kmeas_{res0['parent']}")
        with c_b:
            ph_ref = st.number_input("at pH", 0.0, 14.0, 7.0, 0.1, key=f"phref_{res0['parent']}")
        with c_c:
            tc_ref = st.number_input("at °C", 0, 100, 25, 1, key=f"tref_{res0['parent']}")
        with c_d:
            use_anchor = st.checkbox("use", value=False, key=f"anchor_{res0['parent']}")
    anchor = None
    if use_anchor and k_meas > 0:
        Pz = predictor()
        rr = Pz.rates(res["sp"], [ph_ref, pH], [tc_ref + 273.15, T], oxidant, which)
        ref_m, tgt_m = rr.log10_kobs[:, 0, 0], rr.log10_kobs[:, 1, 1]       # members: (pH_ref, T_ref), (pH, T)
        ratio = tgt_m - ref_m
        # 90% bound of the temperature part from the error of apparent Ea of unseen compounds (MAE 2.8 kJ/mol,
        # s.d. ~1.25 MAE for normal errors), plus the members' disagreement on the ratio
        dT = abs(1.0 / T - 1.0 / (tc_ref + 273.15))
        u_T = 1.645 * 1.25 * 2.8 * dT / (R_KJ * math.log(10))
        u = math.sqrt(u_T ** 2 + (1.645 * float(ratio.std())) ** 2)
        anchor = dict(offset=math.log10(k_meas) - float(ref_m.mean()), ratio=float(ratio.mean()), u90=u)
    at = res["at"]
    mu, sdv = float(at.mean()[0, 0]), float(at.sd()[0, 0])
    if anchor:
        mu = math.log10(k_meas) + anchor["ratio"]
    k = 10 ** mu
    band = res["ad"]["band"]
    q90 = anchor["u90"] if anchor else (band["q90"] if band else float("nan"))
    unsupported = res["ad"].get("unsupported", False)
    with results:
        if unsupported:
            st.error("This structure has neither a C–H bond nor a C=C or aromatic system. •OH could react only by "
                     "electron transfer or at heteroatoms, which the training data barely cover: the value below is "
                     "not a supported prediction and no interval is given.")
        ad = res["ad"]
        pills = []
        if ad["in_training"]:
            pills.append("<span class='pill ok'>in the training data</span>")
        smax = ad["max_similarity"]
        pills.append(f"<span class='pill {'ok' if smax >= 0.55 else 'warn' if smax >= 0.4 else 'bad'}'>nearest "
                     f"other training compound: Tanimoto {smax:.2f}</span>")
        pills.append(f"<span class='pill info'>pKa: {res['sp'].source}</span>")
        if mu < 8.0:
            pills.append("<span class='pill warn'>slow reaction (log k &lt; 8): cross-validation errors are largest here "
                         "(about 0.55 log units), and the 90% interval covers only about two thirds of the values</span>")
        for f in ad["flags"]:
            pills.append(f"<span class='pill bad'>{f}</span>")
        head = title if how != "smiles" else "Input structure"
        st.markdown(f"<div style='margin:2px 0 6px 0'><span class='name'>{html.escape(str(head))}</span>" + "".join(pills)
                    + "</div>", unsafe_allow_html=True)
        lab = "anchored to your measurement" if anchor else f"ensemble s.d. {sdv:.2f}"
        rows = [(f"k({OX_LABEL[oxidant]}) at pH {pH:.1f}, {t_c} °C", sci(k), f"M⁻¹ s⁻¹; log k = {mu:.2f}, {lab}")]
        if unsupported and not anchor:
            rows.append(("90% interval", "not supported", "outside the chemistry of the training data"))
        elif anchor:
            rows.append(("90% interval of the correction", f"{sci(10 ** (mu - q90))} – {sci(10 ** (mu + q90))}",
                         f"± {q90:.2f} log units for the change with pH and temperature, given your measurement"))
        else:
            lo90, hi90 = predictor().interval(mu, q90, math.log10(res["kd"]))
            rows.append(("90% interval", f"{sci(10 ** lo90)} – {sci(10 ** float(hi90))}",
                         f"± {q90:.2f} log units at this similarity" + (", cut at 1.25 k<sub>D</sub>" if hi90 < mu + q90 else "")))
        rows += [(f"half-life at {sci(oh_ss)} M {OX_LABEL[oxidant]}", duration(math.log(2) / (k * oh_ss)),
                  f"exposure for {removal}% removal: {sci(-math.log(1 - removal / 100) / k)} M s"),
                 ("encounter limit, apparent Eₐ", f"k/k<sub>D</sub> = {res['r']:.2f}",
                  f"Eₐ = {res['ea_app']:.1f} kJ mol⁻¹, of which {res['r'] * res['e_D']:.1f} from diffusion")]
        cards(rows)

        left, right = st.columns([5, 7])
        with left:
            j = int(np.argmax(at.alpha[0]))
            st.markdown(f"**Reactive sites** of the dominant state at pH {pH:.1f} ({100 * at.alpha[0][j]:.0f}%)")
            st.markdown(f"<div class='molbox'>{mol_svg(res['dom'], res['shares'])}</div>", unsafe_allow_html=True)
            st.caption("Shares of the chemical rate constant carried by each atom's channel at the chosen temperature "
                       "(atoms above 3% labelled). Validated against measured site distributions of 48 compounds "
                       "(8–11 percentage points for compounds withheld from training); positions on electron-poor "
                       "rings and addition versus abstraction are the least reliable.")
        with right:
            t1, t2, t3, t4 = st.tabs(["pH profile", "Temperature", "States", "Site table"])
            with t1:
                show_plot(fig_ph(res, oxidant, pH, T, None if (anchor or unsupported) else band,
                                 anchor["offset"] if anchor else 0.0))
            with t2:
                show_plot(fig_T(res, oxidant, pH, T, anchor["offset"] if anchor else 0.0))
                st.caption("The apparent activation energy combines the chemical barriers and diffusion through water, "
                           "Eₐ = (1 − r) E_chem + r E_D with r = k/k_D: the faster a reaction, the more of its temperature "
                           "dependence comes from the viscosity of water. Grey bands: outside the training temperatures.")
            with t3:
                R = res["states_T"]
                rows = []
                for i, s in enumerate(R.states):
                    rows.append(dict(state=f"{i + 1}: {state_name(s)}", SMILES=s, charge=Chem.GetFormalCharge(mol_from(s)),
                                     fraction=round(float(R.alpha[0, i]), 4),
                                     log10_k_act=round(float(R.log10_kact[:, i, 0].mean()), 2),
                                     log10_k_D=round(float(R.log10_kD[i, 0]), 2),
                                     log10_k_state=round(float(R.log10_k_state[:, i, 0].mean()), 2),
                                     sd=round(float(R.log10_k_state[:, i, 0].std()), 2)))
                st.dataframe(pd.DataFrame(rows), hide_index=True)
                st.caption("k_act: chemical step (sum of the site channels); k_D: diffusional encounter limit; "
                           "k_state: both in series, 1/k = 1/k_act + 1/k_D. The observable is the fraction-weighted sum.")
            with t4:
                m = Chem.MolFromSmiles(res["dom"])
                rows = [dict(atom=a.GetIdx(), element=a.GetSymbol(), H=a.GetTotalNumHs(), aromatic=a.GetIsAromatic(),
                             share_pct=round(100 * float(res["shares"][a.GetIdx()]), 1),
                             sd_pct=round(100 * float(res["shares_sd"][a.GetIdx()]), 1),
                             barrier_kJ=round(float(res["barrier"][a.GetIdx()]), 1),
                             log10_k298=round(float(res["lnk298"][a.GetIdx()] / math.log(10)), 2))
                        for a in m.GetAtoms()]
                st.dataframe(pd.DataFrame(rows).sort_values("share_pct", ascending=False), hide_index=True)
                st.caption("Per-atom channel parameters learned by the network (ensemble mean). The channels are fitted to "
                           "total rate constants (and, for the default model, to 48 measured site distributions); "
                           "treat individual barriers as latent quantities, not measured values.")

        st.markdown("##### Applicability domain")
        c1, c2 = st.columns([2, 5])
        with c1:
            if band:
                st.markdown(f"Similarity bin **{band['bin']}** of the cross-validation: 68% of errors below "
                            f"**{band['q68']:.2f}**, 90% below **{band['q90']:.2f}**, 95% below "
                            f"**{band['q95']:.2f}** log units.")
            st.caption("Errors grow as compounds become less similar to any training compound (Morgan fingerprints, "
                       "radius 2). Below a similarity of 0.4 treat predictions as order-of-magnitude estimates.")
        with c2:
            cols = st.columns(len(ad["neighbours"]))
            for col, nb in zip(cols, ad["neighbours"]):
                with col:
                    st.markdown(f"<div class='molbox'>{mol_svg(nb['smiles'], w=170, h=130)}</div>", unsafe_allow_html=True)
                    st.caption(f"{nb['name'][:28] or nb['smiles'][:28]} · {nb['similarity']:.2f}")
    kd90 = math.log10(res["kd"])
    pi90 = ([10 ** (mu - q90), 10 ** (mu + q90)] if anchor else None if unsupported else
            [10 ** float(v) for v in predictor().interval(mu, q90, kd90)])
    report = dict(input=query, parent=res["parent"], oxidant=oxidant, model=which, pH=pH, T_C=t_c,
                  log10_k=round(mu, 3), log10_k_sd=round(sdv, 3), k=k, pi90=pi90,
                  k_over_kD=round(res["r"], 3), Ea_apparent_kJ=round(res["ea_app"], 2), pkas=res["sp"].pkas,
                  pka_source=res["sp"].source, max_similarity=round(smax, 3), in_training=ad["in_training"],
                  version=APP_VERSION)
    st.download_button("Download this prediction (JSON)", json.dumps(report, indent=1), file_name="ohm_prediction.json",
                       mime="application/json")

# ---------------------------------------------------------------------------------------------- batch
with tab_batch:
    st.markdown("Upload a CSV with a column **smiles** (optional: **name**, **pH**, **T_C**), or paste SMILES "
                "one per line. Missing pH and temperature take the values set above.")
    up = st.file_uploader("CSV file", type=["csv"])
    pasted = st.text_area("…or paste SMILES", height=120, placeholder="CC(=O)Oc1ccccc1C(=O)O\nOc1ccccc1")
    if st.button("Predict", type="primary"):
        if up is not None:
            df = pd.read_csv(up)
        else:
            df = pd.DataFrame({"smiles": [x.strip() for x in pasted.splitlines() if x.strip()]})
        if "smiles" not in df.columns or df.empty:
            st.error("No column 'smiles' found.")
        elif len(df) > 500:
            st.error("Please submit at most 500 rows at a time.")
        else:
            P = predictor()
            out = []
            prog = st.progress(0.0)
            for i, r in df.reset_index(drop=True).iterrows():
                ph_i = float(r["pH"]) if "pH" in df.columns and pd.notna(r.get("pH")) else pH
                t_i = float(r["T_C"]) + 273.15 if "T_C" in df.columns and pd.notna(r.get("T_C")) else T
                smi = str(r["smiles"])
                row = dict(name=r.get("name", ""), smiles=smi, pH=ph_i, T_C=round(t_i - 273.15, 2))
                try:
                    parent = P.parent_of(smi)
                    sp = P.speciation(parent, oxidant)
                    rt = P.rates(sp, [ph_i], [t_i], oxidant, which)
                    adr = P.applicability(parent, oxidant)
                    m_, s_ = float(rt.mean()[0, 0]), float(rt.sd()[0, 0])
                    q = adr["band"]["q90"] if adr["band"] and not adr["unsupported"] else float("nan")
                    kd_ = math.log10(float(np.sum(rt.alpha[0] * 10 ** rt.log10_kD[:, 0])))
                    lo_, hi_ = P.interval(m_, q, kd_)
                    row.update(parent=parent, log10_k=round(m_, 3), log10_k_sd=round(s_, 3), k=10 ** m_,
                               k_low90=10 ** lo_, k_high90=10 ** float(hi_),
                               max_similarity=round(adr["max_similarity"], 3), in_training=adr["in_training"],
                               pka_source=sp.source, pkas=";".join(f"{p:.2f}" for p in sp.pkas),
                               flags="; ".join(adr["flags"]))
                except Exception as e:  # noqa: BLE001
                    row.update(error=str(e)[:120])
                out.append(row)
                prog.progress((i + 1) / len(df))
            res_df = pd.DataFrame(out)
            st.dataframe(res_df, hide_index=True)
            st.download_button("Download results (CSV)", res_df.to_csv(index=False), file_name="ohm_batch.csv",
                               mime="text/csv")

# ---------------------------------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
#### What the model computes
OHM is a graph neural network that learns only what the kinetic laws leave open: for every heavy atom of every
protonation state, a rate constant at 25 °C and an activation barrier of its reaction channel. The laws of aqueous
kinetics, fixed and differentiable, compute the observable from these quantities:
""")
    st.latex(r"k_{\mathrm{act},s}(T)=\sum_{a\in s}k_a^{298}\,e^{-\frac{E_a}{R}\left(\frac1T-\frac1{298.15}\right)},\quad"
             r"\frac1{k_s}=\frac1{k_{\mathrm{act},s}}+\frac1{k_{\mathrm{D},s}(T)},\quad"
             r"k_{\mathrm{obs}}(\mathrm{pH},T)=\sum_s\alpha_s(\mathrm{pH})\,k_s(T)")
    st.markdown("""
The encounter limit $k_\\mathrm{D}$ follows from the molecular size and the viscosity of water
(Smoluchowski with Stokes–Einstein-type diffusion; a Debye factor for the charged SO₄•⁻); the fractions
$\\alpha_s$ follow from the pKa values. By construction no prediction exceeds the computed encounter limit, no pH
response appears for a compound that cannot ionise, and the apparent activation energy never falls below the part
that diffusion contributes, $r E_\\mathrm{D}$.

#### Training data and accuracy
* **•OH:** 2,798 audited aqueous rate constants of 1,195 compounds (1,598 protonation states), 275–358 K and
  pH 0–10.9, from a public compilation and 43 further sources, each resolved to the species and conditions it
  describes.
* **Unseen compounds** (fivefold cross-validation grouped by compound): mean absolute error 0.203 log units
  (RMSE 0.333, R² 0.71; 81% of predictions within a factor of two). Primary measurements at reported conditions:
  0.138, about 1.3 times the scatter between laboratories.
* **SO₄•⁻ (beta):** 772 rate constants of 394 compounds; 0.41 log units on unseen compounds.

#### Limitations
* Predictions are least reliable for compounds unlike any training compound; check the applicability-domain panel.
* pKa values are taken at 25 °C at all temperatures; for compounds outside the training data they come from the
  IUPAC dataset or are estimated (mean error 0.86 units) and can be edited.
* Site shares are latent quantities fitted to total rate constants and 48 measured site distributions.
* Aqueous phase only; no ionic-strength or matrix effects (carbonate, natural organic matter) are modelled. In
  scavenged water the rate constants of the scavengers fall with temperature too: correct both, or neither.
* The 90% intervals hold for the records as a whole; for slow reactions (k below 10⁸ M⁻¹ s⁻¹) they cover only about
  two thirds of the held-out values.

#### Citation, data and licences
If you use OHM, please cite the accompanying article (details will be added on publication). Code: MIT licence.
pKa values and the pKa estimator derive from the IUPAC Digitized pKa Dataset v2.4a (CC BY-NC 4.0, reproduced by
permission of the International Union of Pure and Applied Chemistry); ionisable-site patterns from dimorphite-dl
(Apache-2.0). Compound names are resolved through the PubChem PUG REST service; no inputs are stored by this app.
""")
