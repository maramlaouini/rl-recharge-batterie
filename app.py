"""Démo : recharge intelligente d'une voiture électrique.   ->   streamlit run app.py"""
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from battery_rl import (ChargingEnv, CheapHoursPolicy, Config, ImmediatePolicy, QPolicy, evaluate,
                        make_scenarios, q_learning, run_episode)

st.set_page_config(page_title="Recharge intelligente", page_icon="🔋", layout="wide")

GREEN, GREY, AMBER, INK, MUTED = "#059669", "#94a3b8", "#f59e0b", "#0f172a", "#64748b"
TARIFS = {"Marché": "spot", "Heures creuses": "hphc", "Pic du soir": "pic_soir"}
MODEL_DIR = Path(__file__).parent / ".modeles"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
.block-container { max-width: 1100px; padding-top: 2rem; }
.hero h1 { font-size: 2rem; font-weight: 700; color: #0f172a; margin: 0; letter-spacing: -0.02em; }
.hero p { color: #64748b; font-size: 1.05rem; margin: .3rem 0 1.4rem; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: .6rem 0 1.2rem; }
@media (max-width: 800px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
.kpi { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 16px 18px;
       box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.kpi .label { font-size: .82rem; color: #64748b; font-weight: 500; }
.kpi .value { font-size: 1.75rem; font-weight: 700; color: #0f172a; margin-top: 2px; }
.kpi .sub { font-size: .8rem; color: #64748b; }
.kpi.accent { background: #ecfdf5; border-color: #a7f3d0; }
.kpi.accent .value { color: #047857; }
.section { font-size: 1.1rem; font-weight: 600; color: #0f172a; margin: 1.4rem 0 .2rem; }
.hint { color: #64748b; font-size: .9rem; margin-bottom: .4rem; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ modèle (entraîné une fois, gardé sur disque)
def make_env(tarif: str, depart: int) -> ChargingEnv:
    return ChargingEnv(Config(profile=tarif, departure_hour=depart))


@st.cache_resource(show_spinner=False)
def get_agent(tarif: str, depart: int):
    path = MODEL_DIR / f"q_{tarif}_{depart}h.npy"
    if path.exists():
        return np.load(path)
    with st.spinner("L'agent apprend à charger malin… (une seule fois, environ 20 s)"):
        Q, _ = q_learning(make_env(tarif, depart), seed=0)
    MODEL_DIR.mkdir(exist_ok=True)
    np.save(path, Q)
    return Q


@st.cache_data(show_spinner=False)
def average_costs(tarif: str, depart: int):
    env = make_env(tarif, depart)
    pols = [ImmediatePolicy(), CheapHoursPolicy(), QPolicy(get_agent(tarif, depart))]
    res = evaluate(env, pols, make_scenarios(env, 300, seed=2024))
    return {p.name: float(res[p.name]["total"].mean()) for p in pols}


# ------------------------------------------------------------------ en-tête et réglages
st.markdown('<div class="hero"><h1>🔋 Recharge intelligente</h1>'
            '<p>Branchée à 18 h, prête au départ à 80 %. L\'agent IA choisit quand charger pour payer le moins possible.</p></div>',
            unsafe_allow_html=True)

st.session_state.setdefault("nuit", 42)
c1, c2, c3, c4 = st.columns([3, 1.6, 4, 1.8], vertical_alignment="bottom")
soc0 = c1.slider("Batterie à l'arrivée", 0, 75, 20, 5, format="%d %%")
depart = c2.selectbox("Départ", [6, 7, 8, 9], index=1, format_func=lambda h: f"{h} h")
tarif_label = c3.segmented_control("Tarif", list(TARIFS), default="Marché") or "Marché"
if c4.button("🎲 Autre nuit", width="stretch"):
    st.session_state.nuit = int(np.random.default_rng().integers(10_000))

tarif = TARIFS[tarif_label]
env = make_env(tarif, depart)
Q = get_agent(tarif, depart)
cfg = env.cfg
prices = env.sample_prices(np.random.default_rng(st.session_state.nuit))
soc0_level = int(round(soc0 / 100 * cfg.n_levels))

cost_ai, tr_ai = run_episode(env, QPolicy(Q), soc0_level, prices)
cost_std, tr_std = run_episode(env, ImmediatePolicy(), soc0_level, prices)
saving = cost_std - cost_ai
pct = 100 * saving / cost_std if cost_std > 0 else 0.0

# ------------------------------------------------------------------ chiffres clés
st.markdown(f"""
<div class="kpis">
  <div class="kpi accent"><div class="label">Coût avec l'agent IA</div><div class="value">{cost_ai:.2f} €</div>
       <div class="sub">pour cette nuit</div></div>
  <div class="kpi"><div class="label">Coût charge classique</div><div class="value">{cost_std:.2f} €</div>
       <div class="sub">charge dès le branchement</div></div>
  <div class="kpi accent"><div class="label">Économie</div><div class="value">−{pct:.0f} %</div>
       <div class="sub">{saving:.2f} € économisés</div></div>
  <div class="kpi"><div class="label">Batterie au départ</div><div class="value">{100 * tr_ai['soc'][-1]:.0f} %</div>
       <div class="sub">objectif 80 % à {depart} h</div></div>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ graphiques de la nuit
hours = [f"{h} h" for h in cfg.hours()]
layout = dict(template="plotly_white", height=340, margin=dict(l=10, r=10, t=10, b=10),
              font=dict(family="Inter, sans-serif", color=INK), hovermode="x unified",
              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))

st.markdown('<div class="section">Quand la voiture charge</div>'
            '<div class="hint">Barres : prix de l\'électricité heure par heure. Lignes : puissance de charge.</div>',
            unsafe_allow_html=True)
fig = go.Figure()
fig.add_bar(x=hours, y=prices * 100, name="Prix (c€/kWh)", marker_color="#e2e8f0", yaxis="y2",
            hovertemplate="%{y:.1f} c€/kWh")
fig.add_scatter(x=hours, y=tr_std["power"], name="Charge classique", line=dict(color=GREY, width=3, shape="hvh"),
                hovertemplate="%{y:.1f} kW")
fig.add_scatter(x=hours, y=tr_ai["power"], name="Agent IA", line=dict(color=GREEN, width=4, shape="hvh"),
                hovertemplate="%{y:.1f} kW")
fig.update_layout(**layout,
                  yaxis=dict(title="Puissance (kW)", range=[0, 11], side="left", overlaying="y2"),
                  yaxis2=dict(title="Prix (c€/kWh)", side="right", showgrid=False, rangemode="tozero"))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

st.markdown('<div class="section">Niveau de la batterie</div>', unsafe_allow_html=True)
x2 = hours + [f"{depart} h (départ)"]
fig2 = go.Figure()
fig2.add_hline(y=80, line=dict(color=MUTED, dash="dot"), annotation_text="objectif 80 %", annotation_position="top left")
fig2.add_scatter(x=x2, y=100 * np.r_[tr_std["soc_start"], tr_std["soc"]], name="Charge classique",
                 line=dict(color=GREY, width=3), mode="lines+markers", hovertemplate="%{y:.0f} %")
fig2.add_scatter(x=x2, y=100 * np.r_[tr_ai["soc_start"], tr_ai["soc"]], name="Agent IA",
                 line=dict(color=GREEN, width=4), mode="lines+markers", hovertemplate="%{y:.0f} %")
fig2.update_layout(**layout)
fig2.update_layout(height=300, yaxis=dict(title="Batterie (%)", range=[0, 100]))
st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

# ------------------------------------------------------------------ bilan sur beaucoup de nuits
avg = average_costs(tarif, depart)
labels = {"Charge immédiate": "Charge classique", "Règle heures creuses": "Heures creuses", "Agent Q-learning": "Agent IA"}
gain = 100 * (1 - avg["Agent Q-learning"] / avg["Charge immédiate"])
st.markdown(f'<div class="section">Sur 300 nuits simulées</div>'
            f'<div class="hint">En moyenne, l\'agent IA réduit la facture de <b style="color:{GREEN}">{gain:.0f} %</b> '
            f'par rapport à une charge classique.</div>', unsafe_allow_html=True)
fig3 = go.Figure(go.Bar(
    y=[labels[k] for k in avg], x=list(avg.values()), orientation="h",
    marker_color=[GREY, AMBER, GREEN], text=[f"{v:.2f} €" for v in avg.values()], textposition="outside",
    hovertemplate="%{x:.2f} € par nuit<extra></extra>"))
fig3.update_layout(**layout)
fig3.update_layout(height=220, showlegend=False, xaxis=dict(title="Coût moyen par nuit (€)", range=[0, max(avg.values()) * 1.2]))
st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})
