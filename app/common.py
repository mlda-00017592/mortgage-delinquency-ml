"""Shared helpers for the Streamlit pages: paths, cached loaders, styling, splash screen."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
ASSETS = APP_DIR / "assets"
sys.path.insert(0, str(ROOT / "src"))

from mortgage import features as F  # noqa: E402

STUDENT_ID = "00017592"
APP_NAME = "Mortgage Risk Lab"
MODEL_FILES = {
    "Logistic Regression": "model_logistic_regression.joblib",
    "Random Forest": "model_random_forest.joblib",
    "LightGBM": "model_lightgbm.joblib",
}
COLORS = {"Logistic Regression": "#4C72B0", "Random Forest": "#2A9D8F", "LightGBM": "#E63946", "Dummy (prior)": "#8C8C8C"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; }
/* hero banner */
.hero { background: linear-gradient(120deg, #1d3557 0%, #457b9d 55%, #e63946 130%); color: white; padding: 2.2rem 2.4rem;
        border-radius: 22px; box-shadow: 0 12px 30px rgba(29,53,87,.25); animation: rise .8s ease-out; margin-bottom: 1.2rem; }
.hero h1 { color: white !important; font-weight: 800; font-size: 2.4rem; margin: 0 0 .4rem 0; }
.hero p { font-size: 1.08rem; opacity: .92; margin: 0; }
.hero .tag { display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); border-radius: 999px;
             padding: .2rem .8rem; font-size: .8rem; margin-bottom: .8rem; letter-spacing: .05em; }
/* KPI cards */
.kpi { background: white; border-radius: 18px; padding: 1.1rem 1.2rem; box-shadow: 0 6px 18px rgba(0,0,0,.07);
       border-top: 5px solid #457b9d; animation: rise .9s ease-out both; height: 100%; }
.kpi .v { font-size: 2.0rem; font-weight: 800; color: #1d3557; line-height: 1.1; }
.kpi .l { font-size: .85rem; color: #6c757d; text-transform: uppercase; letter-spacing: .04em; }
.kpi .s { font-size: .85rem; color: #2a9d8f; margin-top: .2rem; }
.kpi.red { border-top-color: #e63946; } .kpi.green { border-top-color: #2a9d8f; } .kpi.amber { border-top-color: #f4a261; }
/* step cards */
.step { background: #f8f9fb; border-radius: 16px; padding: 1rem 1.1rem; border-left: 5px solid #457b9d; height: 100%;
        transition: transform .2s ease, box-shadow .2s ease; }
.step:hover { transform: translateY(-4px); box-shadow: 0 10px 22px rgba(0,0,0,.08); }
.step b { color: #1d3557; } .step .n { font-size: 1.6rem; }
/* explainer box */
.explain { background: linear-gradient(135deg, #fff 0%, #f1f6fb 100%); border: 1px solid #dbe7f3; border-radius: 18px;
           padding: 1.2rem 1.4rem; animation: rise .6s ease-out; }
.explain h4 { margin-top: 0; color: #1d3557; }
.pill { display:inline-block; padding:.15rem .65rem; border-radius:999px; font-size:.8rem; font-weight:600; margin:.1rem .2rem .1rem 0; }
.pill.up { background:#fde2e4; color:#c1121f; } .pill.down { background:#d8f3dc; color:#1b7a43; }
.footer-note { color:#8a94a6; font-size:.78rem; margin-top:2rem; border-top:1px solid #eee; padding-top:.6rem; }
@keyframes rise { from { opacity:0; transform: translateY(14px);} to { opacity:1; transform:none;} }
/* splash */
#splash { position: fixed; inset: 0; z-index: 999999; display:flex; flex-direction:column; align-items:center; justify-content:center;
          background: radial-gradient(circle at 30% 20%, #457b9d 0%, #1d3557 60%, #0b1726 100%); color:white;
          animation: splashOut 3.2s ease-in-out forwards; pointer-events: none; }
#splash .logo { font-size: 4.5rem; animation: pop 1.2s ease-out; }
#splash .t { font-size: 2.6rem; font-weight: 800; letter-spacing: .02em; animation: rise 1s .2s ease-out both; }
#splash .s { font-size: 1.05rem; opacity:.85; margin-top:.4rem; animation: rise 1s .5s ease-out both; }
#splash .bar { width: 260px; height: 5px; background: rgba(255,255,255,.2); border-radius: 9px; margin-top: 1.6rem; overflow:hidden; }
#splash .bar div { height:100%; width:0; background: linear-gradient(90deg,#a8dadc,#e63946); animation: load 2.4s ease-out forwards; }
@keyframes load { to { width:100%; } }
@keyframes pop { 0%{transform:scale(.3) rotate(-20deg);opacity:0} 70%{transform:scale(1.15) rotate(5deg);opacity:1} 100%{transform:scale(1)} }
@keyframes splashOut { 0%,78% { opacity:1; visibility: visible;} 100% { opacity:0; visibility:hidden; } }
</style>
"""

SPLASH = f"""
<div id="splash">
  <div class="logo">🏠📉</div>
  <div class="t">{APP_NAME}</div>
  <div class="s">Early mortgage-delinquency prediction · Freddie Mac 2021–2023</div>
  <div class="s">ML & Data Analytics CW1 · Student ID {STUDENT_ID}</div>
  <div class="bar"><div></div></div>
</div>
"""


def page_header(title: str, subtitle: str, icon: str = "🏠", hero: bool = False) -> None:
    st.set_page_config(page_title=f"{title} · {APP_NAME}", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if not st.session_state.get("splash_shown"):
        st.markdown(SPLASH, unsafe_allow_html=True)
        st.session_state["splash_shown"] = True
    with st.sidebar:
        st.markdown(f"### {icon} {APP_NAME}")
        st.caption(f"ML CW1 · Student ID {STUDENT_ID}")
    if hero:
        st.markdown(f'<div class="hero"><span class="tag">MACHINE LEARNING · CREDIT RISK</span><h1>{icon} {title}</h1><p>{subtitle}</p></div>',
                    unsafe_allow_html=True)
    else:
        st.title(f"{icon} {title}")
        st.caption(subtitle)


def kpi(col, label: str, value: str, sub: str = "", tone: str = "") -> None:
    col.markdown(f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


@st.cache_data
def load_sample() -> pd.DataFrame:
    return pd.read_parquet(ASSETS / "app_sample.parquet")


@st.cache_data
def load_meta() -> dict:
    return json.loads((ASSETS / "meta.json").read_text())


@st.cache_data
def load_results() -> pd.DataFrame:
    return pd.read_csv(ASSETS / "test_results.csv").set_index("Algorithm")


@st.cache_data
def load_scores() -> pd.DataFrame:
    return pd.read_parquet(ASSETS / "test_scores.parquet")


@st.cache_data
def load_csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(ASSETS / name, **kw)


@st.cache_resource
def load_model(name: str):
    return joblib.load(ASSETS / MODEL_FILES[name])


@st.cache_resource
def load_calibrated():
    return joblib.load(ASSETS / "model_final_calibrated.joblib")


def licence_note() -> None:
    st.markdown(
        f'<div class="footer-note">Data: Freddie Mac Single-Family Loan-Level Dataset (sample files, Release 48) and Freddie Mac PMMS, '
        f"used for non-commercial academic purposes. The app ships only a de-identified 20,000-loan modelling sample (no loan IDs, ZIP codes, "
        f"MSAs or dates) and aggregated results. {APP_NAME} · Student ID {STUDENT_ID}</div>", unsafe_allow_html=True)
