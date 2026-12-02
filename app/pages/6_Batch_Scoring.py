import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import F, kpi, licence_note, load_calibrated, load_csv, load_meta, load_sample, page_header

page_header("Batch Scoring", "Score a whole pipeline of applications at once and download the results", icon="📦")
meta = load_meta(); BASE = meta["test_prevalence"]; cal = load_calibrated()
latest = load_csv("pmms_monthly.csv").dropna().iloc[-1]
RAW_COLS = ["fico", "dti", "num_borrowers", "first_time_homebuyer", "orig_upb", "ltv", "cltv", "mi_pct", "orig_term", "orig_rate",
            "loan_purpose", "channel", "occupancy", "property_type", "num_units", "state", "valuation_method", "special_program", "market_rate_30y"]


@st.cache_data
def demo_batch(n: int = 1000) -> pd.DataFrame:
    s = load_sample()
    s = s[s.vintage == 2023].sample(n, random_state=7)
    d = pd.DataFrame({
        "application_id": [f"DEMO-{i:04d}" for i in range(1, n + 1)], "fico": s.fico, "dti": s.dti, "num_borrowers": s.num_borrowers,
        "first_time_homebuyer": np.where(s.first_time_homebuyer_y == 1, "Y", "N"), "orig_upb": np.round(np.exp(s.log_upb), -3),
        "ltv": s.ltv, "cltv": s.cltv, "mi_pct": s.mi_pct, "orig_term": s.orig_term, "orig_rate": s.orig_rate, "loan_purpose": s.loan_purpose,
        "channel": s.channel, "occupancy": s.occupancy, "property_type": s.property_type, "num_units": s.num_units, "state": s.state,
        "valuation_method": s.valuation_method, "special_program": s.special_program,
        "market_rate_30y": np.round(np.where(s.orig_term <= 180, s.orig_rate - s.sato + 0.7, s.orig_rate - s.sato), 3),
        "actual_outcome_90dpd": s[F.TARGET]})
    return d.reset_index(drop=True)


st.markdown("**1️⃣ Get data** — use the demo batch (1,000 real but de-identified 2023 loans, *with their true outcome*) or upload your own CSV.")
c1, c2 = st.columns(2)
src = c1.radio("Source", ["Demo batch (2023 loans)", "Upload my CSV"], horizontal=True)
template = demo_batch(5).drop(columns=["actual_outcome_90dpd"])
c2.download_button("⬇️ Download CSV template", template.to_csv(index=False).encode(), "application_template.csv", "text/csv")
if src == "Upload my CSV":
    up = st.file_uploader("CSV with the template's columns", type="csv")
    if up is None:
        st.info("Upload a file to continue, or switch to the demo batch."); licence_note(); st.stop()
    df = pd.read_csv(up)
    missing = [c for c in RAW_COLS if c not in df.columns and c != "market_rate_30y"]
    if missing:
        st.error(f"Missing columns: {missing}"); st.stop()
else:
    df = demo_batch()

m30 = df["market_rate_30y"] if "market_rate_30y" in df.columns else pd.Series(float(latest.pmms_30y), index=df.index)
spread = float(latest.pmms_30y - latest.pmms_15y)
raw = df.drop(columns=[c for c in ["application_id", "actual_outcome_90dpd", "market_rate_30y"] if c in df.columns]).assign(
    pmms_30y=m30.values, pmms_15y=(m30 - spread).values)
X = F.prepare_frame(raw)
df = df.assign(probability_of_default=cal.predict_proba(X)[:, 1])
flag_cut = st.slider("2️⃣ Flag the riskiest … % of this batch for manual review", 1, 50, 10)
th = np.quantile(df.probability_of_default, 1 - flag_cut / 100)
df["decision"] = np.where(df.probability_of_default >= th, "🔴 Review", np.where(df.probability_of_default > BASE, "🟡 Watch", "🟢 Standard"))
df["risk_decile"] = pd.qcut(df.probability_of_default.rank(method="first"), 10, labels=range(1, 11)).astype(int)

st.markdown("**3️⃣ Results**")
k = st.columns(4)
kpi(k[0], "Applications scored", f"{len(df):,}")
kpi(k[1], "Average PD", f"{df.probability_of_default.mean():.2%}", f"2023 average {BASE:.2%}", "amber")
kpi(k[2], "Sent to review", f"{(df.decision == '🔴 Review').sum():,}", f"PD ≥ {th:.2%}", "red")
if "actual_outcome_90dpd" in df.columns:
    caught = df.loc[df.decision == "🔴 Review", "actual_outcome_90dpd"].sum(); tot = df.actual_outcome_90dpd.sum()
    kpi(k[3], "Real defaults caught", f"{caught} / {tot}", f"{caught / max(tot, 1):.0%} by reviewing {flag_cut}% of files", "green")
else:
    kpi(k[3], "Highest PD in batch", f"{df.probability_of_default.max():.2%}", "", "green")

c1, c2 = st.columns(2)
fig = px.histogram(df, x="probability_of_default", nbins=40, color="decision",
                   color_discrete_map={"🔴 Review": "#e63946", "🟡 Watch": "#f4a261", "🟢 Standard": "#2a9d8f"})
fig.update_layout(title="Distribution of predicted risk", xaxis_tickformat=".1%", height=360, plot_bgcolor="white", legend_title="")
c1.plotly_chart(fig, width="stretch")
if "actual_outcome_90dpd" in df.columns:
    g = df.groupby("risk_decile").agg(predicted=("probability_of_default", "mean"), actual=("actual_outcome_90dpd", "mean")).reset_index()
    fig = px.bar(g.melt("risk_decile"), x="risk_decile", y="value", color="variable", barmode="group",
                 color_discrete_map={"predicted": "#457b9d", "actual": "#e63946"}, labels={"value": "default rate", "risk_decile": "risk decile (10 = riskiest)"})
    fig.update_layout(title="Predicted vs actual default rate by decile", yaxis_tickformat=".1%", height=360, plot_bgcolor="white", legend_title="")
else:
    g = df.groupby("state").probability_of_default.mean().sort_values(ascending=False).head(15).reset_index()
    fig = px.bar(g, x="state", y="probability_of_default", color_discrete_sequence=["#457b9d"])
    fig.update_layout(title="Average PD by state (top 15)", yaxis_tickformat=".1%", height=360, plot_bgcolor="white")
c2.plotly_chart(fig, width="stretch")

show = st.multiselect("Show decisions", ["🔴 Review", "🟡 Watch", "🟢 Standard"], default=["🔴 Review"])
out = df[df.decision.isin(show)].sort_values("probability_of_default", ascending=False)
st.dataframe(out.style.format({"probability_of_default": "{:.2%}"}).background_gradient(subset=["probability_of_default"], cmap="Reds"),
             hide_index=True, width="stretch", height=380)
st.download_button("⬇️ Download all scored applications (CSV)", df.to_csv(index=False).encode(), "scored_applications.csv", "text/csv", type="primary")
licence_note()
