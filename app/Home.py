"""Home page of the multi-page Streamlit app. Run with:  streamlit run app/Home.py"""
import plotly.graph_objects as go
import streamlit as st

from common import kpi, licence_note, load_meta, load_results, load_sample, page_header

page_header("Mortgage Risk Lab",
            "Will a brand-new US mortgage be 90+ days past due within its first 24 months? An end-to-end machine-learning "
            "pipeline on 150,000 Freddie Mac loans originated 2021–2023.", icon="🏠", hero=True)

meta, res, sample = load_meta(), load_results(), load_sample()
final = meta["final_model"]
c = st.columns(4)
kpi(c[0], "Loans analysed", "150,000", "6.4 M monthly payment records")
kpi(c[1], "2023 early-default rate", f"{meta['test_prevalence']:.2%}", "≈ 1 in 57 loans", "red")
kpi(c[2], f"PR-AUC · {final}", f"{res.loc[final, 'PR-AUC']:.3f}", f"{res.loc[final, 'PR-AUC'] / meta['test_prevalence']:.1f}× better than random", "green")
kpi(c[3], "Defaults in riskiest 10 %", f"{res.loc[final, 'Capture@top10%']:.0%}", f"ROC-AUC {res.loc[final, 'ROC-AUC']:.2f}", "amber")

st.write("")
left, right = st.columns([1.15, 1])
with left:
    st.subheader("Why this matters")
    st.markdown("""
A loan that is **90+ days late within two years** usually signals risk that was already visible on approval day.
Catching it early helps lenders **route risky files to manual review**, price risk fairly and **reach struggling borrowers sooner**.

This app lets you explore the data, see every preprocessing choice, retrain models live, score your own loan
application with a plain-English explanation, and decide how many loans a review team should check.
""")
    st.markdown("##### Start exploring")
    b = st.columns(4)
    b[0].page_link("pages/4_Predict_a_Loan.py", label="Score a loan", icon="🔮")
    b[1].page_link("pages/1_Data_Explorer.py", label="Explore the data", icon="📊")
    b[2].page_link("pages/5_Evaluation_Dashboard.py", label="See the results", icon="📈")
    b[3].page_link("pages/7_Your_Own_Dataset.py", label="Try your own data", icon="🧪")
with right:
    vint = sample.groupby("vintage")["target_90dpd_24m"].mean() * 100
    fig = go.Figure(go.Bar(x=[str(v) for v in vint.index], y=vint.values, marker_color=["#a8dadc", "#457b9d", "#e63946"],
                           text=[f"{v:.2f}%" for v in vint.values], textposition="outside"))
    fig.update_layout(title="Early-default rate nearly doubled after 2021", yaxis_title="% 90+ DPD within 24 m", height=330,
                      margin=dict(t=50, b=20), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")

st.subheader("How the pipeline works")
steps = [("📥", "Load & join", "3 sources: origination, 6.4 M monthly records, PMMS market rates"),
         ("🎯", "Build the label", "90+ DPD / REO / credit loss in the first 24 months after first payment"),
         ("🧹", "Clean & engineer", "Sentinel codes, impossible values, SATO, risk layers"),
         ("⏳", "Out-of-time split", "Train 2021–22H1 · tune 22H2 · test 2023"),
         ("🤖", "Train & tune", "Logistic regression, random forest, LightGBM"),
         ("🎚️", "Evaluate & calibrate", "PR-AUC, ROC, KS, bootstrap CIs, Platt calibration")]
cols = st.columns(6)
for col, (ic, t, d) in zip(cols, steps):
    col.markdown(f'<div class="step"><div class="n">{ic}</div><b>{t}</b><br><span style="font-size:.85rem;color:#555">{d}</span></div>',
                 unsafe_allow_html=True)

st.write("")
with st.expander("🧭 What is on each page?"):
    st.markdown("""
| Page | What you can do |
|---|---|
| 📊 **Data Explorer** | US map of default rates, distributions, risk bands, correlation heat-map, summary statistics |
| 🧹 **Preprocessing** | Every cleaning / feature-engineering step and a live pipeline you can reconfigure |
| 🏋️ **Model Training** | Pick an algorithm and its hyperparameters and retrain on an out-of-time split |
| 🔮 **Predict a Loan** | Risk gauge, plain-English explanation, what-if scenarios and side-by-side comparison of applications |
| 📦 **Batch Scoring** | Upload a CSV of applications and download risk scores for all of them |
| 📈 **Evaluation Dashboard** | ROC / PR curves, threshold explorer, calibration, importance and a cost–benefit calculator |
| 🧪 **Your Own Dataset** | Bonus: upload any CSV → automatic profile, statistics, charts, correlations and three quick baseline models |
""")
licence_note()
