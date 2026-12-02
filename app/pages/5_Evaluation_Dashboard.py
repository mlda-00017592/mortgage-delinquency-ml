import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from common import COLORS, licence_note, load_csv, load_meta, load_results, load_scores, page_header

page_header("Evaluation Dashboard", "Tuned models scored once on the untouched 2023 test set (50,000 loans)", icon="📈")
meta, res, sc = load_meta(), load_results(), load_scores()
y = sc["y"].values.astype(int)
models = ["Logistic Regression", "Random Forest", "LightGBM"]
final = meta["final_model"]

k = st.columns(5)
k[0].metric("Final model", final)
k[1].metric("PR-AUC", f"{res.loc[final, 'PR-AUC']:.3f}", f"baseline {y.mean():.3f}", delta_color="off")
k[2].metric("ROC-AUC", f"{res.loc[final, 'ROC-AUC']:.3f}")
k[3].metric("KS", f"{res.loc[final, 'KS']:.3f}")
k[4].metric("Capture in top 10%", f"{res.loc[final, 'Capture@top10%']:.0%}")

st.subheader("Model comparison (test 2023)")
fmt = {c: "{:.4f}" for c in res.columns}
st.dataframe(res.style.format(fmt).highlight_max(axis=0, subset=["TPR (Recall)", "Precision", "F1", "ROC-AUC", "PR-AUC", "KS", "Capture@top10%"], color="#d4edda")
             .highlight_min(axis=0, subset=["Brier"], color="#d4edda"), width="stretch")
ci = load_csv("bootstrap_ci.csv")
st.caption("Bootstrap 95% CI of PR-AUC (500 resamples): " + " · ".join(f"**{r.model}** {r['2.5%']:.3f}–{r['97.5%']:.3f}" for _, r in ci.iterrows()))

c1, c2 = st.columns(2)
roc, pr = go.Figure(), go.Figure()
for m in models:
    f, t, _ = roc_curve(y, sc[m]); roc.add_scatter(x=f, y=t, name=f"{m} ({res.loc[m, 'ROC-AUC']:.3f})", line_color=COLORS[m])
    p, r, _ = precision_recall_curve(y, sc[m]); pr.add_scatter(x=r, y=p, name=f"{m} ({res.loc[m, 'PR-AUC']:.3f})", line_color=COLORS[m])
roc.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), showlegend=False)
pr.add_hline(y=y.mean(), line_dash="dash", line_color="grey", annotation_text="random")
roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate", height=420, legend=dict(x=.35, y=.05))
pr.update_layout(title="Precision–Recall curve", xaxis_title="Recall", yaxis_title="Precision", height=420, legend=dict(x=.35, y=.95))
c1.plotly_chart(roc, width="stretch"); c2.plotly_chart(pr, width="stretch")

st.subheader("Choose an operating threshold")
c1, c2 = st.columns([1, 2])
m = c1.selectbox("Model", models, index=models.index(final))
mode = c1.radio("Set threshold by", ["Share of loans flagged", "Probability"], horizontal=False)
s = sc[m].values
if mode == "Share of loans flagged":
    q = c1.slider("Flag the riskiest … % of loans", 1, 50, 10) / 100
    th = float(np.quantile(s, 1 - q))
else:
    th = c1.slider("Probability threshold", 0.0, float(np.quantile(s, .999)), float(meta["thresholds"][m]), 0.001, format="%.3f")
yhat = (s >= th).astype(int)
tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
c1.metric("Threshold", f"{th:.4f}")
c1.metric("Recall (defaults caught)", f"{tp / (tp + fn):.1%}", f"{tp} of {tp + fn}", delta_color="off")
c1.metric("Precision (flag accuracy)", f"{tp / max(tp + fp, 1):.1%}")
c1.metric("Specificity (TNR)", f"{tn / (tn + fp):.1%}")
cm = px.imshow([[tn, fp], [fn, tp]], text_auto=",d", x=["Predicted performing", "Predicted 90+ DPD"], y=["Actual performing", "Actual 90+ DPD"],
               color_continuous_scale="Blues", aspect="auto")
cm.update_layout(title=f"Confusion matrix — {m}", coloraxis_showscale=False, height=330)
c2.plotly_chart(cm, width="stretch")
ths = np.quantile(s, np.linspace(.5, .995, 60))
curve = pd.DataFrame([{"threshold": t_, "recall": ((s >= t_) & (y == 1)).sum() / y.sum(),
                       "precision": ((s >= t_) & (y == 1)).sum() / max((s >= t_).sum(), 1)} for t_ in ths])
fig = px.line(curve, x="threshold", y=["recall", "precision"], title="Recall / precision trade-off")
fig.add_vline(x=th, line_dash="dash"); fig.update_layout(height=300, yaxis_tickformat=".0%", legend_title="")
c2.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
cal = go.Figure()
for mm in models:
    fo, mp = calibration_curve(y, sc[mm], n_bins=10, strategy="quantile"); cal.add_scatter(x=mp, y=fo, mode="lines+markers", name=mm, line_color=COLORS[mm])
lim = float(max(sc[models].quantile(.99).max(), .05)); cal.add_scatter(x=[0, lim], y=[0, lim], line=dict(dash="dash", color="grey"), showlegend=False)
cal.update_layout(title="Calibration by decile", xaxis_title="Mean predicted probability", yaxis_title="Observed default rate", height=420)
c1.plotly_chart(cal, width="stretch")
with c1.expander("Post-processing: calibration of raw scores (fitted on 2022H2, scored on 2023)"):
    st.dataframe(load_csv("calibration.csv").round(5), hide_index=True, width="stretch")
    st.caption("Class weighting inflates raw scores; sigmoid (Platt) calibration restores realistic PDs without changing the ranking.")
imp = load_csv("permutation_importance.csv", index_col=0).sort_values("importance").tail(15)
fig = px.bar(imp, x="importance", y=imp.index, orientation="h", color_discrete_sequence=["#55A868"],
             title=f"{final}: permutation importance (drop in PR-AUC)")
fig.update_layout(height=420, yaxis_title="")
c2.plotly_chart(fig, width="stretch")

st.subheader("💰 Cost–benefit calculator: how many loans should we review?")
st.caption("Turn the model into a business decision. Reviewing a file costs money; catching a future default lets the lender "
           "decline, restructure or price it, avoiding part of the loss. All values are adjustable assumptions.")
c1, c2, c3, c4 = st.columns(4)
loss = c1.number_input("Loss per early default ($)", 5000, 300000, 50000, 5000)
avoid = c2.slider("Share of that loss a review avoids", 5, 100, 30, 5) / 100
cost = c3.number_input("Cost of one manual review ($)", 10, 5000, 300, 10)
mm = c4.selectbox("Model ", models, index=models.index(final))
order = np.argsort(-sc[mm].values); yy = y[order]; n = len(yy)
shares = np.linspace(0.005, 0.6, 120)
rows = []
for q in shares:
    k = int(n * q); tp = yy[:k].sum()
    rows.append({"share reviewed": q, "net benefit per 10k loans": (tp * loss * avoid - k * cost) / n * 10000, "defaults caught": tp / y.sum()})
cb = pd.DataFrame(rows); best = cb.loc[cb["net benefit per 10k loans"].idxmax()]
fig = go.Figure()
fig.add_scatter(x=cb["share reviewed"], y=cb["net benefit per 10k loans"], mode="lines", line=dict(width=4, color="#1d3557"), name="net benefit")
fig.add_vline(x=best["share reviewed"], line_dash="dash", line_color="#e63946")
fig.add_hline(y=0, line_color="grey")
fig.update_layout(height=380, xaxis_tickformat=".0%", yaxis_tickprefix="$", plot_bgcolor="white", showlegend=False,
                  xaxis_title="Share of applications sent to manual review", yaxis_title="Net benefit per 10,000 applications")
c1, c2 = st.columns([2, 1])
c1.plotly_chart(fig, width="stretch")
if best["net benefit per 10k loans"] > 0:
    c2.markdown(f'<div class="explain"><h4>📌 Recommendation</h4>Review the riskiest <b>{best["share reviewed"]:.1%}</b> of applications.<br><br>'
                f'This catches <b>{best["defaults caught"]:.0%}</b> of future early defaults and is worth about '
                f'<b>${best["net benefit per 10k loans"]:,.0f}</b> per 10,000 applications under these assumptions.</div>', unsafe_allow_html=True)
else:
    c2.warning("Under these assumptions reviews cost more than they save — lower the review cost or raise the loss avoided.")

st.subheader("Default rate by predicted-risk decile")
dec = pd.DataFrame({"y": y, "s": sc[m]}); dec["decile"] = pd.qcut(dec.s.rank(method="first"), 10, labels=range(1, 11))
g = dec.groupby("decile", observed=True).y.mean().reset_index()
fig = px.bar(g, x="decile", y="y", labels={"y": "Observed default rate", "decile": "Risk decile (10 = riskiest)"}, color_discrete_sequence=["#C44E52"])
fig.update_layout(yaxis_tickformat=".1%", height=350)
st.plotly_chart(fig, width="stretch")
licence_note()
