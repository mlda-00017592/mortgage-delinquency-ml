import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import F, licence_note, load_csv, load_sample, page_header

page_header("Data Explorer", "Interactive look at a de-identified 20,000-loan sample of the modelling table (2021–2023)", icon="📊")
df = load_sample()

with st.sidebar:
    st.header("Filters")
    vint = st.multiselect("Vintage", [2021, 2022, 2023], default=[2021, 2022, 2023])
    occ = st.multiselect("Occupancy", sorted(df.occupancy.dropna().unique()), default=sorted(df.occupancy.dropna().unique()))
    purpose = st.multiselect("Loan purpose", sorted(df.loan_purpose.dropna().unique()), default=sorted(df.loan_purpose.dropna().unique()))
d = df[df.vintage.isin(vint) & df.occupancy.isin(occ) & df.loan_purpose.isin(purpose)]
if d.empty:
    st.warning("No loans match the filters."); st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Loans", f"{len(d):,}")
c2.metric("90+ DPD within 24m", f"{d[F.TARGET].sum():,}")
c3.metric("Default rate", f"{d[F.TARGET].mean():.2%}")
c4.metric("Median FICO", f"{d.fico.median():.0f}")

tab0, tab1, tab2, tab3, tab4 = st.tabs(["🗺️ US map", "📈 Distributions", "🎯 Default rate by band", "🔗 Correlations", "📋 Summary statistics"])
labels = {"P": "Primary", "I": "Investor", "S": "Second home"}

with tab0:
    metric = st.radio("Colour states by", ["Early-default rate", "Average FICO", "Average LTV", "Average DTI", "Number of loans"], horizontal=True)
    g = d.groupby("state").agg(loans=(F.TARGET, "size"), default_rate=(F.TARGET, "mean"), fico=("fico", "mean"), ltv=("ltv", "mean"), dti=("dti", "mean")).reset_index()
    col = {"Early-default rate": "default_rate", "Average FICO": "fico", "Average LTV": "ltv", "Average DTI": "dti", "Number of loans": "loans"}[metric]
    g_map = g[g.loans >= 30] if col != "loans" else g
    fig = px.choropleth(g_map, locations="state", locationmode="USA-states", scope="usa", color=col,
                        color_continuous_scale="RdYlGn_r" if col in ("default_rate", "ltv", "dti") else "Blues",
                        hover_data={"loans": True, "default_rate": ":.2%", "fico": ":.0f", "ltv": ":.1f", "dti": ":.1f"})
    fig.update_layout(height=520, margin=dict(t=10, b=0, l=0, r=0), coloraxis_colorbar=dict(title=metric,
                      tickformat=".1%" if col == "default_rate" else None))
    st.plotly_chart(fig, width="stretch")
    st.caption("States with fewer than 30 loans in the filtered sample are left blank to avoid noisy rates.")
    top = g[g.loans >= 100].sort_values("default_rate", ascending=False)
    if len(top) >= 3:
        st.markdown(f"🔺 Highest early-default rates: **{', '.join(f'{r.state} ({r.default_rate:.2%})' for r in top.head(3).itertuples())}** · "
                    f"🔻 lowest: **{', '.join(f'{r.state} ({r.default_rate:.2%})' for r in top.tail(3).itertuples())}** (states with ≥ 100 loans).")

with tab1:
    num = st.selectbox("Variable", F.NUM_FEATURES, index=0)
    col1, col2 = st.columns(2)
    fig = px.histogram(d, x=num, color=d[F.TARGET].map({0: "Performing", 1: "90+ DPD"}), histnorm="probability density",
                       barmode="overlay", nbins=50, opacity=.6, color_discrete_sequence=["#4C72B0", "#C44E52"])
    fig.update_layout(legend_title="", title=f"Distribution of {num} by outcome")
    col1.plotly_chart(fig, width="stretch")
    fig = px.box(d, x=d[F.TARGET].map({0: "Performing", 1: "90+ DPD"}), y=num, color=d[F.TARGET].map({0: "Performing", 1: "90+ DPD"}),
                 color_discrete_sequence=["#4C72B0", "#C44E52"], points=False)
    fig.update_layout(showlegend=False, xaxis_title="", title=f"{num}: box plot")
    col2.plotly_chart(fig, width="stretch")
    x2 = st.selectbox("Scatter: second variable", [c for c in F.NUM_FEATURES if c != num], index=2)
    s = d.sample(min(len(d), 6000), random_state=1)
    fig = px.scatter(s, x=num, y=x2, color=s[F.TARGET].map({0: "Performing", 1: "90+ DPD"}), opacity=.45,
                     color_discrete_sequence=["#9db4d6", "#C44E52"])
    fig.update_layout(legend_title="", title=f"{num} vs {x2} (up to 6,000 loans)")
    st.plotly_chart(fig, width="stretch")

with tab2:
    var = st.selectbox("Group by", ["fico", "ltv", "dti", "sato", "orig_rate", "risk_layers", "occupancy", "loan_purpose",
                                    "channel", "property_type", "state", "first_time_homebuyer_y", "num_borrowers"])
    if var in ["fico", "ltv", "dti", "sato", "orig_rate"]:
        nb = st.slider("Number of quantile bins", 4, 12, 8)
        g = d.groupby(pd.qcut(d[var], nb, duplicates="drop"), observed=True)[F.TARGET].agg(["mean", "size"])
        g.index = g.index.astype(str)
    else:
        g = d.groupby(var)[F.TARGET].agg(["mean", "size"]); g = g[g["size"] >= 50]; g.index = g.index.astype(str)
    fig = px.bar(g.reset_index(), x=var, y="mean", hover_data=["size"], labels={"mean": "Default rate"}, color_discrete_sequence=["#C44E52"])
    fig.update_layout(yaxis_tickformat=".1%", title=f"Default rate by {var}")
    st.plotly_chart(fig, width="stretch")
    st.caption("Bars with fewer than 50 loans are hidden.")

with tab3:
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
    cm = d[F.NUM_FEATURES + [F.TARGET]].corr(method=method)
    fig = px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=620, title=f"{method.title()} correlation matrix")
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Strongest correlations with the target**")
    st.dataframe(cm[F.TARGET].drop(F.TARGET).sort_values(key=np.abs, ascending=False).to_frame("corr").round(3))

with tab4:
    st.markdown("Summary statistics of the full 150,000-loan dataset (sentinel codes removed)")
    st.dataframe(load_csv("summary_stats.csv", index_col=0))
    st.markdown("Summary of the filtered sample")
    st.dataframe(d[F.NUM_FEATURES].describe().T.round(3))
licence_note()
