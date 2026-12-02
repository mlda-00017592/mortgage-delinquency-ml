import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from common import F, licence_note, load_sample, page_header

page_header("Preprocessing & Feature Engineering", "Every transformation applied between the raw files and the models", icon="🧹")
df = load_sample()

st.subheader("1. Cleaning steps applied to the raw files")
st.dataframe(pd.DataFrame([
    ["Sentinel codes → missing", "FICO 9999, DTI 999, LTV/CLTV 999, MI 999, categorical 9 / 99", "Codes are not numbers; a FICO of 9999 would distort every model"],
    ["Correct impossible values", "LTV/CLTV > 105 % → missing; CLTV < LTV → CLTV = LTV", "Logical constraints in the Freddie Mac data dictionary"],
    ["Missing flags", "fico_missing, dti_missing (DTI 999 also means DTI > 65 %)", "Missingness itself carries credit information"],
    ["Drop constant columns", "Prepayment penalty, amortisation type, HARP, interest-only, VantageScore (all 9999)", "Zero variance → zero information"],
    ["Drop identifiers / privacy", "Loan id, ZIP3, MSA code, maturity date, Pre-HARP id", "Identifiers, redundancy, privacy"],
    ["Leakage control", "Only origination fields are features; servicer name & all monthly fields excluded", "Model must work for a brand-new application"],
], columns=["Step", "Detail", "Why"]), hide_index=True, width="stretch")

st.subheader("2. Engineered features")
c1, c2 = st.columns([1, 1])
with c1:
    st.markdown("""
* **`sato`** = loan rate − PMMS market rate in the origination month (spread at origination)
* **`log_upb`** = log of loan amount (removes skew)
* **`second_lien`** = CLTV > LTV
* **`high_ltv_no_mi`** = LTV > 80 % without mortgage insurance
* **`risk_layers`** = number of weak spots (FICO<680, LTV>90, DTI>43, DTI missing, investor, first-time buyer)
""")
with c2:
    feat = st.selectbox("Default rate by engineered feature", ["sato", "risk_layers", "log_upb", "second_lien", "high_ltv_no_mi"])
    if df[feat].nunique() > 12:
        g = df.groupby(pd.qcut(df[feat], 10, duplicates="drop"), observed=True)[F.TARGET].mean(); g.index = g.index.astype(str)
    else:
        g = df.groupby(feat)[F.TARGET].mean()
    fig = px.bar(g.reset_index(), x=feat, y=F.TARGET, color_discrete_sequence=["#C44E52"], labels={F.TARGET: "Default rate"})
    fig.update_layout(yaxis_tickformat=".1%", height=330, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")

st.subheader("3. Try the preprocessing choices yourself")
st.caption("The pipeline is fitted on the training part (2021–2022 H1) only, then applied to the rest — exactly as in the notebook.")
c1, c2, c3 = st.columns(3)
imp = c1.selectbox("Numeric imputation", ["median", "mean", "most_frequent"])
scaler_name = c2.selectbox("Scaling", ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"])
minf = c3.slider("One-hot: group categories with fewer than N loans", 1, 500, 100)
scalers = {"StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler(), "RobustScaler": RobustScaler(), "None": "passthrough"}
pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy=imp, add_indicator=True)), ("scale", scalers[scaler_name])]), F.NUM_FEATURES),
    ("bin", "passthrough", F.BIN_FEATURES),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                      ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=minf, sparse_output=False))]), F.CAT_FEATURES),
], verbose_feature_names_out=False)
train = df[df.orig_quarter <= "2022Q2"]
Xt = pd.DataFrame(pre.fit_transform(train[F.FEATURES]), columns=pre.get_feature_names_out())
m1, m2, m3 = st.columns(3)
m1.metric("Raw features", len(F.FEATURES))
m2.metric("Model-ready columns", Xt.shape[1])
m3.metric("Missing values after imputation", int(Xt.isna().sum().sum()))
var = st.selectbox("Compare a numeric feature before / after", F.NUM_FEATURES)
b, a = st.columns(2)
b.plotly_chart(px.histogram(train, x=var, nbins=50, title=f"{var} — raw", color_discrete_sequence=["#8C8C8C"]).update_layout(height=300), width="stretch")
a.plotly_chart(px.histogram(Xt, x=var, nbins=50, title=f"{var} — after {imp} imputation + {scaler_name}", color_discrete_sequence=["#4C72B0"]).update_layout(height=300), width="stretch")
with st.expander("Show the first rows of the model-ready matrix"):
    st.dataframe(Xt.head(20).round(3))
licence_note()
