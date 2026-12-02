import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, recall_score, precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from common import F, licence_note, load_sample, page_header

page_header("Model Training", "Retrain a model live on the 20,000-loan sample with the same out-of-time split", icon="🏋️")
st.info("The tuned production models (trained on 75,000 loans) are used on the Predict and Evaluation pages. "
        "Here you can experiment with hyperparameters on the smaller app sample — results will be noisier.", icon="ℹ️")
df = load_sample()
tr = df[df.orig_quarter <= "2022Q2"]; va = df[(df.vintage == 2022) & (df.orig_quarter >= "2022Q3")]; te = df[df.vintage == 2023]
st.write(f"Train **{len(tr):,}** loans ({tr[F.TARGET].sum()} defaults) · Validation **{len(va):,}** ({va[F.TARGET].sum()}) · Test 2023 **{len(te):,}** ({te[F.TARGET].sum()})")

algo = st.radio("Algorithm", ["Logistic Regression", "Random Forest", "LightGBM"], horizontal=True)
c1, c2, c3 = st.columns(3)
if algo == "Logistic Regression":
    C = c1.select_slider("C (inverse regularisation)", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], value=0.1)
    l1 = c2.select_slider("l1_ratio (0 = Ridge, 1 = Lasso)", [0.0, 0.25, 0.5, 0.75, 1.0], value=0.0)
    cw = c3.checkbox("class_weight = balanced", True)
    clf = LogisticRegression(C=C, l1_ratio=l1, solver="saga", max_iter=3000, class_weight="balanced" if cw else None, random_state=42)
    scale = True
elif algo == "Random Forest":
    n = c1.slider("n_estimators", 50, 500, 200, 50)
    depth = c2.slider("max_depth (0 = unlimited)", 0, 20, 8)
    leaf = c3.slider("min_samples_leaf", 1, 300, 50)
    mf = c1.select_slider("max_features", ["sqrt", 0.2, 0.35, 0.5], value="sqrt")
    cw = c2.checkbox("class_weight = balanced_subsample", True)
    clf = RandomForestClassifier(n_estimators=n, max_depth=depth or None, min_samples_leaf=leaf, max_features=mf,
                                 class_weight="balanced_subsample" if cw else None, n_jobs=-1, random_state=42)
    scale = False
else:
    n = c1.slider("n_estimators", 50, 800, 300, 50)
    lr = c2.select_slider("learning_rate", [0.01, 0.02, 0.03, 0.05, 0.1, 0.2], value=0.03)
    leaves = c3.slider("num_leaves", 4, 64, 16)
    mcs = c1.slider("min_child_samples", 10, 400, 100)
    lam = c2.select_slider("reg_lambda", [0.0, 0.1, 1.0, 5.0, 20.0], value=1.0)
    spw = c3.select_slider("scale_pos_weight", [1, 3, 10, 30, 60], value=10)
    mono = st.toggle("Monotone constraints (risk ↑ with DTI/LTV, ↓ with FICO)", value=True,
                     help="Domain knowledge built into the model: prevents illogical predictions in sparse regions.")
    extra = {}
    if mono:
        names = list(F.build_preprocessor(scale=False).fit(tr[F.FEATURES]).get_feature_names_out())
        M = {"fico": -1, "ltv": 1, "cltv": 1, "dti": 1, "risk_layers": 1, "dti_missing": 1, "high_ltv_no_mi": 1}
        extra = dict(monotone_constraints=[M.get(x, 0) for x in names], monotone_constraints_method="advanced")
    clf = LGBMClassifier(n_estimators=n, learning_rate=lr, num_leaves=leaves, min_child_samples=mcs, reg_lambda=lam,
                         scale_pos_weight=spw, subsample=.8, subsample_freq=1, colsample_bytree=.7, verbose=-1, random_state=42, **extra)
    scale = False

if st.button("🚀 Train model", type="primary"):
    pipe = Pipeline([("prep", F.build_preprocessor(scale=scale)), ("clf", clf)])
    t = time.time()
    with st.spinner("Training…"):
        pipe.fit(tr[F.FEATURES], tr[F.TARGET])
    pv, pt = pipe.predict_proba(va[F.FEATURES])[:, 1], pipe.predict_proba(te[F.FEATURES])[:, 1]
    pr, rc, th = precision_recall_curve(va[F.TARGET], pv); f1 = 2 * pr * rc / (pr + rc + 1e-12); thr = th[np.nanargmax(f1[:-1])]
    yhat = (pt >= thr).astype(int); yt = te[F.TARGET].values
    st.success(f"Trained in {time.time() - t:.1f}s. Threshold chosen on validation (max F1) = {thr:.3f}")
    k = st.columns(5)
    k[0].metric("Test PR-AUC", f"{average_precision_score(yt, pt):.3f}", f"random = {yt.mean():.3f}", delta_color="off")
    k[1].metric("Test ROC-AUC", f"{roc_auc_score(yt, pt):.3f}")
    k[2].metric("Recall (TPR)", f"{recall_score(yt, yhat):.2f}")
    k[3].metric("Precision", f"{precision_score(yt, yhat, zero_division=0):.2f}")
    k[4].metric("F1", f"{f1_score(yt, yhat):.3f}")
    fig = go.Figure()
    for name, y_, p_ in [("validation 2022H2", va[F.TARGET], pv), ("test 2023", yt, pt)]:
        pr_, rc_, _ = precision_recall_curve(y_, p_); fig.add_scatter(x=rc_, y=pr_, mode="lines", name=name)
    fig.update_layout(title="Precision–Recall curve", xaxis_title="Recall", yaxis_title="Precision", height=400)
    st.plotly_chart(fig, width="stretch")
    st.session_state.setdefault("runs", []).append({"algorithm": algo, "params": str({k_: v for k_, v in clf.get_params().items() if k_ in (
        "C", "l1_ratio", "n_estimators", "max_depth", "min_samples_leaf", "learning_rate", "num_leaves", "min_child_samples", "scale_pos_weight")}),
        "test PR-AUC": round(average_precision_score(yt, pt), 4), "test ROC-AUC": round(roc_auc_score(yt, pt), 4)})
if st.session_state.get("runs"):
    st.markdown("#### Your experiments this session")
    st.dataframe(pd.DataFrame(st.session_state["runs"]), width="stretch")
licence_note()
