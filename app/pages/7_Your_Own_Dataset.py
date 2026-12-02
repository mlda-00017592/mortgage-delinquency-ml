"""Generic 'bring your own data' page: automatic EDA + quick baseline models for any CSV."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import F, kpi, licence_note, load_sample, page_header

page_header("Your Own Dataset", "Upload any CSV → automatic data profile, statistics, charts and quick baseline models", icon="🧪")
st.info("**Bonus tool.** The other pages are tailored to the Freddie Mac mortgage problem (custom cleaning, SATO, out-of-time split, "
        "calibration). This page applies a *generic* version of the same workflow to any tabular dataset, so results are a quick "
        "baseline, not a finished analysis.", icon="🧪")

MAX_ROWS = 50_000
src = st.radio("Data source", ["Upload a CSV", "Try with the mortgage sample"], horizontal=True)
if src == "Upload a CSV":
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader("CSV file (comma, semicolon or tab separated)", type=["csv", "txt"])
    sep = c2.selectbox("Separator", ["auto", ",", ";", "\\t", "|"])
    if up is None:
        st.caption("No file yet — or switch to the mortgage sample to see how it works.")
        licence_note(); st.stop()
    try:
        df = pd.read_csv(up, sep=None if sep == "auto" else sep.replace("\\t", "\t"), engine="python")
    except Exception as e:
        st.error(f"Could not read the file: {e}"); st.stop()
else:
    df = load_sample().drop(columns=["orig_quarter"])

if len(df) > MAX_ROWS:
    st.warning(f"The file has {len(df):,} rows — a random sample of {MAX_ROWS:,} rows is used to keep the app fast.")
    df = df.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
df.columns = [str(c).strip() for c in df.columns]
# light automatic typing: numeric-looking text -> numbers
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
        conv = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
        if conv.notna().mean() > 0.95 and df[c].notna().sum() > 0:
            df[c] = conv
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols]

# ---------------- overview ----------------
k = st.columns(5)
kpi(k[0], "Rows", f"{len(df):,}")
kpi(k[1], "Columns", f"{df.shape[1]}", f"{len(num_cols)} numeric · {len(cat_cols)} categorical")
kpi(k[2], "Missing cells", f"{df.isna().mean().mean():.1%}", "", "amber")
kpi(k[3], "Duplicate rows", f"{df.duplicated().sum():,}", "", "red")
kpi(k[4], "Constant columns", f"{sum(df[c].nunique(dropna=False) <= 1 for c in df.columns)}", "", "green")
st.write("")

t1, t2, t3, t4, t5 = st.tabs(["🔎 Data & types", "📋 Statistics", "📈 Distributions", "🔗 Correlations", "🤖 Quick models"])
with t1:
    st.dataframe(df.head(50), width="stretch", height=300)
    prof = pd.DataFrame({"type": df.dtypes.astype(str), "unique": df.nunique(), "missing": df.isna().sum(),
                         "missing %": (df.isna().mean() * 100).round(2), "example": df.iloc[0].astype(str)})
    prof["note"] = np.where(prof.unique <= 1, "constant → drop", np.where((prof.unique == len(df)) & (prof.type == "object"), "looks like an ID",
                    np.where(prof["missing %"] > 40, "mostly missing", "")))
    st.dataframe(prof, width="stretch")
    if prof.missing.sum():
        m = prof[prof.missing > 0].sort_values("missing %", ascending=False).head(25)
        st.plotly_chart(px.bar(m, x=m.index, y="missing %", color_discrete_sequence=["#f4a261"], title="Missing values by column")
                        .update_layout(height=320, plot_bgcolor="white"), width="stretch")
with t2:
    if num_cols:
        d = df[num_cols]
        st.markdown("**Central tendency and dispersion (numeric columns)**")
        st.dataframe(pd.DataFrame({"mean": d.mean(), "median": d.median(), "std": d.std(), "variance": d.var(), "min": d.min(),
                                   "max": d.max(), "skew": d.skew(), "IQR outliers %": [
                                       (((d[c] < d[c].quantile(.25) - 1.5 * (d[c].quantile(.75) - d[c].quantile(.25))) |
                                         (d[c] > d[c].quantile(.75) + 1.5 * (d[c].quantile(.75) - d[c].quantile(.25)))).mean() * 100) for c in num_cols]}).round(3),
                     width="stretch")
    if cat_cols:
        st.markdown("**Categorical columns — most frequent values**")
        st.dataframe(pd.DataFrame({c: {"unique": df[c].nunique(), "top": df[c].mode().iloc[0] if df[c].notna().any() else None,
                                       "top share %": round(df[c].value_counts(normalize=True).iloc[0] * 100, 2) if df[c].notna().any() else None}
                                   for c in cat_cols}).T, width="stretch")
with t3:
    col = st.selectbox("Column", df.columns)
    hue = st.selectbox("Colour by (optional)", ["—"] + [c for c in df.columns if df[c].nunique() <= 10 and c != col])
    color = None if hue == "—" else df[hue].astype(str)
    if col in num_cols:
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(df, x=col, color=color, nbins=50, barmode="overlay", opacity=.65, title=f"Histogram of {col}")
                       .update_layout(height=360, plot_bgcolor="white"), width="stretch")
        b.plotly_chart(px.box(df, y=col, x=color, color=color, title=f"Box plot of {col}").update_layout(height=360, plot_bgcolor="white", showlegend=False),
                       width="stretch")
        if len(num_cols) > 1:
            y2 = st.selectbox("Scatter against", [c for c in num_cols if c != col])
            s = df.sample(min(len(df), 5000), random_state=1)
            st.plotly_chart(px.scatter(s, x=col, y=y2, color=None if hue == "—" else s[hue].astype(str), opacity=.5, title=f"{col} vs {y2}")
                            .update_layout(height=400, plot_bgcolor="white"), width="stretch")
    else:
        vc = df[col].astype(str).value_counts().head(30).reset_index(); vc.columns = [col, "count"]
        st.plotly_chart(px.bar(vc, x=col, y="count", color_discrete_sequence=["#457b9d"], title=f"Top values of {col}")
                        .update_layout(height=380, plot_bgcolor="white"), width="stretch")
with t4:
    if len(num_cols) >= 2:
        meth = st.radio("Method", ["pearson", "spearman"], horizontal=True)
        use = num_cols[:30]
        cm = df[use].corr(method=meth)
        st.plotly_chart(px.imshow(cm, text_auto=".2f" if len(use) <= 15 else False, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
                        .update_layout(height=600, title=f"{meth.title()} correlation"), width="stretch")
        pairs = cm.where(np.triu(np.ones(cm.shape, bool), 1)).stack().sort_values(key=np.abs, ascending=False).head(10)
        st.markdown("**Strongest pairs** (possible multicollinearity): " + " · ".join(f"{a}–{b}: {v:.2f}" for (a, b), v in pairs.items()))
        if len(num_cols) > 30:
            st.caption("Only the first 30 numeric columns are shown.")
    else:
        st.info("At least two numeric columns are needed for a correlation matrix.")

with t5:
    target = st.selectbox("Which column do you want to predict?", ["— choose —"] + list(df.columns),
                          index=(list(df.columns).index(F.TARGET) + 1) if F.TARGET in df.columns else 0)
    if target == "— choose —":
        st.caption("Pick a target column to train models.")
    else:
        y_raw = df[target]
        task = "classification" if (not pd.api.types.is_numeric_dtype(y_raw) or y_raw.nunique() <= 15) else "regression"
        task = st.radio("Task type", ["classification", "regression"], index=["classification", "regression"].index(task), horizontal=True)
        drop = st.multiselect("Exclude columns (IDs, leakage — anything not known at prediction time)",
                              [c for c in df.columns if c != target],
                              default=[c for c in df.columns if c != target and (df[c].nunique() == len(df) and c in cat_cols)])
        test_size = st.slider("Test-set share", 10, 40, 20) / 100
        if st.button("🚀 Train 3 models", type="primary"):
            data = df.drop(columns=drop).dropna(subset=[target])
            X, y = data.drop(columns=[target]), data[target]
            X = X.loc[:, X.nunique(dropna=False) > 1]
            xn = X.select_dtypes(include="number").columns.tolist()
            xc = [c for c in X.columns if c not in xn and X[c].nunique() <= 100]
            skipped = [c for c in X.columns if c not in xn and c not in xc]
            if not xn and not xc:
                st.error("No usable feature columns left."); st.stop()
            X = X[xn + xc].copy(); X[xc] = X[xc].astype(str)
            pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), xn),
                                     ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                                                       ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))]), xc)])
            if task == "classification":
                y = y.astype(str)
                if y.nunique() < 2:
                    st.error("The target has only one class."); st.stop()
                if y.nunique() > 30:
                    st.error(f"'{target}' has {y.nunique()} different values — too many for classification. "
                             "Choose 'regression' (if it is a number) or another target column."); st.stop()
                strat = y if y.value_counts().min() >= 2 else None
                models = {"Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
                          "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42),
                          "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, class_weight="balanced", verbose=-1, random_state=42)}
            else:
                y = pd.to_numeric(y, errors="coerce"); keep = y.notna(); X, y = X[keep], y[keep]; strat = None
                if len(y) < 20:
                    st.error("The target is not numeric enough for regression — choose 'classification' or another column."); st.stop()
                models = {"Ridge Regression": Ridge(alpha=1.0),
                          "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
                          "LightGBM": LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=31, verbose=-1, random_state=42)}
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)
            rows, fitted = [], {}
            prog = st.progress(0.0, text="Training…")
            for i, (n, m) in enumerate(models.items()):
                try:
                    p = Pipeline([("pre", pre), ("m", m)]).fit(Xtr, ytr); fitted[n] = p; pred = p.predict(Xte)
                    if task == "classification":
                        r = {"Model": n, "Accuracy": accuracy_score(yte, pred), "Balanced accuracy": balanced_accuracy_score(yte, pred),
                             "F1 (macro)": f1_score(yte, pred, average="macro")}
                        if yte.nunique() == 2:
                            pos = sorted(yte.unique())[-1]; pr = p.predict_proba(Xte)[:, list(p.classes_).index(pos)]
                            r.update({"ROC-AUC": roc_auc_score(yte == pos, pr), "PR-AUC": average_precision_score(yte == pos, pr)})
                    else:
                        r = {"Model": n, "MAE": mean_absolute_error(yte, pred), "RMSE": mean_squared_error(yte, pred) ** .5, "R²": r2_score(yte, pred)}
                    rows.append(r)
                except Exception as e:
                    st.warning(f"{n} failed: {e}")
                prog.progress((i + 1) / len(models), text=f"Trained {n}")
            prog.empty()
            if not rows:
                st.stop()
            res = pd.DataFrame(rows).set_index("Model")
            key = "PR-AUC" if "PR-AUC" in res else ("F1 (macro)" if task == "classification" else "R²")
            best = res[key].idxmax()
            st.success(f"Best model on the test set by **{key}**: **{best}** ({res.loc[best, key]:.3f}).")
            if task == "classification" and "PR-AUC" in res:
                st.caption(f"Positive class = '{sorted(yte.unique())[-1]}' · prevalence {np.mean(yte == sorted(yte.unique())[-1]):.2%} "
                           "(= PR-AUC of a random model). With imbalanced targets prefer PR-AUC / balanced accuracy over accuracy.")
            st.dataframe(res.style.format("{:.4f}").highlight_max(axis=0, color="#d4edda") if task == "classification"
                         else res.style.format("{:.4f}"), width="stretch")
            a, b = st.columns(2)
            bm = fitted[best]
            if task == "classification":
                labels = sorted(yte.unique())[:15]
                cmx = confusion_matrix(yte, bm.predict(Xte), labels=labels)
                a.plotly_chart(px.imshow(cmx, x=[f"pred {l}" for l in labels], y=[f"true {l}" for l in labels], text_auto=True,
                                         color_continuous_scale="Blues").update_layout(title=f"Confusion matrix — {best}", height=400, coloraxis_showscale=False),
                               width="stretch")
            else:
                pr_ = bm.predict(Xte)
                a.plotly_chart(px.scatter(x=yte, y=pr_, opacity=.4, labels={"x": "actual", "y": "predicted"}, title=f"Actual vs predicted — {best}")
                               .add_trace(go.Scatter(x=[yte.min(), yte.max()], y=[yte.min(), yte.max()], mode="lines", line=dict(dash="dash", color="grey"), showlegend=False))
                               .update_layout(height=400, plot_bgcolor="white"), width="stretch")
            rf = fitted.get("Random Forest")
            if rf is not None:
                imp = pd.Series(rf.named_steps["m"].feature_importances_, index=rf.named_steps["pre"].get_feature_names_out()).sort_values().tail(15)
                imp.index = [i.split("__", 1)[-1] for i in imp.index]
                b.plotly_chart(px.bar(imp, orientation="h", color_discrete_sequence=["#2a9d8f"], title="Top features (random-forest importance)")
                               .update_layout(height=400, showlegend=False, yaxis_title="", xaxis_title="importance", plot_bgcolor="white"), width="stretch")
            if skipped:
                st.caption(f"Skipped text columns with more than 100 distinct values: {', '.join(skipped[:10])}{'…' if len(skipped) > 10 else ''}")
            st.caption(f"Generic set-up: random {1 - test_size:.0%}/{test_size:.0%} split (stratified for classification), median imputation + scaling, "
                       "one-hot encoding (rare categories grouped), default hyperparameters and class balancing. For time-ordered data an "
                       "out-of-time split — as used for the mortgage model — would be more realistic.")
licence_note()
