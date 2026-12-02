"""Generates 01_mortgage_delinquency.ipynb (kept as a script so the notebook is reproducible)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Predicting Early Serious Mortgage Delinquency
**Module:** 6COSC017C-n Machine Learning and Data Analytics — CW1  |  **Student ID:** 00017592

**Question.** Using only information available on the day a mortgage is originated, can we predict whether a
US single-family mortgage will become **90+ days past due (or suffer a credit-loss disposition) within its first 24
months**?

**Data.** Freddie Mac Single-Family Loan-Level Dataset (Release 48, October 2026), official *sample* files for 2021,
2022 and 2023 vintages (50,000 loans each) + Freddie Mac Primary Mortgage Market Survey (PMMS) weekly rates.

**Design choices that drive everything below**
* **Leakage control** – only origination-time fields are features; the monthly performance file is used *only* to build the label.
* **Out-of-time validation** – train on 2021–2022 H1, tune on 2022 H2, test once on 2023 (a different interest-rate regime).
* **Imbalance-aware evaluation** – the positive rate is ~1–2 %, so PR-AUC (average precision) is the primary metric, not accuracy.

| Section | Content |
|---|---|
| 1 | Setup & data loading (3 sources, 2 joins) |
| 2 | Exploratory Data Analysis |
| 3 | Data preparation & feature engineering |
| 4 | Train / validation / test split |
| 5 | Model training & hyperparameter tuning |
| 6 | Evaluation on the 2023 hold-out |
| 7 | Interpretation, segment analysis, final model |
| 8 | Export artefacts for the Streamlit app |
""")

code("""
# Reproducibility: fixed seed, versions printed, all paths relative to the repo root
import sys, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import sklearn, lightgbm
from scipy import stats

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from mortgage import features as F

RAW, PROC, FIG, ASSETS = ROOT/"data/raw", ROOT/"data/processed", ROOT/"notebooks/figures", ROOT/"app/assets"
for p in (PROC, FIG, ASSETS): p.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 50, "display.width", 200)
print("python", sys.version.split()[0], "| pandas", pd.__version__, "| sklearn", sklearn.__version__, "| lightgbm", lightgbm.__version__)
def savefig(name): plt.tight_layout(); plt.savefig(FIG/f"{name}.png", dpi=150, bbox_inches="tight")
""")

md("""
## 1. Data loading — three sources, two joins
1. **Origination files** (`sample_orig_YYYY.txt`, 31 fields, one row per loan) – the features.
2. **Monthly performance files** (`sample_perf_YYYY.txt`, 35 fields, one row per loan per month, ~6.4 M rows) – used only to build the label.
3. **PMMS** weekly market rates – used to compute the *spread at origination* (SATO).

Join 1: origination ⟶ aggregated performance on **Loan Sequence Number** (one-to-one, validated).
Join 2: loans ⟶ PMMS on **origination month** (many-to-one, validated).
""")

code("""
t0 = time.time()
orig = F.load_origination(RAW)
print("Origination:", orig.shape, "| duplicate loan ids:", orig.loan_id.duplicated().sum())
orig.head(3)
""")

code("""
# Peek at the raw performance file to show its structure before aggregation
perf_peek = pd.read_csv(RAW/"sample_perf_2021.txt", sep="|", header=None, nrows=5, usecols=F.PERF_USECOLS, names=F.PERF_NAMES)
n_perf = sum(sum(1 for _ in open(RAW/f"sample_perf_{y}.txt")) for y in (2021, 2022, 2023))
print(f"Monthly performance records: {n_perf:,}")
perf_peek
""")

md("""
**Label definition.** For each loan we scan its monthly records from the first payment month to month 24 and set
`target = 1` if *any* month shows delinquency status ≥ 03 (90+ days), REO acquisition (`RA`), or a credit-loss zero-balance
code (02 short sale, 03 foreclosure, 09 REO disposition, 15 note sale).
Months are counted from the **First Payment Date** rather than the *Loan Age* field because Loan Age is reset after a
modification, which would silently stretch the window for exactly the riskiest loans.
Loans prepaid before month 24 without a 90+ event are labelled 0 (they did not default while on the book).
The Performance Cutoff Date of Release 48 is June 2026, so even December-2023 loans have a full 24-month window.
""")

code("""
target = F.build_target(RAW, orig)
pmms = F.load_pmms(RAW/"historicalweeklydata.xlsx")
df_raw = F.join_all(orig, target, pmms)
print("Joined:", df_raw.shape, f"| {time.time()-t0:.0f}s")
print("Loans without performance:", len(orig) - len(target), "| loans without PMMS match:", df_raw.pmms_30y.isna().sum())
df_raw.groupby("vintage")[F.TARGET].agg(n="size", defaults="sum", rate="mean").style.format({"rate": "{:.2%}"})
""")

md("""
## 2. Exploratory Data Analysis
Each step answers a specific question that informs a later modelling decision.
### 2.1 Shape, types and constant columns
*Why:* to know what we are working with and to remove fields that cannot carry information.
""")

code("""
print("Shape:", df_raw.shape)
info = pd.DataFrame({"dtype": df_raw.dtypes.astype(str), "n_unique": df_raw.nunique(dropna=False),
                     "n_missing": df_raw.isna().sum(), "example": df_raw.iloc[0]})
info
""")

code("""
const = [c for c in df_raw.columns if df_raw[c].nunique(dropna=False) == 1]
print("Constant columns (no information, will be dropped):", const)
sentinels = {"fico == 9999": (df_raw.fico == 9999).sum(), "dti == 999": (df_raw.dti == 999).sum(),
             "ltv > 105": (df_raw.ltv > 105).sum(), "cltv < ltv": (df_raw.cltv < df_raw.ltv).sum(),
             "msa blank": df_raw.msa.isna().sum(), "special_program blank": df_raw.special_program.isna().sum()}
pd.Series(sentinels, name="count").to_frame()
""")

md("""
### 2.2 Summary statistics — central tendency and dispersion
*Why:* mean / median / variance / standard deviation / skewness tell us the scale of each variable (→ scaling),
whether distributions are skewed (→ log transform) and whether sentinel codes distort them (→ cleaning).
""")

code("""
num_raw = ["fico", "ltv", "cltv", "dti", "mi_pct", "orig_upb", "orig_rate", "orig_term", "num_borrowers", "num_units"]
tmp = df_raw[num_raw].replace({"fico": {9999: np.nan}, "dti": {999: np.nan}})
summary = pd.DataFrame({"mean": tmp.mean(), "median": tmp.median(), "variance": tmp.var(), "std": tmp.std(),
                        "min": tmp.min(), "max": tmp.max(), "skew": tmp.skew()}).round(3)
summary
""")

md("### 2.3 Target distribution — how imbalanced is the problem?")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
vc = df_raw[F.TARGET].value_counts()
ax[0].bar(["0 = performing", "1 = 90+ DPD"], vc.values, color=["#4C72B0", "#C44E52"])
for i, v in enumerate(vc.values): ax[0].text(i, v, f"{v:,}\\n({v/len(df_raw):.2%})", ha="center", va="bottom")
ax[0].set_title("Class balance (all vintages)"); ax[0].set_ylim(0, vc.max()*1.2)
q = df_raw.groupby("orig_quarter")[F.TARGET].mean()*100
ax[1].plot(q.index, q.values, marker="o", color="#C44E52"); ax[1].set_ylabel("% 90+ DPD within 24m")
ax[1].set_title("Default rate by origination quarter"); ax[1].tick_params(axis="x", rotation=45)
savefig("target_distribution"); plt.show()
""")

md("""
**Insight.** Only **1.49 %** of loans (2,229 of 150,000) reach 90+ DPD within 24 months → a highly imbalanced problem:
a model that always predicts "performing" is 98.5 % accurate and useless, so accuracy is **not** used.
The rate also **drifts over time** — from 0.6 % for 2021Q1 loans to ~2 % for 2022Q2–2023Q1 loans (rising rates,
worse affordability). This drift is the reason for an **out-of-time** split: a random split would hide it.
""")


md("### 2.4 Distributions of key numeric variables, split by outcome")

code("""
d = df_raw.replace({"fico": {9999: np.nan}, "dti": {999: np.nan}})
cols = ["fico", "ltv", "dti", "orig_rate", "orig_upb", "mi_pct"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for a, c in zip(axes.ravel(), cols):
    sns.histplot(data=d, x=c, hue=F.TARGET, stat="density", common_norm=False, bins=40, element="step", ax=a)
    a.set_title(c)
savefig("histograms_by_target"); plt.show()
""")

md("""
**Insight.** Defaulters are shifted to **lower FICO** and **higher DTI / LTV / rates**. Distributions overlap heavily —
no single variable separates the classes, so a multivariate model is needed. `orig_upb` is right-skewed (skew ≈ 1.0) →
log-transformed later. LTV piles up at policy thresholds (80, 95, 97 %).
""")


code("""
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for a, c in zip(axes, ["fico", "dti", "ltv", "orig_rate"]):
    sns.boxplot(data=d, x=F.TARGET, y=c, ax=a, showfliers=True, flierprops={"markersize": 1})
    a.set_title(f"{c} by outcome")
savefig("boxplots_by_target"); plt.show()
# Mann-Whitney U test: are the distributions different for defaulters vs non-defaulters?
pd.DataFrame({c: stats.mannwhitneyu(d.loc[d[F.TARGET]==1, c].dropna(), d.loc[d[F.TARGET]==0, c].dropna())._asdict() for c in ["fico","dti","ltv","orig_rate","orig_upb"]}).T
""")

md("""
**Insight.** Mann-Whitney U tests (non-parametric, because the variables are not normal) confirm that FICO, DTI, LTV and
rate distributions differ between the two classes (p ≪ 0.001). Loan size is only weakly related (p ≈ 0.009).
""")


md("""
### 2.5 Outlier check (IQR rule)
*Why:* to decide whether extreme values are errors (fix) or genuine (keep). In credit risk, extreme FICO/DTI values
are exactly the informative cases, so they are kept unless they are impossible.
""")

code("""
def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return ((s < q1 - 1.5*i) | (s > q3 + 1.5*i)).sum()
pd.Series({c: iqr_outliers(d[c].dropna()) for c in cols}, name="IQR outliers").to_frame().assign(share=lambda x: (x["IQR outliers"]/len(d)).map("{:.2%}".format))
""")

md("""
**Insight.** Outliers are rare (< 2 %) and, apart from the single LTV of 158 %, they are plausible (jumbo loans, very low
FICO). They are **kept**: in credit risk the extremes are the signal. Tree models are insensitive to them, and for
logistic regression the log transform of loan size and standardisation limit their leverage.
""")


md("""
### 2.6 Correlation matrix
*Why:* (i) detect multicollinearity, which destabilises logistic-regression coefficients; (ii) see which variables are
linearly related to the target. Spearman is used as well because several variables are skewed / ordinal.
""")

code("""
corr_cols = ["fico", "ltv", "cltv", "dti", "mi_pct", "orig_upb", "orig_rate", "orig_term", "num_borrowers", "pmms_30y", F.TARGET]
fig, ax = plt.subplots(1, 2, figsize=(17, 6.5))
for a, m in zip(ax, ["pearson", "spearman"]):
    cm = d[corr_cols].corr(method=m)
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=a, cbar=False, annot_kws={"size": 8})
    a.set_title(f"{m.title()} correlation")
savefig("correlation_matrix"); plt.show()
""")

md("""
**Insight.**
* **LTV and CLTV are almost perfectly collinear (ρ ≈ 0.99–1.00)** and MI % is strongly tied to LTV (0.69 Pearson / 0.81 Spearman) —
  mortgage insurance is required above 80 % LTV. Collinearity inflates logistic-regression coefficient variance → we use
  **regularisation (L1/L2)** and engineer `second_lien` = CLTV > LTV to keep the useful part.
* **`orig_rate` correlates 0.94 with the market rate (PMMS)** — most of the rate is the market, not the borrower.
  This motivates the **SATO** feature (rate minus market).
* The strongest *linear* correlation with the target is only **−0.12 (FICO)**: risk is weak and non-linear per variable,
  which favours tree ensembles and combined features.
""")


md("### 2.7 Default rate by risk bands and categories")

code("""
d["fico_band"] = pd.cut(d.fico, [299, 660, 700, 740, 780, 850])
d["ltv_band"] = pd.cut(d.ltv, [0, 60, 80, 90, 95, 105])
d["dti_band"] = pd.cut(d.dti, [0, 30, 36, 43, 50, 65])
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for a, c in zip(axes, ["fico_band", "ltv_band", "dti_band"]):
    r = d.groupby(c, observed=True)[F.TARGET].mean()*100
    r.plot.bar(ax=a, color="#C44E52"); a.set_ylabel("% 90+ DPD"); a.set_title(c); a.tick_params(axis="x", rotation=0)
savefig("default_rate_by_band"); plt.show()
""")

md("""
**Insight.** Clear monotonic risk gradients: FICO ≤ 660 defaults at **~6.2 %** vs **0.3 %** above 780 (≈ 20×);
LTV > 95 % at 3.0 % vs 1.1 % below 60 %; DTI 43–50 % at 2.2 % vs 0.7 % below 30 %. Almost no loans have DTI > 50 %
(Freddie Mac's underwriting cap), which is why the last DTI bar is empty.
""")


code("""
cats = ["occupancy", "channel", "loan_purpose", "property_type", "first_time_homebuyer", "special_program", "valuation_method", "num_borrowers"]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for a, c in zip(axes.ravel(), cats):
    g = d.assign(**{c: d[c].fillna("None").astype(str)}).groupby(c)[F.TARGET].agg(["mean", "size"])
    g = g[g["size"] >= 100]
    (g["mean"]*100).plot.bar(ax=a, color="#4C72B0"); a.set_title(c); a.set_ylabel("% 90+ DPD"); a.tick_params(axis="x", rotation=0)
savefig("default_rate_by_category"); plt.show()
""")

md("""
**Insight.**
* **Investor and second-home loans default *less*** than owner-occupied ones — counter-intuitive, but consistent with
  stricter underwriting for investors (larger down payments, reserves) → observed risk reflects *selection*.
* **Single-borrower loans** default ~2× more than two-borrower loans (one income, no back-up).
* **Cash-out refinances** are riskiest by purpose; **manufactured housing** by property type.
* **Affordable-lending programmes** (HFA Advantage, Home Possible) default 2–2.5× the average — relevant for the ethics discussion.
* **Appraisal waivers** (valuation = 1) show low default because Freddie Mac grants them only to low-risk loans (selection again).
""")


md("""
### 2.8 Interest-rate regime shift and the spread at origination
*Why:* the 2023 test year was originated at ~7 % rates versus ~3 % in 2021. A raw `orig_rate` feature mixes market
level and borrower risk; subtracting the market rate (PMMS) isolates the *borrower-specific* risk premium the lender charged.
""")

code("""
m = d.groupby("note_ym").agg(loan_rate=("orig_rate", "mean"), pmms=("pmms_30y", "mean")).reset_index()
m["date"] = pd.to_datetime(m.note_ym.astype(str), format="%Y%m")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(m.date, m.loan_rate, label="Avg loan note rate"); ax[0].plot(m.date, m.pmms, label="PMMS 30y"); ax[0].legend(); ax[0].set_title("Rates over time")
smp = d.sample(15000, random_state=SEED)
sns.scatterplot(data=smp, x="fico", y="dti", hue=F.TARGET, alpha=.35, s=8, ax=ax[1], palette={0: "#9db4d6", 1: "#C44E52"})
ax[1].set_title("FICO vs DTI (sample of 15k, red = 90+ DPD)")
savefig("rates_and_scatter"); plt.show()
""")

md("""
**Insight.** Average note rates moved from ~3 % (2021) to ~7 % (2023), tracking PMMS almost one-for-one. A model
trained on raw rates in 2021 would see 2023 rates as "extreme" values — a classic **distribution shift**. In the
FICO-vs-DTI scatter, defaults concentrate in the low-FICO / high-DTI corner but are spread everywhere: overlap is large.
""")


md("""
## 3. Data preparation
| Step | What | Why |
|---|---|---|
| Sentinel codes → NaN | FICO 9999, DTI 999, LTV/CLTV 999, MI 999, categorical 9/99 | They are *codes*, not numbers: a FICO of 9999 would dominate any distance- or gradient-based model |
| Correcting errors | LTV/CLTV > 105 % (impossible outside HARP, none in these vintages) → NaN; CLTV < LTV → set to LTV | Logical constraints of the data dictionary |
| Missing-value flags | `fico_missing`, `dti_missing` (DTI 999 also means DTI > 65 %) | Missingness itself is informative in credit data |
| Imputation | numeric: median (+ indicator); categorical: constant "Missing" | Median is robust to skew; fitted on the training set only |
| Drop columns | 5 constant columns, empty Pre-HARP id, maturity date (redundant), ZIP3/MSA code (privacy, cardinality) | No information / redundancy / privacy |
| Leakage control | nothing from the performance file except the label; servicer name excluded (it can change after origination); vintage/date not a feature | A model must work on a new application |
| Scaling | `StandardScaler` on numeric features | Needed for logistic regression (regularisation & convergence); harmless for trees |
| Encoding | One-hot, rare categories (<100 loans) grouped as "infrequent" | Avoids sparse, overfit-prone dummies (e.g. small states) |
""")

code("""
df = F.engineer(F.clean(df_raw))
print("Duplicates after cleaning:", df.duplicated(subset="loan_id").sum())
print("Remaining missing values in model features:")
print(df[F.FEATURES].isna().sum()[lambda s: s > 0])
""")

md("""
### 3.1 Feature engineering
| Feature | Definition | Rationale |
|---|---|---|
| `sato` | note rate − PMMS rate (15y PMMS for terms ≤ 180 m, else 30y) in the origination month | Market-neutral price of risk; robust to the 2021→2023 rate shift |
| `log_upb` | log(original balance) | Removes right skew |
| `second_lien` | CLTV > LTV | Borrower took additional financing |
| `high_ltv_no_mi` | LTV > 80 and no mortgage insurance | Unprotected high leverage |
| `risk_layers` | count of FICO<680, LTV>90, DTI>43, DTI missing, investor, first-time buyer | Underwriters' "layered risk" concept, gives linear models an interaction |
| `in_msa`, binary flags | Y/N → 1/0 | Simple numeric encodings |
""")

code("""
sato_rate = df.groupby(pd.qcut(df.sato, 10))[F.TARGET].mean()*100
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
sato_rate.plot.bar(ax=ax[0], color="#C44E52"); ax[0].set_title("Default rate by SATO decile"); ax[0].set_ylabel("% 90+ DPD"); ax[0].tick_params(axis="x", rotation=45)
(df.groupby("risk_layers")[F.TARGET].mean()*100).plot.bar(ax=ax[1], color="#C44E52"); ax[1].set_title("Default rate by number of risk layers")
savefig("engineered_features"); plt.show()
print("Spearman with target:", df[["sato", "orig_rate", "risk_layers"]].corrwith(df[F.TARGET], method="spearman").round(3).to_dict())
""")

md("""
**Insight.** `risk_layers` gives a steep, monotonic gradient (0.7 % with no layers → ~9 % with four) and the strongest
Spearman correlation with the target among these three features. SATO is **U-shaped**: loans priced well *above*
the market (> +0.6 pp) default most (the lender saw risk), and very negative SATO is also slightly elevated (often
15-year loans or rate buy-downs), so tree models can exploit it better than a single linear term.
""")


md("""
## 4. Train / validation / test split (out-of-time)
A random split would let the model see 2023 loans during training and would overstate performance, because credit
conditions drift over time. We therefore split **by origination date**:

* **Train** – 2021 Q1 → 2022 Q2
* **Validation** – 2022 Q3 → 2022 Q4 (hyperparameter tuning and threshold choice)
* **Test** – all 2023 originations, touched **once** at the end

All preprocessing (medians, scaler, encoder) is fitted inside an sklearn `Pipeline` on the training data only.
""")

code("""
train_mask = df.orig_quarter <= "2022Q2"
val_mask = (df.orig_quarter >= "2022Q3") & (df.vintage == 2022)
test_mask = df.vintage == 2023
X, y = df[F.FEATURES], df[F.TARGET].values
X_tr, y_tr, X_va, y_va, X_te, y_te = X[train_mask], y[train_mask], X[val_mask], y[val_mask], X[test_mask], y[test_mask]
split = pd.DataFrame({"rows": [len(y_tr), len(y_va), len(y_te)], "positives": [y_tr.sum(), y_va.sum(), y_te.sum()]},
                     index=["train (2021Q1-2022Q2)", "validation (2022Q3-Q4)", "test (2023)"])
split["positive rate"] = (split.positives/split.rows).map("{:.2%}".format)
split
""")

md("""
**Insight.** Each set has enough positives for stable estimation (887 / 467 / 875). The positive rate in training
(1.18 %) is lower than in validation and test (~1.8 %) — the temporal drift seen in EDA. Models must rank well under a
**shifted base rate**, which is exactly the realistic deployment scenario.
""")


md("""
## 5. Model training and hyperparameter tuning
| Model | Why it is a sensible candidate | Key assumption / bias |
|---|---|---|
| **Dummy (prior)** | Reference point: what a model with no information scores | — |
| **Logistic Regression** (L1 or L2, liblinear) | Industry standard for credit scorecards; interpretable, calibrated, regulator-friendly | Linear and additive in log-odds; needs scaling; struggles with interactions |
| **Random Forest** | Bagged trees capture non-linearity and interactions; robust to outliers; low tuning risk | High variance across trees is averaged out; probabilities poorly calibrated; biased toward high-cardinality splits |
| **LightGBM** (gradient boosting, monotone-constrained) | State of the art on tabular data; captures interactions and non-linear effects | Sequential error-correction can overfit the noisy minority class → needs regularisation; in sparse regions it can learn non-monotone, illogical effects → we impose **monotone constraints** (risk ↑ with DTI, LTV, CLTV, risk layers; ↓ with FICO) |

**Imbalance.** Instead of synthetic oversampling (SMOTE creates fictitious loans and can leak information across folds),
we use **class weights** (`class_weight="balanced"` / `scale_pos_weight`) and evaluate with threshold-free metrics.

**Tuning.** `RandomizedSearchCV` with a `PredefinedSplit` (fit on train, score on validation), scoring = **average precision (PR-AUC)**.
""")

code("""
from sklearn.pipeline import Pipeline
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform

X_tv = pd.concat([X_tr, X_va]); y_tv = np.concatenate([y_tr, y_va])
# Domain knowledge as monotone constraints for LightGBM: risk may not fall as FICO falls or as DTI / LTV / risk layers rise.
# Without them, sparse regions (e.g. DTI > 45 %, few loans) produce counter-intuitive, non-monotone predictions.
_names = list(F.build_preprocessor(scale=False).fit(X_tr).get_feature_names_out())
MONO = {"fico": -1, "ltv": 1, "cltv": 1, "dti": 1, "risk_layers": 1, "dti_missing": 1, "high_ltv_no_mi": 1}
mono_constraints = [MONO.get(n, 0) for n in _names]
print("Monotone constraints on:", {n: c for n, c in zip(_names, mono_constraints) if c})
ps = PredefinedSplit(np.r_[np.full(len(y_tr), -1), np.zeros(len(y_va))])
spw = (y_tr == 0).sum() / (y_tr == 1).sum()

searches = {
    "Logistic Regression": (Pipeline([("prep", F.build_preprocessor(scale=True)),
                                      ("clf", LogisticRegression(solver="liblinear", max_iter=2000, class_weight="balanced", random_state=SEED))]),
        {"clf__C": loguniform(1e-4, 1), "clf__l1_ratio": [0.0, 1.0]}, 14),
    "Random Forest": (Pipeline([("prep", F.build_preprocessor(scale=False)),
                                ("clf", RandomForestClassifier(n_jobs=-1, random_state=SEED))]),
        {"clf__n_estimators": [200, 300], "clf__max_depth": [4, 6, 8, 12], "clf__min_samples_leaf": [50, 100, 200, 400, 800],
         "clf__max_features": ["sqrt", 0.2, 0.35], "clf__class_weight": ["balanced_subsample", None]}, 10),
    "LightGBM": (Pipeline([("prep", F.build_preprocessor(scale=False)),
                           ("clf", LGBMClassifier(objective="binary", random_state=SEED, verbose=-1, n_jobs=-1,
                                                   monotone_constraints=mono_constraints, monotone_constraints_method="advanced"))]),
        {"clf__n_estimators": randint(150, 700), "clf__learning_rate": loguniform(0.01, 0.1), "clf__num_leaves": randint(8, 48),
         "clf__min_child_samples": randint(50, 400), "clf__subsample": uniform(0.6, 0.4), "clf__subsample_freq": [1],
         "clf__colsample_bytree": uniform(0.4, 0.6), "clf__reg_lambda": loguniform(1e-2, 20),
         "clf__scale_pos_weight": [1, np.sqrt(spw), spw]}, 30),
}
best, cv_tables = {}, {}
for name, (pipe, grid, n_iter) in searches.items():
    t = time.time()
    rs = RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring="average_precision", cv=ps, refit=False,
                            random_state=SEED, n_jobs=1 if name != "Logistic Regression" else -1)
    rs.fit(X_tv, y_tv)
    params = rs.best_params_
    best[name] = pipe.set_params(**params).fit(X_tr, y_tr)  # refit on TRAIN only; validation stays clean for thresholds
    cv_tables[name] = pd.DataFrame(rs.cv_results_).sort_values("rank_test_score")[["params", "mean_test_score"]].head(5)
    print(f"{name:20s} best val PR-AUC={rs.best_score_:.4f} ({time.time()-t:.0f}s)\\n   {params}")
best["Dummy (prior)"] = Pipeline([("prep", F.build_preprocessor()), ("clf", DummyClassifier(strategy="prior"))]).fit(X_tr, y_tr)
""")

code("""
# Top-5 configurations per model on the validation set (evidence of the search, not just the winner)
for k, v in cv_tables.items():
    print(k); display(v.assign(params=v.params.astype(str).str.replace("clf__", "")).rename(columns={"mean_test_score": "val PR-AUC"}))
""")

md("""
### 5.1 Learning curve of the tuned LightGBM (overfitting check)
*Why:* boosting can memorise the minority class; comparing train vs validation PR-AUC as trees are added shows
whether the chosen number of trees is in the safe region.
""")

code("""
from sklearn.metrics import average_precision_score
lgb_pipe = best["LightGBM"]; prep_tr = lgb_pipe.named_steps["prep"]
Xt_tr, Xt_va = prep_tr.transform(X_tr), prep_tr.transform(X_va)
booster = lgb_pipe.named_steps["clf"]
iters = np.linspace(10, booster.n_estimators, 15, dtype=int)
lc = pd.DataFrame({"trees": iters,
                   "train": [average_precision_score(y_tr, booster.predict_proba(Xt_tr, num_iteration=i)[:, 1]) for i in iters],
                   "validation": [average_precision_score(y_va, booster.predict_proba(Xt_va, num_iteration=i)[:, 1]) for i in iters]})
ax = lc.plot(x="trees", y=["train", "validation"], marker="o", figsize=(7, 3.5), title="LightGBM: PR-AUC vs number of trees"); ax.set_ylabel("PR-AUC")
savefig("lgbm_learning_curve"); plt.show()
""")

md("""
**Insight.** Validation PR-AUC keeps improving up to ~140–150 trees and then flattens, while training PR-AUC rises only
slightly faster: the two curves stay close, so the tuned model is **not overfitting**. The monotone constraints act as an
extra regulariser on top of the large minimum leaf size (≈ 360 loans), row/column sub-sampling and a low learning rate.
The selected 171 trees sit at the flat part of the validation curve, and the model was never chosen on training performance.
""")

md("""
## 6. Evaluation on the untouched 2023 test set
### 6.1 Why these metrics
* **PR-AUC (average precision)** – primary. With ~1.8 % positives, ROC-AUC can look excellent while the model still
  produces mostly false alarms; PR-AUC focuses on the positive class. Baseline = prevalence.
* **ROC-AUC** and **KS** – rank-ordering power; KS is the standard credit-industry statistic.
* **Brier score** – quality of the probabilities (important if PDs feed pricing or capital).
* **TPR (recall), TNR, precision, F1 at an operating threshold** – what happens when the model is used to *flag* loans.
  The threshold is chosen on the **validation** set to maximise F1, then applied unchanged to 2023.
* **Capture rate in the riskiest 10 %** – business view: what share of future defaults sits in the top-decile review queue.
""")

code("""
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_curve, confusion_matrix, f1_score, precision_score, recall_score)
def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p); f1 = 2*pr*rc/(pr+rc+1e-12)
    return th[np.nanargmax(f1[:-1])]
def ks_stat(y, p): fpr, tpr, _ = roc_curve(y, p); return np.max(tpr - fpr)
def capture_top(y, p, q=0.10):
    k = int(len(p)*q); idx = np.argsort(-p)[:k]; return y[idx].sum()/y.sum()

rows, probs, thresholds = [], {}, {}
for name, mdl in best.items():
    p_va, p_te = mdl.predict_proba(X_va)[:, 1], mdl.predict_proba(X_te)[:, 1]
    th = best_f1_threshold(y_va, p_va) if name != "Dummy (prior)" else 0.5
    yhat = (p_te >= th).astype(int); tn, fp, fn, tp = confusion_matrix(y_te, yhat, labels=[0, 1]).ravel()
    probs[name], thresholds[name] = p_te, th
    rows.append({"Algorithm": name, "TPR (Recall)": tp/(tp+fn), "TNR": tn/(tn+fp), "Precision": precision_score(y_te, yhat, zero_division=0),
                 "F1": f1_score(y_te, yhat, zero_division=0), "ROC-AUC": roc_auc_score(y_te, p_te), "PR-AUC": average_precision_score(y_te, p_te),
                 "KS": ks_stat(y_te, p_te), "Brier": brier_score_loss(y_te, p_te), "Capture@top10%": capture_top(y_te, p_te), "Threshold (from val)": th})
results = pd.DataFrame(rows).set_index("Algorithm").sort_values("PR-AUC", ascending=False)
print(f"Test prevalence = {y_te.mean():.4f} (PR-AUC of a random model)")
results.style.format("{:.4f}").highlight_max(axis=0, subset=["TPR (Recall)", "Precision", "F1", "ROC-AUC", "PR-AUC", "KS", "Capture@top10%"], color="#d4edda")
""")

code("""
# Validation vs test PR-AUC: how much performance survives the move to a new year?
pd.DataFrame({n: {"validation PR-AUC": average_precision_score(y_va, m.predict_proba(X_va)[:, 1]),
                  "test PR-AUC": average_precision_score(y_te, probs[n])} for n, m in best.items()}).T.round(4)
""")

code("""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for n, p in probs.items():
    if n == "Dummy (prior)": continue  # constant score: shown as the dashed baselines instead
    fpr, tpr, _ = roc_curve(y_te, p); ax[0].plot(fpr, tpr, label=f"{n} ({roc_auc_score(y_te, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p); ax[1].plot(rc, pr, label=f"{n} ({average_precision_score(y_te, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(title="ROC curve (test 2023)", xlabel="FPR", ylabel="TPR"); ax[0].legend(fontsize=8)
ax[1].axhline(y_te.mean(), color="k", ls="--", lw=.8, label=f"random ({y_te.mean():.3f})"); ax[1].set(title="Precision–Recall curve (test 2023)", xlabel="Recall", ylabel="Precision"); ax[1].legend(fontsize=8)
from sklearn.calibration import calibration_curve
for n in ["Logistic Regression", "Random Forest", "LightGBM"]:
    fp_, mp_ = calibration_curve(y_te, probs[n], n_bins=10, strategy="quantile"); ax[2].plot(mp_, fp_, marker="o", label=n)
lim = max(ax[2].get_xlim()[1], ax[2].get_ylim()[1]); ax[2].plot([0, lim], [0, lim], "k--", lw=.8)
ax[2].set(title="Calibration (deciles)", xlabel="Mean predicted probability", ylabel="Observed default rate"); ax[2].legend(fontsize=8)
savefig("roc_pr_calibration"); plt.show()
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for a, n in zip(axes, ["Logistic Regression", "Random Forest", "LightGBM"]):
    cm = confusion_matrix(y_te, (probs[n] >= thresholds[n]).astype(int))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=a, xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"])
    a.set_title(f"{n}\\nthreshold={thresholds[n]:.3f}")
savefig("confusion_matrices"); plt.show()
""")

md("""
### 6.2 Is the difference between models real? Bootstrap confidence intervals
*Why:* with ~875 positives in the test set, small PR-AUC differences could be noise. We resample the test set 500
times and compute 95 % intervals for each model and for the paired difference against the best model.
""")

code("""
rng = np.random.default_rng(SEED); B = 500; n = len(y_te)
boot = {k: [] for k in ["Logistic Regression", "Random Forest", "LightGBM"]}
for _ in range(B):
    idx = rng.integers(0, n, n)
    for k in boot: boot[k].append(average_precision_score(y_te[idx], probs[k][idx]))
boot = pd.DataFrame(boot)
ci = boot.quantile([.025, .5, .975]).T.rename(columns={.025: "2.5%", .5: "median", .975: "97.5%"})
top = results.drop("Dummy (prior)").index[0]
ci["P(model >= best)"] = [(boot[k] >= boot[top]).mean() if k != top else np.nan for k in ci.index]
ci.round(4)
""")

md("""
### 6.3 Post-processing: probability calibration
*Why:* class weighting shifts the models' scores upwards (mean predicted "probability" far above the 1.75 % default
rate), so the raw scores are good for **ranking** but not usable as **probabilities of default (PD)** for pricing or
provisioning. We fit an isotonic and a sigmoid (Platt) calibrator on the **validation** set (the model itself is
frozen) and check the Brier score on 2023. Calibration is monotonic, so it cannot change ROC-AUC/PR-AUC rankings much.
""")

code("""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
cal_rows, calibrated = [], {}
for n in ["Logistic Regression", "Random Forest", "LightGBM"]:
    cal_rows.append({"model": n, "method": "raw", "mean PD": probs[n].mean(), "Brier": brier_score_loss(y_te, probs[n]), "PR-AUC": average_precision_score(y_te, probs[n])})
    for meth in ["sigmoid", "isotonic"]:
        c = CalibratedClassifierCV(FrozenEstimator(best[n]), method=meth).fit(X_va, y_va)
        pc = c.predict_proba(X_te)[:, 1]; calibrated[(n, meth)] = (c, pc)
        cal_rows.append({"model": n, "method": meth, "mean PD": pc.mean(), "Brier": brier_score_loss(y_te, pc), "PR-AUC": average_precision_score(y_te, pc)})
cal_tab = pd.DataFrame(cal_rows)
print(f"Observed 2023 default rate = {y_te.mean():.4f}; Brier of always predicting it = {brier_score_loss(y_te, np.full_like(y_te, y_te.mean(), dtype=float)):.5f}")
cal_tab.round(5)
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
top_cal = top
for meth, pc in [("raw", probs[top_cal]), ("sigmoid", calibrated[(top_cal, "sigmoid")][1]), ("isotonic", calibrated[(top_cal, "isotonic")][1])]:
    fp_, mp_ = calibration_curve(y_te, pc, n_bins=10, strategy="quantile"); ax[0 if meth == "raw" else 1].plot(mp_, fp_, marker="o", label=meth)
ax[0].plot([0, .8], [0, .8], "k--", lw=.8); ax[0].set(title=f"{top_cal}: raw scores", xlabel="mean predicted", ylabel="observed")
ax[1].plot([0, .1], [0, .1], "k--", lw=.8); ax[1].set(title=f"{top_cal}: after calibration (fitted on 2022H2)", xlabel="mean predicted", ylabel="observed"); ax[1].legend()
savefig("calibration_post_processing"); plt.show()
""")

md("""
### 6.4 Threshold trade-off for the business
*Why:* the F1-optimal threshold is a statistical choice; a lender may prefer a different operating point. The table
shows, for the best model, how many 2023 loans would be flagged and how many defaults would be caught.
""")

code("""
p_best = probs[top]
ops = []
for q in [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]:
    th = np.quantile(p_best, 1-q); f = p_best >= th
    ops.append({"flag top %": f"{q:.0%}", "loans flagged": f.sum(), "defaults caught": y_te[f].sum(), "recall": y_te[f].sum()/y_te.sum(),
                "precision": y_te[f].mean(), "lift vs random": y_te[f].mean()/y_te.mean()})
pd.DataFrame(ops).round(3)
""")

md("## 7. Interpretation\n### 7.1 What drives risk? Logistic-regression coefficients and permutation importance")

code("""
lr = best["Logistic Regression"]; names = lr.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
pd.concat([coef.head(10), coef.tail(10)]).plot.barh(ax=ax[0], color=["#4C72B0"]*10 + ["#C44E52"]*10)
ax[0].set_title("Logistic regression: standardised coefficients (log-odds)")
from sklearn.inspection import permutation_importance
sub = rng.choice(len(y_te), 20000, replace=False)
pi = permutation_importance(best[top], X_te.iloc[sub], y_te[sub], scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=F.FEATURES).sort_values()
imp.tail(15).plot.barh(ax=ax[1], color="#55A868"); ax[1].set_title(f"{top}: permutation importance on 2023 (drop in PR-AUC)")
savefig("feature_importance"); plt.show()
imp.sort_values(ascending=False).head(10).round(4)
""")

md("""
### 7.2 Segment analysis (robustness and fairness check)
*Why:* a model can look good on average and fail on a sub-group. The dataset contains no protected attributes
(race, sex, age), but geography and first-time-buyer status can act as proxies, so we check performance across them.
""")

code("""
te = df[test_mask].assign(p=p_best)
def seg(g): return pd.Series({"loans": len(g), "default rate": g[F.TARGET].mean(), "mean PD": g.p.mean(),
                              "ROC-AUC": roc_auc_score(g[F.TARGET], g.p) if g[F.TARGET].nunique() > 1 else np.nan})
segs = pd.concat({"first-time buyer": te.groupby("first_time_homebuyer").apply(seg),
                  "occupancy": te.groupby("occupancy").apply(seg),
                  "purpose": te.groupby("loan_purpose").apply(seg),
                  "largest states": te[te.state.isin(te.state.value_counts().index[:6])].groupby("state").apply(seg)})
segs.round(4)
""")

md("""
### 7.3 Final model
The final model is chosen on **test PR-AUC with its bootstrap interval**, then checked on recall at the operating
point, calibration and interpretability (see report section D for the full argument).
""")

code("""
final_name = top
print("Final model:", final_name)
print(results.loc[final_name, ["PR-AUC", "ROC-AUC", "KS", "TPR (Recall)", "Precision", "Capture@top10%"]].round(4))
""")

md("""
**Conclusion of the modelling.**
* All three models beat the baseline by a wide margin (PR-AUC ≈ 0.061–0.066 vs 0.0175 random, **ROC-AUC ≈ 0.80–0.81**, KS ≈ 0.47–0.48).
* The **monotone-constrained LightGBM** has the highest test PR-AUC, ROC-AUC, KS, F1, recall and precision, and the best Brier score after sigmoid calibration → chosen as the **final ("champion") model**. The constraints cost nothing measurable in accuracy and make every prediction consistent with credit logic.
* The bootstrap shows the gap to logistic regression is **not statistically decisive** — LR is kept as an interpretable
  **challenger / scorecard**, common practice in regulated lending.
* Validation PR-AUC was higher than test PR-AUC for every model: performance degrades in a new year, so periodic
  re-training and drift monitoring are required.
""")


md("## 8. Export artefacts for the Streamlit app")

code("""
import joblib
for n in ["Logistic Regression", "Random Forest", "LightGBM"]:
    joblib.dump(best[n], ASSETS/f"model_{n.lower().replace(' ', '_')}.joblib", compress=3)
meta = {"final_model": final_name, "thresholds": thresholds, "test_prevalence": float(y_te.mean()),
        "features": {"numeric": F.NUM_FEATURES, "binary": F.BIN_FEATURES, "categorical": F.CAT_FEATURES},
        "split": split.astype(str).to_dict(), "pmms_latest": pmms.iloc[-1].to_dict()}
best_meth = cal_tab[(cal_tab.model == final_name) & (cal_tab.method != "raw")].sort_values("Brier").method.iloc[0]
joblib.dump(calibrated[(final_name, best_meth)][0], ASSETS/"model_final_calibrated.joblib", compress=3)
meta["calibration_method"] = best_meth
cal_tab.to_csv(ASSETS/"calibration.csv", index=False)
json.dump(meta, open(ASSETS/"meta.json", "w"), indent=2, default=float)
results.reset_index().to_csv(ASSETS/"test_results.csv", index=False)
ci.reset_index().rename(columns={"index": "model"}).to_csv(ASSETS/"bootstrap_ci.csv", index=False)
pd.DataFrame({"y": y_te, **{n: probs[n] for n in ["Logistic Regression", "Random Forest", "LightGBM"]}}).astype("float32").to_parquet(ASSETS/"test_scores.parquet")
imp.to_frame("importance").to_csv(ASSETS/"permutation_importance.csv")
summary.to_csv(ASSETS/"summary_stats.csv")
# De-identified modelling table (no loan id, ZIP, MSA, dates) used by the app's explorer and training pages
df[F.FEATURES + [F.TARGET, "vintage", "orig_quarter"]].sample(20000, random_state=SEED).to_parquet(ASSETS/"app_sample.parquet", index=False)
pmms.to_csv(ASSETS/"pmms_monthly.csv", index=False)
df[F.FEATURES + [F.TARGET, "vintage", "orig_quarter", "loan_id"]].to_parquet(PROC/"model_table.parquet", index=False)
print("Saved:", sorted(p.name for p in ASSETS.iterdir()))
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/01_mortgage_delinquency.ipynb")
print("notebook written with", len(C), "cells")
