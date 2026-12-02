"""Data loading, cleaning and feature engineering for the Freddie Mac
Single-Family Loan-Level Dataset (sample files, 2021-2023 vintages).

The same functions are used by the Jupyter notebook and the Streamlit app,
so the preprocessing applied at training time and at inference time is identical.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# File layouts (Freddie Mac SFLLD File Layout, July 2026). Files have no header.
# ---------------------------------------------------------------------------
ORIG_COLS = [
    "fico", "first_payment_date", "first_time_homebuyer", "maturity_date", "msa",
    "mi_pct", "num_units", "occupancy", "cltv", "dti", "orig_upb", "ltv",
    "orig_rate", "channel", "ppm_flag", "amort_type", "state", "property_type",
    "postal_code", "loan_id", "loan_purpose", "orig_term", "num_borrowers",
    "seller_name", "super_conforming", "pre_harp_id", "special_program",
    "harp_flag", "valuation_method", "io_flag", "vantage",
]
# Only the 5 performance fields needed to build the target are read
# (Loan Identifier, Monthly Reporting Period, Delinquency Status, Loan Age, Zero Balance Code).
PERF_USECOLS = [0, 1, 3, 4, 8]
PERF_NAMES = ["loan_id", "period", "dlq_status", "loan_age", "zero_balance_code"]

# Zero Balance Codes that mean a credit loss event (short sale / third-party sale,
# REO disposition, note sale). 01 = voluntary prepayment is NOT a default.
DEFAULT_ZB_CODES = {"02", "03", "09", "15"}
WINDOW_MONTHS = 24

# Columns that are constant in 2021-2023 vintages or are identifiers / leak-prone
DROP_COLS = [
    "ppm_flag", "amort_type", "harp_flag", "io_flag", "vantage", "pre_harp_id",  # constant or empty
    "maturity_date",  # redundant with first_payment_date + orig_term
    "postal_code",  # 3-digit ZIP: high cardinality + privacy; state used instead
    "msa",  # replaced by in_msa flag
]

NUM_FEATURES = [
    "fico", "ltv", "cltv", "dti", "mi_pct", "orig_rate", "sato", "log_upb",
    "orig_term", "num_borrowers", "num_units", "risk_layers",
]
BIN_FEATURES = [
    "first_time_homebuyer_y", "second_lien", "in_msa", "super_conforming_y",
    "dti_missing", "fico_missing", "high_ltv_no_mi",
]
CAT_FEATURES = [
    "occupancy", "channel", "property_type", "loan_purpose", "state",
    "special_program", "valuation_method", "seller_name",
]
FEATURES = NUM_FEATURES + BIN_FEATURES + CAT_FEATURES
TARGET = "target_90dpd_24m"


# ---------------------------------------------------------------------------
# 1. Loading and joining
# ---------------------------------------------------------------------------
def load_origination(raw_dir: str | Path, years=(2021, 2022, 2023)) -> pd.DataFrame:
    frames = []
    for y in years:
        df = pd.read_csv(Path(raw_dir) / f"sample_orig_{y}.txt", sep="|", header=None,
                         names=ORIG_COLS, dtype=str)
        df["vintage"] = y
        frames.append(df)
    orig = pd.concat(frames, ignore_index=True)
    for c in ["fico", "mi_pct", "num_units", "cltv", "dti", "orig_upb", "ltv",
              "orig_rate", "orig_term", "num_borrowers", "vantage"]:
        orig[c] = pd.to_numeric(orig[c], errors="coerce")
    # origination quarter is encoded in the Loan Identifier: F + YY + Qn
    orig["orig_quarter"] = "20" + orig["loan_id"].str[1:3] + orig["loan_id"].str[3:5]
    return orig


def _month_index(yyyymm: pd.Series) -> pd.Series:
    v = pd.to_numeric(yyyymm, errors="coerce")
    return (v // 100) * 12 + (v % 100)


def build_target(raw_dir: str | Path, orig: pd.DataFrame, years=(2021, 2022, 2023)) -> pd.DataFrame:
    """Return one row per loan: 1 if the loan was ever 90+ days delinquent (or had a
    credit-loss disposition / REO) within the first 24 months after its first payment date.

    Months are counted from the First Payment Date (origination file), NOT from the
    Loan Age field, because Loan Age is reset after a loan modification.
    """
    fpd = orig.set_index("loan_id")["first_payment_date"]
    out = []
    for y in years:
        p = pd.read_csv(Path(raw_dir) / f"sample_perf_{y}.txt", sep="|", header=None,
                        usecols=PERF_USECOLS, names=PERF_NAMES,
                        dtype={"loan_id": str, "period": str, "dlq_status": str,
                               "zero_balance_code": str})
        p["months_since_fpd"] = _month_index(p["period"]) - _month_index(p["loan_id"].map(fpd)) + 1
        w = p[p["months_since_fpd"] <= WINDOW_MONTHS]
        dlq_num = pd.to_numeric(w["dlq_status"], errors="coerce")  # 'RA' / 'XX' -> NaN
        bad = (dlq_num >= 3) | (w["dlq_status"] == "RA") | w["zero_balance_code"].isin(DEFAULT_ZB_CODES)
        g = pd.DataFrame({"loan_id": w["loan_id"], "bad": bad.astype(int),
                          "m": w["months_since_fpd"]}).groupby("loan_id")
        agg = g.agg(target=("bad", "max"), last_month_observed=("m", "max"))
        # loans that left the book by prepayment before month 24
        prepaid = p.loc[p["zero_balance_code"] == "01"].groupby("loan_id")["months_since_fpd"].min()
        agg["prepaid_within_24m"] = agg.index.map(prepaid).fillna(999) <= WINDOW_MONTHS
        agg["n_perf_records"] = p.groupby("loan_id").size().reindex(agg.index)
        out.append(agg.reset_index())
    t = pd.concat(out, ignore_index=True).rename(columns={"target": TARGET})
    return t


def load_pmms(path: str | Path) -> pd.DataFrame:
    """Freddie Mac Primary Mortgage Market Survey: weekly 30y and 15y FRM averages
    -> monthly averages."""
    raw = pd.read_excel(path, header=None, skiprows=7)
    raw = raw.iloc[:, [0, 1, 3]]
    raw.columns = ["week", "pmms_30y", "pmms_15y"]
    raw["week"] = pd.to_datetime(raw["week"], errors="coerce")
    raw = raw.dropna(subset=["week"])
    for c in ["pmms_30y", "pmms_15y"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["ym"] = raw["week"].dt.year * 100 + raw["week"].dt.month
    return raw.groupby("ym")[["pmms_30y", "pmms_15y"]].mean().reset_index()


def join_all(orig: pd.DataFrame, target: pd.DataFrame, pmms: pd.DataFrame) -> pd.DataFrame:
    df = orig.merge(target, on="loan_id", how="inner", validate="one_to_one")
    # approximate note (origination) month = first payment month - 2
    mi = _month_index(df["first_payment_date"]) - 2
    df["note_ym"] = ((mi - 1) // 12) * 100 + ((mi - 1) % 12) + 1
    df = df.merge(pmms, left_on="note_ym", right_on="ym", how="left", validate="many_to_one")
    df = df.drop(columns=["ym"])
    return df


# ---------------------------------------------------------------------------
# 2. Cleaning (sentinel codes -> NaN, invalid values, constant columns)
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fico_missing"] = (df["fico"].isna() | (df["fico"] == 9999)).astype(int)
    df.loc[(df["fico"] < 300) | (df["fico"] > 850), "fico"] = np.nan
    # DTI 999 = not available OR > 65% -> informative, keep a flag
    df["dti_missing"] = (df["dti"].isna() | (df["dti"] == 999)).astype(int)
    df.loc[df["dti"] > 65, "dti"] = np.nan
    for c in ["ltv", "cltv"]:
        df.loc[(df[c] == 999) | (df[c] > 105) | (df[c] <= 0), c] = np.nan  # >105% impossible outside HARP
    df.loc[df["cltv"] < df["ltv"], "cltv"] = df["ltv"]  # CLTV can never be below LTV
    df.loc[df["mi_pct"] == 999, "mi_pct"] = np.nan
    df.loc[df["num_units"] == 99, "num_units"] = np.nan
    df.loc[df["num_borrowers"] == 99, "num_borrowers"] = np.nan
    for c, na in [("first_time_homebuyer", "9"), ("occupancy", "9"), ("channel", "9"),
                  ("property_type", "99"), ("loan_purpose", "9"), ("valuation_method", "7")]:
        df.loc[df[c] == na, c] = np.nan
    df["special_program"] = df["special_program"].fillna("None")  # blank = not in a program
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns and c != "msa"])
    return df


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # SATO: spread at origination = loan rate - market rate (PMMS) for the same term
    market = np.where(df["orig_term"] <= 180, df["pmms_15y"], df["pmms_30y"])
    df["sato"] = df["orig_rate"] - market
    df["log_upb"] = np.log(df["orig_upb"])
    df["second_lien"] = (df["cltv"] > df["ltv"]).astype(int)
    df["in_msa"] = df["msa"].notna().astype(int) if "msa" in df.columns else 1
    df["first_time_homebuyer_y"] = (df["first_time_homebuyer"] == "Y").astype(int)
    df["super_conforming_y"] = (df["super_conforming"] == "Y").astype(int)
    df["high_ltv_no_mi"] = ((df["ltv"] > 80) & (df["mi_pct"].fillna(0) == 0)).astype(int)
    # risk layering: number of simultaneous weak spots (classic underwriting concept)
    df["risk_layers"] = (
        (df["fico"] < 680).astype(int) + (df["ltv"] > 90).astype(int)
        + (df["dti"] > 43).astype(int) + (df["dti_missing"] == 1).astype(int)
        + (df["occupancy"] == "I").astype(int) + (df["first_time_homebuyer"] == "Y").astype(int)
    )
    if "msa" in df.columns:
        df = df.drop(columns=["msa"])
    return df


def prepare_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Build model features from raw application rows (columns as in the origination file plus
    pmms_30y / pmms_15y and an optional in_msa flag). Used by the Streamlit app."""
    d = d.copy()
    in_msa = d["in_msa"] if "in_msa" in d.columns else pd.Series(1, index=d.index)
    d["msa"] = np.where(pd.Series(in_msa).astype(int) == 1, "00000", None)
    for c in ["ppm_flag", "amort_type", "harp_flag", "io_flag", "vantage", "pre_harp_id",
              "maturity_date", "postal_code"]:
        d[c] = np.nan
    for c, default in [("super_conforming", "N"), ("seller_name", "OTHER"), ("special_program", "None"),
                       ("valuation_method", "2"), ("channel", "R"), ("num_units", 1)]:
        if c not in d.columns:
            d[c] = default
    d["valuation_method"] = d["valuation_method"].astype(str)
    d.loc[d["special_program"].astype(str).isin(["None", "nan", ""]), "special_program"] = np.nan
    d = engineer(clean(d))
    return d[FEATURES]


def prepare_single(raw: dict, pmms_30y: float, pmms_15y: float) -> pd.DataFrame:
    """Build a 1-row feature frame from a raw application (used by the Streamlit app)."""
    d = pd.DataFrame([raw])
    d["pmms_30y"], d["pmms_15y"] = pmms_30y, pmms_15y
    return prepare_frame(d)


# ---------------------------------------------------------------------------
# 4. Preprocessing pipeline (fitted on the training set only)
# ---------------------------------------------------------------------------
def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_FEATURES),
        ("bin", "passthrough", BIN_FEATURES),
        ("cat", cat, CAT_FEATURES),
    ], verbose_feature_names_out=False)
