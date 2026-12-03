# Predicting Early Serious Mortgage Delinquency (Freddie Mac 2021–2023)

ML coursework (6COSC017C-n, CW1) · Student ID **00017592**

Binary classification of whether a US single-family mortgage becomes **90+ days past due (or suffers a credit-loss
disposition) within 24 months of its first payment**, using only information available at origination.

* **Data:** Freddie Mac Single-Family Loan-Level Dataset, Release 48 (Oct 2026), sample files for 2021, 2022, 2023
  (150,000 loans, 6.4 M monthly performance records) + Freddie Mac PMMS weekly mortgage rates.
* **Split:** out-of-time — train 2021Q1–2022Q2, validation 2022Q3–Q4, test 2023.
* **Models:** Logistic Regression, Random Forest, monotone-constrained LightGBM (final, with sigmoid calibration) (tuned with `RandomizedSearchCV` on a predefined validation fold), plus a dummy baseline.
* **Metrics:** PR-AUC (primary), ROC-AUC, KS, Brier, TPR/TNR/precision/F1 at a validation-chosen threshold, capture in the riskiest 10 %.

**Live app:** https://mortgage-delinquency-ml-vaffsdyhklyezantrgvthm.streamlit.app/ 

## Repository structure
```
├── app/                      Multi-page Streamlit application
│   ├── Home.py               entry point
│   ├── common.py             shared loaders
│   ├── pages/                Data Explorer · Preprocessing · Model Training · Predict a Loan · Evaluation Dashboard · Batch Scoring · Your Own Dataset
│   └── assets/               trained models, test scores, de-identified 20k-loan sample, aggregates
├── notebooks/
│   ├── 01_mortgage_delinquency.ipynb   full analysis (EDA → preparation → modelling → evaluation)
│   ├── build_notebook.py               script that generates the notebook
│   └── figures/                        exported figures used in the report
├── src/mortgage/features.py  loading, joining, cleaning, feature engineering, preprocessing pipeline
├── data/                     NOT in git (licence) – see "Data" below
├── pyproject.toml + uv.lock  fully locked environment (uv)
├── requirements.txt          pinned runtime dependencies (Streamlit Cloud)
├── Dockerfile                containerised app
└── LICENSE                   MIT (code only)
```

## Setup

### Option A – uv (recommended, exact locked versions)
```bash
pip install uv
uv sync                      # creates .venv from uv.lock
```

### Option B – pip
```bash
python -m venv .venv
.venv\Scripts\activate       # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt jupyter
```

### Option C – Docker (app only)
```bash
docker build -t mortgage-app .
docker run -p 8501:8501 mortgage-app
```

## Data
The Freddie Mac data are free for non-commercial academic use but **may not be redistributed**, so the raw files are
excluded from this repository (`data/` is in `.gitignore`). To reproduce:

1. Register at Freddie Mac Clarity Data Intelligence (https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset)
   and download `sample_2021.zip`, `sample_2022.zip`, `sample_2023.zip` from the SFLLD data-download page.
2. Download PMMS history (`historicalweeklydata.xlsx`) from https://www.freddiemac.com/pmms.
3. Put these files in `data/raw/`:
   `sample_orig_2021.txt`, `sample_perf_2021.txt`, … `sample_perf_2023.txt`, `historicalweeklydata.xlsx`.

## Run
```bash
# notebook (re-creates figures and app/assets)
uv run jupyter notebook notebooks/01_mortgage_delinquency.ipynb
# or headless:
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_mortgage_delinquency.ipynb

# Streamlit app
uv run streamlit run app/Home.py
```

## Deploying to Streamlit Community Cloud
share.streamlit.io → *Create app* → choose this repository, branch `main`, main file `app/Home.py` → Deploy.

## Licence
Code: MIT (see `LICENSE`). Data: © Freddie Mac, used under the SFLLD Terms and Conditions for non-commercial
academic purposes; the app ships only a de-identified modelling sample and aggregated results.
