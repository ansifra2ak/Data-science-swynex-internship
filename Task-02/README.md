# Task 02 — Explore Churn Drivers

Swynex Data Science Internship | Customer Churn Prediction (synthetic practice project)

## Objective
Compare churn rates by tenure and support tickets through exploratory data analysis. Deliver an executed Jupyter notebook, plots, reproducible workflow and validation evidence.

## Run locally
From Task-02, activate the Task 1 virtual environment if it exists (`source ../Task-01/.venv/bin/activate`). Install dependencies (`python -m pip install -r requirements.txt`), then run `python main.py`. Open `churn_eda.ipynb` in VS Code with the Python and Jupyter extensions; select the same interpreter and Run All. The bundled notebook already contains executed outputs. For a standalone environment use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

## Inputs and workflow
- `data/practice-data.csv` is the unchanged Task 2 synthetic input; `data/data-dictionary.csv` documents fields and units. `data/task01_cleaned_customer_history.csv` is a copy of the prior task output for standalone use.
- The loader prefers the adjacent Task 1 cleaned output, then the bundled copy. It checks row-by-row equality against the validated supplied raw input. If neither exists, it reconstructs the baseline from the raw file. A mismatch is rejected, not silently ignored.
- Preserve customer identifiers as strings, reject missing values, invalid categorical values, nonfinite or negative numeric values, fractional tenure/tickets/churn, nonbinary churn, and exact duplicate records. Keep repeated customer IDs as separate observations.
- Add tenure and ticket bands to a separate working table; calculate group counts, churn-positive counts and rates (positive rows / total rows × 100). Empty groups are omitted.
- Save tables in `output/`, five charts in `plots/`, and test evidence in `output/validation-results.csv` and `output/validation_log.txt`. `output/run_log.txt` records actual software versions and results. `output/findings.md` explains results and limitations.

## Fields
`customer_id`: synthetic text identifier; `tenure_months`: integer months; `monthly_charge`: fictional charge (currency unspecified); `tickets`: nonnegative integer count (window unspecified); `contract`: Monthly, Quarterly or Annual; `churn`: 0 or 1. No timestamps supplied.

## Results
160 rows, 8 repeated IDs, 32 churn-positive observations (20%). No missing values or exact duplicates. Tenure 0–12 months (observed minimum 1) has the highest rate: 12/35 = 34.29%. Ticket groups: 0–2 = 9/60 (15.00%), 3–5 = 11/52 (21.15%), 6+ = 12/48 (25.00%). Exact ticket counts are not monotonic; six tickets has the highest observed rate (6/16 = 37.50%). Six validation cases passed in the supplied execution. See logs for expected and observed outcomes.

## Assumptions and limitations
Tenure bands 0–12, 13–24, 25–36, 37–48, 49–60 and 61+ months, and ticket bands 0–2, 3–5 and 6+ are analyst-selected. These are descriptive row-level rates, not customer-level probabilities or causal evidence. Only eight distinct customers and no chronology; repeated observations are not independent. Full-data EDA views the Task 1 holdout; do not use it to select predictive features or tune models and then claim untouched evaluation on that holdout. Use training-only analysis for predictive decisions and fresh independent data for unbiased final evaluation. No predictive model is trained in this task. Dependencies use minimum versions for portability; actual execution versions are recorded in the log.

## Deliverables
- `main.py`, `churn_eda.ipynb`, `requirements.txt`
- `data/`: original data, dictionary, prior-task baseline
- `documents/`: original brief, learning guide, checklist, validation template
- `output/`: EDA tables, findings and validation logs
- `plots/`: five PNG figures
- `screenshots/`: local evidence to be captured by the intern

Review permission before publishing provider-supplied documents or data to a public repository. All practice records are synthetic.
