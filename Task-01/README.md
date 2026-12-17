# Swynex Data Science Internship — Task 01

## Prepare Customer History

**Project:** Simulated customer churn prediction | **Data:** Synthetic practice records (not a real client dataset)

### Objective
Inspect missing values, prepare a clean customer history table, encode contract types without data leakage, and document a reproducible train/test split. This task does not train a prediction model.

### Setup and execution (macOS / VS Code)
Open the Task-01 folder in VS Code. In the terminal, run:

```bash
python3 -m venv .venv  # only if the environment does not already exist
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Tools: Python, pandas, NumPy and scikit-learn. Verified in Python 3.13.5, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0 (see run log). Dependency ranges allow compatible versions. For exact versions, see `output/run_log.txt`.

### Original inputs
- `data/practice-data.csv`: original, unmodified 160-row practice dataset.
- `data/data-dictionary.csv`: original field definitions.
- `documents/`: original task brief, learning guide, submission checklist and validation template.

| Field | Meaning / unit | Handling |
|---|---|---|
| customer_id | Synthetic identifier | Preserve text; group key and audit metadata, not a model feature |
| tenure_months | Tenure in months | Non-negative whole number |
| monthly_charge | Fictional monthly charge; currency unspecified | Non-negative finite number |
| tickets | Ticket count | Non-negative whole number |
| contract | Contract type | Monthly, Quarterly, Annual; one-hot encoded |
| churn | Fictional churn label | Binary 0/1 target; not a feature |

### Original-to-output workflow
1. Load the original CSV and verify the six required columns, row presence and text identifiers.
2. Trim outer whitespace in text fields, inspect missing values, validate numeric ranges and contract/churn domains. Reject missing or invalid values with a clear message instead of silently replacing them. Preserve repeated customer IDs and row order; no rows were removed or imputed in the supplied dataset. Exact duplicates are reported, not automatically deleted, because there is no timestamp to confirm duplication.
3. Create a group-based split using `GroupShuffleSplit(test_size=0.25, random_state=42)` with customer ID as the group. All rows belonging to a customer stay in one partition.
4. Fit `OneHotEncoder` on training contract values only. Apply that encoder to both partitions. Unknown categories are rejected rather than silently mapped. No churn label or customer ID is used to fit the encoder.
5. Export cleaned and encoded tables, split membership, feature and target files, missing-value report and split plan.
6. Execute the normal input and synthetic negative tests; record expected, observed and pass/fail results using the supplied template columns. Original input is unchanged. Synthetic test inputs are generated in a temporary directory and removed automatically.

### Verified results

| Metric | Result |
|---|---:|
| Original and clean rows | 160 |
| Original fields | 6 |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Unique customer IDs | 8 |
| Training rows / customers | 120 / 6 |
| Testing rows / customers | 40 / 2 |
| Shared customer IDs | 0 |
| Encoded contract columns | 3 |
| Validation cases passed | 5 / 5 |

Contract counts: Monthly 51, Quarterly 55, Annual 54. Churn counts: 128 non-churn, 32 churn. Train churn counts: 97/23 (0/1); test: 31/9 (0/1). The encoded audit table has eight columns. Model feature files contain six predictors: tenure, charge, tickets and three one-hot indicators. The target files contain only churn.

### Output files

| File (inside `output/`) | Purpose |
|---|---|
| cleaned_customer_history.csv | Validated table retaining original fields |
| encoded_customer_history.csv | Complete encoded audit table; not a pre-split training input |
| missing_values.csv | Missing counts by field |
| train_data.csv / test_data.csv | Separate encoded audit tables with customer IDs and target |
| X_train.csv / X_test.csv | Model-ready predictors only |
| y_train.csv / y_test.csv | Aligned target labels |
| split_membership.csv / split_summary.csv | Customer assignments and split counts |
| split_plan.md | Strategy, seed, group membership and leakage controls |
| validation-results.csv | Filled validation template |
| validation_log.txt | Actual expected-versus-observed test evidence |
| run_log.txt | Actual execution summary, versions and source SHA-256 |

### Validation
T01: Normal supplied input, including one-hot correctness and customer overlap check. T02: Header-only CSV. T03: Invalid churn label (2). T04: Missing contract value. T05: Missing file. All five passed during the packaged run. Re-run `python main.py` to regenerate evidence for your environment.

### Assumptions and limitations
- 75/25 group split and seed 42 are implementation choices; the brief does not mandate a ratio or seed.
- The dataset contains only eight customer IDs with repeated observations and no dates. The split is not chronological or stratified, and results cannot establish real-world generalizability. It prevents customer overlap but cannot rule out every possible temporal or feature leakage mechanism without additional data definitions.
- Missing records or fields are rejected; no imputation is needed for the provided input. Any later imputation should be fitted on training data alone.
- The known contract domain is taken from the supplied practice categories. The one-hot encoder learns only training values and rejects unseen categories.
- The supplied field dictionary does not specify a currency or business ranges. The non-negative/count and binary checks are documented assumptions. No model accuracy is reported because training is outside Task 1.
- Logs were produced by actual program execution. No VS Code screenshots are included; capture your own local execution if required. The checklist accepts screenshots or readable test logs.
