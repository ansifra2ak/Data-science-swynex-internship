# Task 03 — Train and Evaluate Baseline Models
Swynex Data Science Internship | Synthetic customer churn project

## Setup
From Task-03, run `python -m venv .venv`, `source .venv/bin/activate`, `python -m pip install -r requirements.txt`, then `python main.py`. Open `churn_models.ipynb` with the same environment or execute `python -m jupyter nbconvert --to notebook --execute --inplace churn_models.ipynb`.

## Workflow
The original practice input and dictionary are preserved in data/. The preceding Task-02 EDA output is preferred; a bundled copy supports standalone execution. The six original fields must match the supplied practice data. Derived EDA groups are excluded. Invalid inputs are rejected, not imputed. Customer IDs are audit metadata only. GroupShuffleSplit (25% test, seed 42) reproduces Task 01 membership: six training customers, two test customers, no overlap. Numeric scaling and contract one-hot encoding are fitted only on training rows inside a pipeline. The majority classifier learns the training majority. Logistic regression uses default regularization, no class weighting and the default decision threshold. No tuning on test data.

## Results
Both models achieved 77.5% accuracy on 40 test rows (31 non-churn, 9 churn). Both predicted only non-churn, so positive precision (defined as zero when undefined), recall and F1 are zero. Majority ROC-AUC is 0.5000; logistic regression ROC-AUC is 0.4014. Logistic regression did not improve on the majority baseline. Eight validation cases passed; see output/validation-results.csv and validation_log.txt. Metrics are row-level, not customer-level.

## Limitations
160 synthetic rows represent only eight distinct IDs. The split is group-random, not chronological or stratified; there are no dates. The preceding EDA examined all rows, so this is a practice holdout rather than a fully independent confirmatory evaluation. No causal or production claims are supported. Future work should use more independent customers and training-only model selection, with an untouched final test set. Do not optimize on these test results.

## Deliverables
- main.py and executed churn_models.ipynb
- output/: working data, split membership, train/test data, model metrics, predictions, coefficients, classification reports, validation and run logs
- plots/: model comparison, confusion matrices and ROC curves
- documents/: supplied task materials and validation template (review permission before public sharing)
- screenshots/: capture your own local execution evidence
