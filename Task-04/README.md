# Task 04 — Document model limitations and retention recommendations

Swynex Data Science Internship | Synthetic customer churn project

## Run
From Task-04, activate a Python environment, install `pip install -r requirements.txt`, then run `python main.py`. The script reads Task-03/output when all required files exist, otherwise uses the bundled Task-03 snapshot. It verifies the original dataset against the preceding working table, reconstructs the group split, checks prediction alignment and recomputes metrics from saved predictions. It does not retrain or tune the models. Original inputs are preserved.

## Deliverables
- `output/model_card.md`: intended use, evaluation, limitations and safeguards.
- `output/retention_memo.md`: descriptive evidence and proposed controlled experiments.
- `output/audited_model_metrics.csv`, `audited_test_predictions.csv`, `retention_segments.csv`, `working_customer_history.csv`: reproducible audit tables.
- `plots/`: confusion matrices and retention segments.
- `output/validation-results.csv`, `validation_log.txt`, `run_log.txt`: observed evidence.

## Findings and limitations
Both models achieve 77.5% accuracy and zero churn recall; logistic ROC-AUC is 0.4014. No deployment recommended. Only eight synthetic customer IDs, no dates, and prior full-data EDA limit interpretation. Segment rates are record-level associations. Proposed experiments have not been conducted. See the model card and memo for details.

## Submission
Review sharing permission for supplied documents before publishing. Add local screenshots if desired; execution logs are included. No real customer data or credentials are required.
