# Model card — Customer churn baseline

## Intended use
Educational comparison on fictional data only. Not approved for deployment, customer ranking or automated retention decisions.

## Data and methodology
160 records, eight synthetic IDs; 120 train and 40 test records, six and two IDs respectively. Task 03 used GroupShuffleSplit (25%, seed 42), training-only standard scaling and one-hot encoding, excluding customer ID from predictors. Features: tenure_months, monthly_charge (fictional units), tickets and contract. Target: binary churn. Majority baseline and logistic regression, default 0.5 decision threshold. Task 04 audits saved predictions rather than retraining. Source: Task-03/output.

## Evaluation
```
              model  accuracy  precision  recall  f1  roc_auc  tn  fp  fn  tp
  Majority baseline     0.775        0.0     0.0 0.0 0.500000  31   0   9   0
Logistic regression     0.775        0.0     0.0 0.0 0.401434  31   0   9   0
```
Both models: TN=31, FP=0, FN=9, TP=0. Precision is undefined when no positives are predicted and reported as zero by convention. Accuracy reflects majority prevalence; recall is zero. Logistic ROC-AUC is below 0.5 on this split.

## Limitations and safeguards
Only eight customers; repeated records are not independent. Two held-out customers cannot establish generalization. No timestamps, outcome horizon, demographic attributes or real-world validation. Task 02 explored the full dataset, so this is not a pristine independent evaluation. Class imbalance may contribute to poor recall; causality and fairness cannot be inferred. No tuning on this test set. Obtain larger time-stamped data, define a prediction horizon, use grouped training-only validation, evaluate recall/precision and calibration, and reserve a fresh independent test set. Require human review and privacy checks before any future deployment.
