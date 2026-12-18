# Task 02 — EDA findings

Synthetic practice data, not real customer records.

- Baseline: Task-01/output/cleaned_customer_history.csv. The supplied input is retained unchanged.
- SHA-256: `656f4e65a8ffc8c245d50069ac07f9920b3cfbf604c8a6bb76814e8c62fd7033`.
- 160 records across 8 repeated customer IDs; 32 churn-positive rows (20.00%).
- Highest observed tenure group: 0–12 months, 12/35 = 34.29%.
- Grouped ticket rates: 0–2: 9/60 (15.00%), 3–5: 11/52 (21.15%), 6+: 12/48 (25.00%).
- Exact ticket counts are not monotonic: see the separate table and plot.
- Churn rate = churn-positive records / records in group × 100. Empty groups are omitted; not assigned zero.
- Tenure bins are inclusive integer ranges: 0–12, 13–24, 25–36, 37–48, 49–60, 61+. Tickets: 0–2, 3–5, 6+. These are analyst-selected descriptive bins.
- All rows are used only for descriptive EDA, not model fitting or tuning. For predictive decisions use Task 1 training groups only; the held-out groups have been viewed here, so independent evaluation would need fresh data.
- Repeated IDs are not independent customers; no dates, observation windows or currency units are provided. Results are row-level associations and do not establish causality. No model is trained.
- Missing, duplicate and invalid records are rejected, not silently modified.
- Validation: 6/6 passed.
