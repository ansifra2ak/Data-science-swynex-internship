# Split plan

Synthetic customer churn practice data.

- Split strategy: GroupShuffleSplit by customer_id; test_size=0.25, random_state=42.
- Train: 120 rows, 6 customers; test: 40 rows, 2 customers.
- Train IDs: CUSTOMER-001, CUSTOMER-003, CUSTOMER-004, CUSTOMER-005, CUSTOMER-007, CUSTOMER-008.
- Test IDs: CUSTOMER-002, CUSTOMER-006.
- Shared customer IDs: 0.
- One-hot encoder learned training categories only: contract_Annual, contract_Monthly, contract_Quarterly. Unknown categories are rejected.
- Model features: tenure_months, monthly_charge, tickets, contract_Annual, contract_Monthly, contract_Quarterly. Target: churn. Customer IDs are audit metadata, not predictors.
- Use X_train/y_train for training and X_test/y_test for final evaluation; preserve row alignment.
- Encoded full table is for inspection, not for model training before splitting.
- Split is group-random, not stratified or chronological. There are only eight customers and no dates. No model is trained in Task 1.
