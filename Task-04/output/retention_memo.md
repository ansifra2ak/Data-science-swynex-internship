# Retention memo — Proposed experiments

## Decision
Do not deploy the current churn model. Both models miss all nine positive test records. Use descriptive segments only to design hypothetical experiments, not to label individual customers.

## Evidence
Overall record-level churn is 20.0%.
```
                   segment  records  customers  churned  churn_rate_pct
Early tenure (0–12 months)       35          8       12       34.285714
         High tickets (6+)       48          8       12       25.000000
             Both segments       10          6        5       50.000000
```
Segments overlap and contain repeated IDs; rates are descriptive, not causal or customer-level risk estimates.

## Experiment A: Early-tenure onboarding
Eligibility: future customers with tenure 0–12 months. Randomize eligible unique customers to usual onboarding or enhanced onboarding/check-in. Hypothesis: improved onboarding reduces 90-day churn. Primary metric: 90-day customer-level churn; guardrails: opt-outs, support burden and cost per retained customer.

## Experiment B: Support recovery
Eligibility: future customers with at least six tickets in a predefined observation window (the practice data has no ticket window). Randomize by customer to usual support or proactive issue-resolution follow-up. Primary metric: 90-day churn; secondary: repeat tickets and resolution time; guardrails: satisfaction, contact burden and cost.

## Execution and evaluation
These are proposed experiments only, not executed. Define churn and eligibility windows before enrollment; obtain consent where required. Resolve overlap by assigning each customer to one experiment or a prespecified factorial design. Estimate sample size from a real baseline and minimum meaningful effect before launch. Analyze intention-to-treat at customer level, report absolute risk difference and confidence intervals, monitor guardrails and stop for harm. No claims of uplift or ROI without results.
