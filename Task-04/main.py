from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit
R=Path(__file__).resolve().parent
O=R/'output'; P=R/'plots'
FIELDS=['customer_id','tenure_months','monthly_charge','tickets','contract','churn']
MODELS={'Majority baseline':'majority_baseline','Logistic regression':'logistic_regression'}
def read(path):
    if not path.exists(): raise ValueError('Input file not found')
    try: df=pd.read_csv(path)
    except pd.errors.EmptyDataError: raise ValueError('Input contains no records')
    if df.empty: raise ValueError('Input contains no records')
    return df

def validate(df):
    if df.empty: raise ValueError('Input contains no records')
    if not set(FIELDS).issubset(df): raise ValueError('Missing required fields')
    df=df[FIELDS].copy()
    if df.isna().any().any(): raise ValueError('Missing values')
    if not df.churn.isin([0,1]).all(): raise ValueError('Invalid churn label')
    if not df.contract.isin(['Annual','Monthly','Quarterly']).all(): raise ValueError('Invalid contract')
    if not np.isfinite(df[FIELDS[1:4]].to_numpy(float)).all() or (df[FIELDS[1:4]]<0).any().any(): raise ValueError('Invalid numeric values')
    if not (df[['tenure_months','tickets']]%1==0).all().all(): raise ValueError('Invalid count')
    if df.duplicated().any(): raise ValueError('Duplicate records')
    return df

def audit(df,pred):
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(df,groups=df.customer_id))
    if pred.source_row.duplicated().any() or set(pred.source_row)!=set(te): raise ValueError('Prediction rows do not match test split')
    actual=df.iloc[pred.source_row.to_numpy()].reset_index(drop=True)
    if not actual[['customer_id','churn']].equals(pred[['customer_id','churn']].reset_index(drop=True)): raise ValueError('Prediction labels do not match source')
    assert not set(df.iloc[tr].customer_id)&set(actual.customer_id)
    rows=[]
    for name,key in MODELS.items():
        y=pred.churn; z=pred[key+'_prediction']; prob=pred[key+'_probability']
        if not z.isin([0,1]).all() or not prob.between(0,1).all(): raise ValueError('Invalid predictions')
        if not np.array_equal(z,(prob>.5).astype(int)): raise ValueError('Prediction threshold mismatch')
        tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
        rows.append(dict(model=name,accuracy=accuracy_score(y,z),precision=precision_score(y,z,zero_division=0),recall=recall_score(y,z,zero_division=0),f1=f1_score(y,z,zero_division=0),roc_auc=roc_auc_score(y,prob),tn=tn,fp=fp,fn=fn,tp=tp))
    return pd.DataFrame(rows)

def run():
    O.mkdir(exist_ok=True); P.mkdir(exist_ok=True)
    df=validate(read(R/'data/practice-data.csv'))
    prev=R.parent/'Task-03'/'output'
    names=['working_customer_history.csv','test_predictions.csv','model_metrics.csv']
    local=all((prev/n).exists() for n in names)
    def prior(n): return read(prev/n if local else R/'data'/('task03_'+n))
    pd.testing.assert_frame_equal(df,validate(prior(names[0])))
    pred=prior(names[1]); metrics=audit(df,pred)
    pd.testing.assert_frame_equal(metrics,prior(names[2]),check_exact=False,atol=1e-8,rtol=1e-8)
    metrics.to_csv(O/'audited_model_metrics.csv',index=False); pred.to_csv(O/'audited_test_predictions.csv',index=False); df.to_csv(O/'working_customer_history.csv',index=False)
    groups=[]
    for name,mask in [('Early tenure (0–12 months)',df.tenure_months<=12),('High tickets (6+)',df.tickets>=6),('Both segments',(df.tenure_months<=12)&(df.tickets>=6))]:
        s=df[mask]; groups.append(dict(segment=name,records=len(s),customers=s.customer_id.nunique(),churned=int(s.churn.sum()),churn_rate_pct=100*s.churn.mean()))
    seg=pd.DataFrame(groups); seg.to_csv(O/'retention_segments.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(_,m) in zip(axes,metrics.iterrows()):
        ConfusionMatrixDisplay(np.array([[m.tn,m.fp],[m.fn,m.tp]]),display_labels=[0,1]).plot(ax=ax,colorbar=False,cmap='Blues'); ax.set_title(m.model)
    fig.tight_layout(); fig.savefig(P/'confusion_matrices.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(seg.segment,seg.churn_rate_pct); ax.axhline(df.churn.mean()*100,linestyle='--',label='Overall churn'); ax.set_ylabel('Churn rate (%)'); ax.tick_params(axis='x',rotation=12); ax.legend(); fig.tight_layout(); fig.savefig(P/'retention_segments.png',dpi=180); plt.close(fig)
    tests=[]
    def test(i,name,expected,fn):
        try: observed=fn()
        except Exception as e: observed=str(e)
        tests.append([i,name,expected,observed,'PASS' if expected==observed else 'FAIL','validation_log.txt#'+i])
    test('T01','Normal input','160 records; 40 predictions; metrics match',lambda: f'{len(df)} records; {len(pred)} predictions; metrics match')
    test('T02','Empty input','Input contains no records',lambda:validate(df.iloc[:0]))
    test('T03','Invalid churn','Invalid churn label',lambda:validate(df.assign(churn=2)))
    test('T04','Missing file','Input file not found',lambda:read(R/'data/nonexistent.csv'))
    test('T05','Duplicate prediction row','Prediction rows do not match test split',lambda:audit(df,pd.concat([pred,pred.iloc[:1]])))
    test('T06','Mismatched labels','Prediction labels do not match source',lambda:audit(df,pred.assign(churn=1-pred.churn)))
    t=pd.DataFrame(tests,columns=['test_id','test_case','expected','observed','pass_fail','evidence']); t.to_csv(O/'validation-results.csv',index=False)
    (O/'validation_log.txt').write_text('\n\n'.join(' | '.join(x) for x in tests))
    source='Task-03/output' if local else 'Bundled Task-03 output snapshot'
    log=f'TASK 04 — MODEL LIMITATIONS AND RETENTION\nSynthetic practice data\nSource: {source}\nRecords: {len(df)} | Customers: {df.customer_id.nunique()}\n\n'+metrics.to_string(index=False)+'\n\n'+seg.to_string(index=False)+f'\n\nValidation: {(t.pass_fail=="PASS").sum()}/{len(t)} passed\n'
    (O/'run_log.txt').write_text(log); print(log)
    if not t.pass_fail.eq('PASS').all(): raise RuntimeError('Validation failed')
    card=f'''# Model card — Customer churn baseline\n\n## Intended use\nEducational comparison on fictional data only. Not approved for deployment, customer ranking or automated retention decisions.\n\n## Data and methodology\n160 records, eight synthetic IDs; 120 train and 40 test records, six and two IDs respectively. Task 03 used GroupShuffleSplit (25%, seed 42), training-only standard scaling and one-hot encoding, excluding customer ID from predictors. Features: tenure_months, monthly_charge (fictional units), tickets and contract. Target: binary churn. Majority baseline and logistic regression, default 0.5 decision threshold. Task 04 audits saved predictions rather than retraining. Source: {source}.\n\n## Evaluation\n```\n{metrics.to_string(index=False)}\n```\nBoth models: TN=31, FP=0, FN=9, TP=0. Precision is undefined when no positives are predicted and reported as zero by convention. Accuracy reflects majority prevalence; recall is zero. Logistic ROC-AUC is below 0.5 on this split.\n\n## Limitations and safeguards\nOnly eight customers; repeated records are not independent. Two held-out customers cannot establish generalization. No timestamps, outcome horizon, demographic attributes or real-world validation. Task 02 explored the full dataset, so this is not a pristine independent evaluation. Class imbalance may contribute to poor recall; causality and fairness cannot be inferred. No tuning on this test set. Obtain larger time-stamped data, define a prediction horizon, use grouped training-only validation, evaluate recall/precision and calibration, and reserve a fresh independent test set. Require human review and privacy checks before any future deployment.\n'''
    (O/'model_card.md').write_text(card)
    memo=f'''# Retention memo — Proposed experiments\n\n## Decision\nDo not deploy the current churn model. Both models miss all nine positive test records. Use descriptive segments only to design hypothetical experiments, not to label individual customers.\n\n## Evidence\nOverall record-level churn is {df.churn.mean():.1%}.\n```\n{seg.to_string(index=False)}\n```\nSegments overlap and contain repeated IDs; rates are descriptive, not causal or customer-level risk estimates.\n\n## Experiment A: Early-tenure onboarding\nEligibility: future customers with tenure 0–12 months. Randomize eligible unique customers to usual onboarding or enhanced onboarding/check-in. Hypothesis: improved onboarding reduces 90-day churn. Primary metric: 90-day customer-level churn; guardrails: opt-outs, support burden and cost per retained customer.\n\n## Experiment B: Support recovery\nEligibility: future customers with at least six tickets in a predefined observation window (the practice data has no ticket window). Randomize by customer to usual support or proactive issue-resolution follow-up. Primary metric: 90-day churn; secondary: repeat tickets and resolution time; guardrails: satisfaction, contact burden and cost.\n\n## Execution and evaluation\nThese are proposed experiments only, not executed. Define churn and eligibility windows before enrollment; obtain consent where required. Resolve overlap by assigning each customer to one experiment or a prespecified factorial design. Estimate sample size from a real baseline and minimum meaningful effect before launch. Analyze intention-to-treat at customer level, report absolute risk difference and confidence intervals, monitor guardrails and stop for harm. No claims of uplift or ROI without results.\n'''
    (O/'retention_memo.md').write_text(memo)
if __name__=='__main__': run()
