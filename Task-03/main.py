from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, classification_report)

ROOT = Path(__file__).resolve().parent
OUT, PLOTS = ROOT/'output', ROOT/'plots'
FIELDS = ['customer_id','tenure_months','monthly_charge','tickets','contract','churn']
NUM = FIELDS[1:4]
FEATURES = NUM + ['contract']

def validate(df):
    if df.empty: raise ValueError('Input contains no records')
    if not set(FIELDS).issubset(df.columns): raise ValueError('Missing required fields')
    df = df[FIELDS].copy()
    if df.isna().any().any(): raise ValueError('Missing values')
    if df.duplicated().any(): raise ValueError('Duplicate records')
    if not df.churn.isin([0,1]).all(): raise ValueError('churn must be 0 or 1')
    if not df.contract.isin(['Annual','Monthly','Quarterly']).all(): raise ValueError('Invalid contract')
    if not np.isfinite(df[NUM].to_numpy(dtype=float)).all() or (df[NUM]<0).any().any(): raise ValueError('Invalid numeric values')
    if not (df[['tenure_months','tickets']] % 1 == 0).all().all(): raise ValueError('Expected integer counts')
    if df.customer_id.astype(str).str.strip().eq('').any(): raise ValueError('Empty customer ID')
    return df

def read(path):
    if not path.is_file(): raise ValueError('Input file not found')
    try: return validate(pd.read_csv(path,dtype={'customer_id':str}))
    except pd.errors.EmptyDataError: raise ValueError('Input contains no records')

def load():
    original = read(ROOT/'data/practice-data.csv')
    for path in [ROOT.parent/'Task-02/output/eda_customer_history.csv',ROOT/'data/task02_eda_customer_history.csv',ROOT.parent/'Task-01/output/cleaned_customer_history.csv']:
        if path.is_file():
            df=read(path)
            pd.testing.assert_frame_equal(df.reset_index(drop=True),original.reset_index(drop=True))
            return df, str(path.relative_to(ROOT.parent))
    return original,'Task-03/data/practice-data.csv (reconstructed baseline)'

def run():
    OUT.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
    df, source = load()
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(df,groups=df.customer_id))
    train,test=df.iloc[tr],df.iloc[te]
    overlap=set(train.customer_id)&set(test.customer_id)
    assert not overlap
    if train.churn.nunique()!=2 or test.churn.nunique()!=2: raise ValueError('Both classes required in each split')
    X,y=train[FEATURES],train.churn
    Xt,yt=test[FEATURES],test.churn
    prep=ColumnTransformer([('numeric',StandardScaler(),NUM),('contract',OneHotEncoder(handle_unknown='error'),['contract'])])
    models={'Majority baseline':DummyClassifier(strategy='most_frequent'),'Logistic regression':Pipeline([('preprocess',prep),('model',LogisticRegression(max_iter=1000,random_state=42))])}
    metrics=[]; predictions=test[['customer_id','churn']].copy(); predictions.insert(0,'source_row',te)
    fig,axes=plt.subplots(1,2,figsize=(9,4)); rocfig,rocax=plt.subplots(figsize=(6,5))
    reports=[]
    for (name,model),ax in zip(models.items(),axes):
        model.fit(X,y); pred=model.predict(Xt); prob=model.predict_proba(Xt)[:,list(model.classes_).index(1)]
        tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
        metrics.append(dict(model=name,accuracy=accuracy_score(yt,pred),precision=precision_score(yt,pred,zero_division=0),recall=recall_score(yt,pred,zero_division=0),f1=f1_score(yt,pred,zero_division=0),roc_auc=roc_auc_score(yt,prob),tn=tn,fp=fp,fn=fn,tp=tp))
        key=name.lower().replace(' ','_'); predictions[key+'_prediction']=pred; predictions[key+'_probability']=prob
        reports.append(name+'\n'+classification_report(yt,pred,labels=[0,1],zero_division=0))
        ConfusionMatrixDisplay.from_predictions(yt,pred,labels=[0,1],ax=ax,colorbar=False); ax.set_title(name)
        RocCurveDisplay.from_predictions(yt,prob,name=name,ax=rocax)
    fig.tight_layout(); fig.savefig(PLOTS/'confusion_matrices.png',dpi=160); plt.close(fig)
    rocax.plot([0,1],[0,1],'--',color='gray'); rocfig.tight_layout(); rocfig.savefig(PLOTS/'roc_curves.png',dpi=160); plt.close(rocfig)
    m=pd.DataFrame(metrics); m.to_csv(OUT/'model_metrics.csv',index=False)
    ax=m.set_index('model')[['accuracy','precision','recall','f1','roc_auc']].T.plot.bar(figsize=(9,5),rot=0); ax.set_ylim(0,1.05); ax.set_ylabel('Score'); ax.figure.tight_layout(); ax.figure.savefig(PLOTS/'model_comparison.png',dpi=160); plt.close(ax.figure)
    predictions.to_csv(OUT/'test_predictions.csv',index=False)
    train.to_csv(OUT/'train_data.csv',index=False); test.to_csv(OUT/'test_data.csv',index=False)
    membership=df[['customer_id','churn']].copy(); membership.insert(0,'source_row',range(len(df))); membership['split']='train'; membership.loc[te,'split']='test'; membership.to_csv(OUT/'split_membership.csv',index=False)
    df.to_csv(OUT/'working_customer_history.csv',index=False)
    (OUT/'classification_reports.txt').write_text('\n'.join(reports))
    fitted=models['Logistic regression'].named_steps['preprocess']; scaler=fitted.named_transformers_['numeric']; coef=models['Logistic regression'].named_steps['model'].coef_[0]
    pd.DataFrame({'feature':fitted.get_feature_names_out(),'coefficient':coef}).to_csv(OUT/'logistic_coefficients.csv',index=False)
    tests=[]
    def record(i,case,expected,observed,ok): tests.append([i,case,expected,str(observed),'PASS' if ok else 'FAIL','validation_log.txt#'+i])
    record('T01','Normal input','160 rows; 120/40 split; two models',f'{len(df)} rows; {len(train)}/{len(test)} split; {len(m)} models',len(df)==160 and len(train)==120 and len(test)==40 and len(m)==2)
    for i,case,expected,fn in [('T02','Empty input','Input contains no records',lambda:validate(df.iloc[:0])),('T03','Invalid churn','churn must be 0 or 1',lambda:validate(df.assign(churn=2))),('T04','Missing input','Input file not found',lambda:read(ROOT/'data/nonexistent.csv')),('T05','Missing contract','Missing values',lambda:validate(df.assign(contract=None)))]:
        try: fn(); observed='Accepted invalid input'
        except ValueError as e: observed=str(e)
        record(i,case,expected,observed,observed==expected)
    record('T06','Group isolation','0 shared IDs',f'{len(overlap)} shared IDs',not overlap)
    record('T07','Training-only scaling','Scaler means equal training means',scaler.mean_.tolist(),np.allclose(scaler.mean_,X[NUM].mean()))
    record('T08','Majority predictions','All predictions equal training majority',predictions.majority_baseline_prediction.unique().tolist(),predictions.majority_baseline_prediction.eq(y.mode()[0]).all())
    v=pd.DataFrame(tests,columns=['test_id','test_case','expected','observed','pass_fail','evidence']); v.to_csv(OUT/'validation-results.csv',index=False)
    (OUT/'validation_log.txt').write_text('\n'.join(' | '.join(map(str,t)) for t in tests)+'\n')
    log=f'TASK 03 — TRAIN AND EVALUATE BASELINE MODELS\nSynthetic practice data\nPython {sys.version.split()[0]} | sklearn {sklearn.__version__}\nSource: {source}\nOriginal SHA-256: {hashlib.sha256((ROOT/"data/practice-data.csv").read_bytes()).hexdigest()}\nRows: {len(df)} | Train: {len(train)} ({train.customer_id.nunique()} customers) | Test: {len(test)} ({test.customer_id.nunique()} customers)\nShared customer IDs: {len(overlap)}\n'+m.to_string(index=False,float_format=lambda x:f'{x:.4f}')+f'\nValidation: {(v.pass_fail=="PASS").sum()}/{len(v)} passed\n'
    (OUT/'run_log.txt').write_text(log); print(log)
    if not v.pass_fail.eq('PASS').all(): raise RuntimeError('Validation failed')
    return m

if __name__=='__main__': run()
