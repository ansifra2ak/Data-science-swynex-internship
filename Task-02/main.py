"""Task 02: descriptive EDA of synthetic customer history."""
from pathlib import Path
import hashlib
import platform
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA, OUTPUT, PLOTS = (ROOT / x for x in ('data', 'output', 'plots'))
FIELDS = ['customer_id','tenure_months','monthly_charge','tickets','contract','churn']
TENURE = ['0–12','13–24','25–36','37–48','49–60','61+']
TICKETS = ['0–2','3–5','6+']

def validate(df):
    if list(df.columns) != FIELDS:
        raise ValueError('Unexpected input schema')
    if df.empty:
        raise ValueError('Input contains no records')
    df = df.copy()
    for col in ['customer_id','contract']:
        df[col] = df[col].astype('string').str.strip().replace('', pd.NA)
    if df.isna().any().any():
        raise ValueError('Missing values: ' + str(df.isna().sum().loc[lambda x:x>0].to_dict()))
    for col in ['tenure_months','monthly_charge','tickets','churn']:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col]).all() or (df[col] < 0).any():
            raise ValueError(f'{col} must be finite and nonnegative')
    for col in ['tenure_months','tickets','churn']:
        if (df[col] % 1 != 0).any():
            raise ValueError(f'{col} must be an integer')
        df[col] = df[col].astype(int)
    if not df.churn.isin([0,1]).all():
        raise ValueError('churn must be 0 or 1')
    if not df.contract.isin(['Monthly','Quarterly','Annual']).all():
        raise ValueError('Unknown contract type')
    if df.duplicated().any():
        raise ValueError('Exact duplicate records require review')
    return df

def load_input():
    raw_path = DATA/'practice-data.csv'
    raw = validate(pd.read_csv(raw_path, dtype={'customer_id':'string'}))
    candidates = [ROOT.parent/'Task-01/output/cleaned_customer_history.csv', DATA/'task01_cleaned_customer_history.csv']
    for candidate in candidates:
        if candidate.exists():
            previous = validate(pd.read_csv(candidate, dtype={'customer_id':'string'}))
            try:
                pd.testing.assert_frame_equal(raw.reset_index(drop=True), previous.reset_index(drop=True), check_dtype=False)
            except AssertionError as exc:
                raise ValueError(f'Task 1 baseline differs from supplied input: {candidate.name}') from exc
            return previous, str(candidate.relative_to(ROOT.parent)), hashlib.sha256(raw_path.read_bytes()).hexdigest()
    return raw, 'Reconstructed baseline from supplied practice-data.csv', hashlib.sha256(raw_path.read_bytes()).hexdigest()

def grouped(df, col):
    t = df.groupby(col, observed=True, sort=True).churn.agg(records='size', churned='sum').reset_index()
    t['not_churned'] = t.records - t.churned
    t['churn_rate_pct'] = 100*t.churned/t.records
    return t

def analyse(df):
    df = validate(df)
    df['tenure_group'] = pd.cut(df.tenure_months, [-1,12,24,36,48,60,np.inf], labels=TENURE)
    df['ticket_group'] = pd.cut(df.tickets, [-1,2,5,np.inf], labels=TICKETS)
    tables = {name:grouped(df, col) for name,col in [('churn_by_tenure','tenure_group'),('churn_by_ticket_group','ticket_group'),('churn_by_ticket_count','tickets'),('churn_by_contract','contract')]}
    return df, tables

def create_outputs(df, tables):
    OUTPUT.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
    df.to_csv(OUTPUT/'eda_customer_history.csv', index=False)
    pd.DataFrame({'field':FIELDS,'missing_values':df[FIELDS].isna().sum().values}).to_csv(OUTPUT/'missing_values.csv',index=False)
    df[FIELDS].describe(include='all').to_csv(OUTPUT/'descriptive_statistics.csv')
    for name, table in tables.items():
        table.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.6f')
    overall = pd.DataFrame({'status':['Not churned','Churned'],'records':[(df.churn==0).sum(),df.churn.sum()]})
    overall['percentage'] = 100*overall.records/len(df)
    overall.to_csv(OUTPUT/'churn_distribution.csv',index=False)
    def bar(labels, rates, counts, title, xlabel, filename):
        fig, ax = plt.subplots(figsize=(9,5))
        bars = ax.bar([str(x) for x in labels],rates,color='#247C9B',width=.65)
        ax.axhline(100*df.churn.mean(),linestyle='--',color='#9A542B',label='Overall churn rate')
        for b, rate, n in zip(bars,rates,counts):
            ax.annotate(f'{rate:.1f}%\n(n={n})',(b.get_x()+b.get_width()/2,rate),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
        ax.set_ylim(0,max(45,max(rates)+12)); ax.set_ylabel('Churn rate (%)'); ax.set_xlabel(xlabel)
        ax.set_title(title,loc='left',weight='bold'); ax.legend(loc='upper right',frameon=False)
        ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
        fig.text(.02,.015,'Synthetic practice data • row-level rates • n = records',fontsize=9,color='#555555')
        fig.tight_layout(rect=[0,.045,1,1]); fig.savefig(PLOTS/filename,dpi=180); plt.close(fig)
    for name,title,xlabel in [('churn_by_tenure','Churn rate by tenure','Tenure (months)'),('churn_by_ticket_group','Churn rate by support ticket group','Support tickets'),('churn_by_ticket_count','Churn rate by exact support ticket count','Support tickets'),('churn_by_contract','Churn rate by contract','Contract type')]:
        t=tables[name]; bar(t.iloc[:,0],t.churn_rate_pct,t.records,title,xlabel,name+'.png')
    fig,ax=plt.subplots(figsize=(7,4.5)); ax.bar(overall.status, overall.records,color=['#247C9B','#C47C39']); ax.bar_label(ax.containers[0],labels=[f'{n} ({p:.0f}%)' for n,p in zip(overall.records,overall.percentage)],padding=4); ax.set_ylim(0,max(overall.records)*1.2); ax.set_ylabel('Records'); ax.set_title('Overall churn distribution',loc='left',weight='bold'); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(PLOTS/'churn_distribution.png',dpi=180); plt.close(fig)
    return overall

def tests(df):
    rows=[]
    def record(id,case,expected,observed,passed):
        rows.append(dict(test_id=id,test_case=case,expected=expected,observed=observed,pass_fail='PASS' if passed else 'FAIL',evidence=f'validation_log.txt#{id}'))
    _, t=analyse(df)
    totals_ok=all(x.records.sum()==len(df) and x.churned.sum()==df.churn.sum() and x.churn_rate_pct.between(0,100).all() for x in t.values())
    record('T01','Normal input','160 records; 32 churn-positive; all group totals reconcile',f'{len(df)} records; {df.churn.sum()} churn-positive; totals reconcile={totals_ok}',len(df)==160 and df.churn.sum()==32 and totals_ok)
    def rejection(id,case,bad,expected):
        try:
            validate(bad); observed='Accepted unexpectedly'
        except ValueError as exc: observed=str(exc)
        record(id,case,expected,observed,observed.startswith(expected))
    rejection('T02','Empty input',df.iloc[:0],'Input contains no records')
    bad=df.copy(); bad.loc[bad.index[0],'churn']=2; rejection('T03','Invalid churn label',bad,'churn must be 0 or 1')
    bad=df.copy(); bad.loc[bad.index[0],'tickets']=-1; rejection('T04','Negative ticket count',bad,'tickets must be finite and nonnegative')
    bad=df.copy(); bad.loc[bad.index[0],'contract']=pd.NA; rejection('T05','Missing contract',bad,'Missing values:')
    tiny=pd.DataFrame({'g':['A','A','B','B'],'churn':[0,1,0,0]}); rates=grouped(tiny,'g').churn_rate_pct.tolist()
    record('T06','Known arithmetic on synthetic example','A=50%; B=0%',str(rates),rates==[50,0])
    results=pd.DataFrame(rows)
    results.to_csv(OUTPUT/'validation-results.csv',index=False)
    (OUTPUT/'validation_log.txt').write_text('\n\n'.join(f"{r['test_id']} — {r['test_case']}\nExpected: {r['expected']}\nObserved: {r['observed']}\nResult: {r['pass_fail']}" for r in rows)+'\n')
    return results

def report(df,tables,source,digest,results):
    top=tables['churn_by_tenure'].sort_values('churn_rate_pct',ascending=False).iloc[0]
    ticket=tables['churn_by_ticket_group']; exact=tables['churn_by_ticket_count']
    summary=f'''# Task 02 — EDA findings\n\nSynthetic practice data, not real customer records.\n\n- Baseline: {source}. The supplied input is retained unchanged.\n- SHA-256: `{digest}`.\n- {len(df)} records across {df.customer_id.nunique()} repeated customer IDs; {df.churn.sum()} churn-positive rows ({100*df.churn.mean():.2f}%).\n- Highest observed tenure group: {top.iloc[0]} months, {top.churned}/{top.records} = {top.churn_rate_pct:.2f}%.\n- Grouped ticket rates: {', '.join(f'{r.ticket_group}: {r.churned}/{r.records} ({r.churn_rate_pct:.2f}%)' for r in ticket.itertuples())}.\n- Exact ticket counts are not monotonic: see the separate table and plot.\n- Churn rate = churn-positive records / records in group × 100. Empty groups are omitted; not assigned zero.\n- Tenure bins are inclusive integer ranges: 0–12, 13–24, 25–36, 37–48, 49–60, 61+. Tickets: 0–2, 3–5, 6+. These are analyst-selected descriptive bins.\n- All rows are used only for descriptive EDA, not model fitting or tuning. For predictive decisions use Task 1 training groups only; the held-out groups have been viewed here, so independent evaluation would need fresh data.\n- Repeated IDs are not independent customers; no dates, observation windows or currency units are provided. Results are row-level associations and do not establish causality. No model is trained.\n- Missing, duplicate and invalid records are rejected, not silently modified.\n- Validation: {(results.pass_fail=='PASS').sum()}/{len(results)} passed.\n'''
    (OUTPUT/'findings.md').write_text(summary)
    log=f'TASK 02 — EXPLORE CHURN DRIVERS\nSynthetic practice data\nPython {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__} | matplotlib {matplotlib.__version__}\nBaseline: {source}\nInput SHA-256: {digest}\nRows: {len(df)} | Unique IDs: {df.customer_id.nunique()} | Overall churn: {100*df.churn.mean():.2f}%\nMissing values: {df.isna().sum().sum()} | Exact duplicate rows: {df.duplicated().sum()}\n'
    for name,t in tables.items(): log+=f'\n{name}:\n{t.to_string(index=False,float_format=lambda x:f"{x:.2f}")}\n'
    log+=f'\nValidation: {(results.pass_fail=="PASS").sum()}/{len(results)} passed\nPlots: {len(list(PLOTS.glob("*.png")))}\nOutputs: output/\n'
    (OUTPUT/'run_log.txt').write_text(log); print(log)
    if not results.pass_fail.eq('PASS').all(): raise RuntimeError('Validation failed')

def main():
    df, source, digest=load_input()
    eda,tables=analyse(df)
    create_outputs(eda,tables)
    results=tests(df)
    report(eda,tables,source,digest,results)

if __name__=='__main__': main()
