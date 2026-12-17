"""Task 01 — Prepare customer history (synthetic practice data)."""
from pathlib import Path
import hashlib
import platform
import tempfile
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data' / 'practice-data.csv'
OUT = ROOT / 'output'
FIELDS = ['customer_id', 'tenure_months', 'monthly_charge', 'tickets', 'contract', 'churn']
NUMERIC = ['tenure_months', 'monthly_charge', 'tickets', 'churn']
CONTRACTS = {'Monthly', 'Quarterly', 'Annual'}
SEED = 42
TEST_SIZE = 0.25


def load_and_clean(path):
    """Inspect missing values and reject invalid input rather than silently fill it."""
    if not path.is_file():
        raise ValueError('Input file not found')
    try:
        raw = pd.read_csv(path, dtype={'customer_id': 'string', 'contract': 'string'})
    except pd.errors.EmptyDataError as exc:
        raise ValueError('Input contains no records') from exc
    if set(raw.columns) != set(FIELDS) or len(raw.columns) != len(FIELDS):
        raise ValueError('Input schema does not match the six required fields')
    if raw.empty:
        raise ValueError('Input contains no records')
    df = raw[FIELDS].copy()
    for name in ['customer_id', 'contract']:
        df[name] = df[name].str.strip().replace('', pd.NA)
    missing = df.isna().sum()
    if missing.any():
        raise ValueError(f'Missing values: {missing[missing > 0].to_dict()}')
    for name in NUMERIC:
        values = pd.to_numeric(df[name], errors='coerce')
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f'{name} must contain finite numeric values')
        if (values < 0).any():
            raise ValueError(f'{name} must be non-negative')
        if name != 'monthly_charge':
            if (values % 1 != 0).any():
                raise ValueError(f'{name} must contain integers')
            values = values.astype('int64')
        df[name] = values
    if not df['churn'].isin([0, 1]).all():
        raise ValueError('churn must be 0 or 1')
    if not df['contract'].isin(CONTRACTS).all():
        raise ValueError('contract contains an unsupported category')
    return df, missing


def prepare(path):
    df, missing = load_and_clean(path)
    if df['customer_id'].nunique() < 2:
        raise ValueError('At least two distinct customers are required for a group split')
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df['customer_id']))
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()
    train_ids = set(train['customer_id'])
    test_ids = set(test['customer_id'])
    if train_ids & test_ids:
        raise RuntimeError('Customer leakage detected')
    # Fit only on training contracts, with neither customer_id nor churn as input.
    encoder = OneHotEncoder(handle_unknown='error', sparse_output=False, dtype=np.int64)
    encoder.fit(train[['contract']])
    contract_cols = list(encoder.get_feature_names_out(['contract']))

    def encode(part):
        values = encoder.transform(part[['contract']])
        encoded = pd.DataFrame(values, columns=contract_cols, index=part.index)
        return pd.concat([part[['customer_id', 'tenure_months', 'monthly_charge', 'tickets']],
                          encoded, part[['churn']]], axis=1)

    train_encoded = encode(train)
    test_encoded = encode(test)
    clean = pd.concat([train_encoded, test_encoded]).sort_index()
    membership = df[['customer_id']].drop_duplicates().copy()
    membership['split'] = membership['customer_id'].map(
        {**dict.fromkeys(train_ids, 'train'), **dict.fromkeys(test_ids, 'test')})
    membership['record_count'] = membership['customer_id'].map(df['customer_id'].value_counts())
    features = ['tenure_months', 'monthly_charge', 'tickets'] + contract_cols
    assert len(clean) == len(df) == len(train) + len(test)
    assert clean.index.is_unique and not clean.isna().any().any()
    assert (clean[contract_cols].sum(axis=1) == 1).all()
    assert not {'customer_id', 'churn'} & set(features)
    return df, missing, clean, train_encoded, test_encoded, membership, features, contract_cols


def validate(result):
    df, missing, clean, train, test, membership, features, contract_cols = result
    rows = []

    def record(test_id, case, expected, observed, passed):
        rows.append(dict(test_id=test_id, test_case=case, expected=expected,
                         observed=observed, pass_fail='PASS' if passed else 'FAIL',
                         evidence=f'validation_log.txt#{test_id}'))

    overlap = len(set(train.customer_id) & set(test.customer_id))
    one_hot = bool((clean[contract_cols].sum(axis=1) == 1).all())
    normal_ok = (len(df) == len(clean) == 160 and len(train) + len(test) == 160
                 and int(missing.sum()) == 0 and overlap == 0 and one_hot
                 and len(contract_cols) == 3 and not {'customer_id', 'churn'} & set(features))
    record('T01', 'Normal input', '160 rows retained; no missing values; 3 one-hot columns; no shared IDs',
           f'{len(clean)} rows; {int(missing.sum())} missing; {len(contract_cols)} encoded columns; '
           f'{overlap} shared IDs; valid one-hot rows={one_hot}', normal_ok)

    def expect_rejection(test_id, case, path, expected_message):
        try:
            prepare(path)
        except (ValueError, RuntimeError) as exc:
            record(test_id, case, f'Reject: {expected_message}', str(exc), expected_message in str(exc))
        else:
            record(test_id, case, f'Reject: {expected_message}', 'Input accepted unexpectedly', False)

    # Synthetic mutations live in a temporary directory; original input is untouched.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        empty = tmp / 'empty.csv'
        df.iloc[:0].to_csv(empty, index=False)
        expect_rejection('T02', 'Missing or empty input: header-only file', empty, 'Input contains no records')
        bad = df.copy()
        bad.loc[bad.index[0], 'churn'] = 2
        invalid = tmp / 'invalid_churn.csv'
        bad.to_csv(invalid, index=False)
        expect_rejection('T03', 'Constraint violation: churn=2', invalid, 'churn must be 0 or 1')
        missing_df = df.copy()
        missing_df.loc[missing_df.index[0], 'contract'] = pd.NA
        missing_path = tmp / 'missing_contract.csv'
        missing_df.to_csv(missing_path, index=False)
        expect_rejection('T04', 'Missing contract cell', missing_path, 'Missing values:')
        expect_rejection('T05', 'Missing input file', tmp / 'absent.csv', 'Input file not found')
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    result = prepare(SOURCE)
    df, missing, clean, train, test, membership, features, contract_cols = result
    df.to_csv(OUT / 'cleaned_customer_history.csv', index=False)
    clean.to_csv(OUT / 'encoded_customer_history.csv', index=False)
    membership.to_csv(OUT / 'split_membership.csv', index=False)
    train.to_csv(OUT / 'train_data.csv', index=False)
    test.to_csv(OUT / 'test_data.csv', index=False)
    for name, part in [('train', train), ('test', test)]:
        part[features].to_csv(OUT / f'X_{name}.csv', index=False)
        part[['churn']].to_csv(OUT / f'y_{name}.csv', index=False)
    missing.rename('missing_count').rename_axis('field').reset_index().to_csv(OUT / 'missing_values.csv', index=False)
    summary = pd.DataFrame([
        {'split': name, 'records': len(part), 'customers': part.customer_id.nunique(),
         'churn_0': int((part.churn == 0).sum()), 'churn_1': int((part.churn == 1).sum())}
        for name, part in [('all', clean), ('train', train), ('test', test)]])
    summary.to_csv(OUT / 'split_summary.csv', index=False)
    plan = f'''# Split plan\n\nSynthetic customer churn practice data.\n\n- Split strategy: GroupShuffleSplit by customer_id; test_size={TEST_SIZE}, random_state={SEED}.\n- Train: {len(train)} rows, {train.customer_id.nunique()} customers; test: {len(test)} rows, {test.customer_id.nunique()} customers.\n- Train IDs: {', '.join(sorted(train.customer_id.unique()))}.\n- Test IDs: {', '.join(sorted(test.customer_id.unique()))}.\n- Shared customer IDs: {len(set(train.customer_id) & set(test.customer_id))}.\n- One-hot encoder learned training categories only: {', '.join(contract_cols)}. Unknown categories are rejected.\n- Model features: {', '.join(features)}. Target: churn. Customer IDs are audit metadata, not predictors.\n- Use X_train/y_train for training and X_test/y_test for final evaluation; preserve row alignment.\n- Encoded full table is for inspection, not for model training before splitting.\n- Split is group-random, not stratified or chronological. There are only eight customers and no dates. No model is trained in Task 1.\n'''
    (OUT / 'split_plan.md').write_text(plan, encoding='utf-8')
    rows = validate(result)
    template = pd.read_csv(ROOT / 'documents' / 'validation-template.csv')
    pd.DataFrame(rows, columns=template.columns).to_csv(OUT / 'validation-results.csv', index=False)
    log = '\n\n'.join(f"{r['test_id']} | {r['test_case']} | {r['pass_fail']}\nExpected: {r['expected']}\nObserved: {r['observed']}" for r in rows)
    (OUT / 'validation_log.txt').write_text('SYNTHETIC VALIDATION CASES\n\n' + log + '\n', encoding='utf-8')
    passed = sum(r['pass_fail'] == 'PASS' for r in rows)
    report = f'''TASK 01 — PREPARE CUSTOMER HISTORY
Synthetic practice dataset
Python: {platform.python_version()} | pandas: {pd.__version__} | numpy: {np.__version__} | scikit-learn: {sklearn.__version__}
Input SHA-256: {hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
Rows: {len(df)} | Fields: {len(df.columns)} | Unique customers: {df.customer_id.nunique()}
Exact duplicate rows: {df.duplicated().sum()}
Missing values by field:
{missing.to_string()}
Contract counts:
{df.contract.value_counts().to_string()}
Split summary:
{summary.to_string(index=False)}
Shared customer IDs: {len(set(train.customer_id) & set(test.customer_id))}
Encoded columns: {', '.join(contract_cols)}
Validation: {passed}/{len(rows)} passed
Output directory: output/
'''
    (OUT / 'run_log.txt').write_text(report, encoding='utf-8')
    print(report)
    if passed != len(rows):
        raise SystemExit('One or more validation cases failed; inspect validation_log.txt')


if __name__ == '__main__':
    main()
