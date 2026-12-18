"""
SleepWell - checks on the evaluation methodology of train_model.py.

Run after train_model.py:  python verify_methodology.py
Writes model/methodology_report.json.

Checks:
 1. Leakage by construction: the features do not include the target
    or any column computed from it; all preprocessing is inside the
    Pipeline, so scaling/encoding is fitted on training folds only.
 2. Split hygiene: subject IDs are unique and no subject appears in
    both the training and the test set; exact duplicate rows.
 3. Stability: the held-out result is repeated over 30 different
    stratified 80/20 splits (same model settings), compared with the
    majority-class baseline on each split.
 4. Significance: permutation test on the training set (labels are
    shuffled 100 times) to check the model does better than chance.

None of these checks change the saved model or its reported metrics.
"""

import json
import os

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (StratifiedKFold, permutation_test_score,
                                     train_test_split)

from train_model import (MODEL_DIR, RANDOM_STATE, load_dataset)
import joblib

REPORT_PATH = os.path.join(MODEL_DIR, 'methodology_report.json')


def main():
    raw, rows_raw, X, y = load_dataset()
    pipeline = joblib.load(os.path.join(MODEL_DIR, 'sleep_model.joblib'))
    with open(os.path.join(MODEL_DIR, 'metrics.json'), encoding='utf-8') as f:
        metrics = json.load(f)

    report = {}

    # 1. Leakage by construction
    target_related = ['Sleep efficiency', 'REM sleep percentage',
                      'Deep sleep percentage', 'Light sleep percentage',
                      'Awakenings', 'Wakeup time']
    report['features_used'] = list(X.columns)
    report['target_source_column'] = 'Sleep efficiency'
    report['target_or_sleep_outcome_columns_used_as_features'] = [
        c for c in target_related if c in X.columns]
    report['preprocessing_inside_pipeline'] = [
        name for name, _ in pipeline.steps]

    # 2. Split hygiene (same split as train_model.py)
    usable = raw.loc[X.index]
    ids_train, ids_test = train_test_split(
        usable['ID'], test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    report['subject_ids_unique'] = bool(usable['ID'].is_unique)
    report['subject_id_overlap_train_test'] = int(
        len(set(ids_train) & set(ids_test)))
    report['exact_duplicate_rows_in_file'] = int(
        raw.drop(columns=['ID']).duplicated().sum())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    train_keys = set(map(tuple, X_train.astype(str).values))
    report['test_rows_whose_feature_values_also_occur_in_train'] = int(
        sum(tuple(r) in train_keys for r in X_test.astype(str).values))
    report['test_rows'] = int(len(X_test))

    # 3. Stability over 30 stratified splits
    accs, f1s, bases = [], [], []
    for seed in range(30):
        a_tr, a_te, b_tr, b_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        model = clone(pipeline).fit(a_tr, b_tr)
        pred = model.predict(a_te)
        accs.append(accuracy_score(b_te, pred))
        f1s.append(f1_score(b_te, pred, average='macro'))
        base = DummyClassifier(strategy='most_frequent').fit(a_tr, b_tr)
        bases.append(accuracy_score(b_te, base.predict(a_te)))
    report['repeated_holdout_30_splits'] = {
        'accuracy_mean': round(float(np.mean(accs)), 4),
        'accuracy_std': round(float(np.std(accs)), 4),
        'accuracy_min': round(float(np.min(accs)), 4),
        'accuracy_max': round(float(np.max(accs)), 4),
        'macro_f1_mean': round(float(np.mean(f1s)), 4),
        'baseline_accuracy_mean': round(float(np.mean(bases)), 4),
        'splits_where_model_beats_baseline': int(
            sum(a > b for a, b in zip(accs, bases))),
    }

    # 4. Permutation test on the training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    score, perm_scores, p_value = permutation_test_score(
        clone(pipeline), X_train, y_train, cv=cv, scoring='f1_macro',
        n_permutations=100, random_state=RANDOM_STATE, n_jobs=-1)
    report['permutation_test_train_cv_macro_f1'] = {
        'score': round(float(score), 4),
        'mean_score_with_shuffled_labels': round(float(np.mean(perm_scores)),
                                                 4),
        'p_value': round(float(p_value), 4),
        'n_permutations': 100,
    }

    report['reported_test_accuracy_unchanged'] = metrics['test_accuracy']

    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f'\nSaved: {REPORT_PATH}')


if __name__ == '__main__':
    main()
