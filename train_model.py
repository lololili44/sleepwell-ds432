"""
SleepWell - model training script (DS432 Homework 2, Section 2.2).

Dataset : Sleep Efficiency Dataset, published on Kaggle by "Equilibriumm"
          https://www.kaggle.com/datasets/equilibriumm/sleep-efficiency
          File: data/Sleep_Efficiency.csv (452 rows, 15 columns)

Target  : sleep_quality (Good / Fair / Poor), derived from the dataset's
          measured "Sleep efficiency" column:
              Good >= 0.85, Fair 0.75 to <0.85, Poor < 0.75

Features: the three SleepWell form inputs that the dataset also records
          - Sleep duration     -> sleep_hours
          - Bedtime            -> bedtime_hours (hours after 12:00 noon)
          - Exercise frequency -> activity_per_week bucket (0, 1-2, 3-4, 5-7)
          Stress Level is not used: the dataset has no stress variable.

Usage   : python train_model.py
Output  : model/sleep_model.joblib  (preprocessing + classifier pipeline)
          model/metrics.json        (evaluation results and metadata)
"""

import hashlib
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_features import (ACTIVITY_BUCKETS, CATEGORICAL_FEATURES,
                         FAIR_THRESHOLD, FEATURE_COLUMNS, GOOD_THRESHOLD,
                         NUMERIC_FEATURES, bedtime_to_hours_after_noon,
                         efficiency_to_label, exercise_count_to_bucket)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'Sleep_Efficiency.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'sleep_model.joblib')
METRICS_PATH = os.path.join(MODEL_DIR, 'metrics.json')

RANDOM_STATE = 42
CLASS_ORDER = ['Good', 'Fair', 'Poor']


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def load_dataset():
    raw = pd.read_csv(DATA_PATH)
    rows_raw = len(raw)

    # Only rows with the three needed inputs and the target are usable
    df = raw.dropna(subset=['Sleep duration', 'Bedtime',
                            'Exercise frequency', 'Sleep efficiency']).copy()

    bedtime = pd.to_datetime(df['Bedtime'])
    features = pd.DataFrame({
        'sleep_hours': df['Sleep duration'].astype(float),
        'bedtime_hours': [bedtime_to_hours_after_noon(t.hour, t.minute)
                          for t in bedtime],
        'activity_per_week': df['Exercise frequency'].map(
            exercise_count_to_bucket),
    }, columns=FEATURE_COLUMNS)
    target = df['Sleep efficiency'].map(efficiency_to_label)

    return raw, rows_raw, features, target


def build_preprocessor():
    return ColumnTransformer([
        ('num', StandardScaler(), NUMERIC_FEATURES),
        ('cat', OneHotEncoder(categories=[ACTIVITY_BUCKETS],
                              handle_unknown='ignore'),
         CATEGORICAL_FEATURES),
    ])


def main():
    raw, rows_raw, X, y = load_dataset()
    print(f'Dataset: {DATA_PATH}')
    print(f'Rows in file: {rows_raw}, usable rows: {len(X)}')
    print('Class counts:', y.value_counts().to_dict())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f'Train rows: {len(X_train)}, test rows: {len(X_test)}')

    # Model selection with 5-fold cross-validation on the TRAINING set only
    candidates = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForestClassifier': RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5,
            random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([('preprocess', build_preprocessor()),
                         ('model', estimator)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                 scoring='f1_macro')
        cv_results[name] = round(float(scores.mean()), 4)
        print(f'CV macro-F1 {name}: {scores.mean():.4f} '
              f'(+/- {scores.std():.4f})')

    best_name = max(cv_results, key=cv_results.get)
    print(f'Selected model: {best_name}')

    pipeline = Pipeline([('preprocess', build_preprocessor()),
                         ('model', candidates[best_name])])
    pipeline.fit(X_train, y_train)

    # Final, one-time evaluation on the held-out test set
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')

    baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))

    report = classification_report(y_test, y_pred, labels=CLASS_ORDER,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)

    print(f'\nTest accuracy: {accuracy:.4f}')
    print(f'Test macro-F1: {macro_f1:.4f}')
    print(f'Majority-class baseline accuracy: {baseline_accuracy:.4f}')
    print(classification_report(y_test, y_pred, labels=CLASS_ORDER,
                                zero_division=0))
    print('Confusion matrix (rows = true, columns = predicted):',
          CLASS_ORDER)
    print(matrix)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    metrics = {
        'trained_at_utc': datetime.now(timezone.utc).isoformat(
            timespec='seconds'),
        'dataset': {
            'name': 'Sleep Efficiency Dataset',
            'publisher': 'Equilibriumm (Kaggle)',
            'url': 'https://www.kaggle.com/datasets/equilibriumm/'
                   'sleep-efficiency',
            'file': 'data/Sleep_Efficiency.csv',
            'sha256': sha256_of(DATA_PATH),
            'rows_in_file': rows_raw,
            'columns_in_file': int(raw.shape[1]),
            'rows_used': int(len(X)),
        },
        'features': FEATURE_COLUMNS,
        'target': 'sleep_quality (Good / Fair / Poor) from Sleep efficiency',
        'label_thresholds': {'Good': f'>= {GOOD_THRESHOLD}',
                             'Fair': f'>= {FAIR_THRESHOLD} and '
                                     f'< {GOOD_THRESHOLD}',
                             'Poor': f'< {FAIR_THRESHOLD}'},
        'class_counts': {k: int(v) for k, v in y.value_counts().items()},
        'split': {'test_size': 0.2, 'stratified': True,
                  'random_state': RANDOM_STATE,
                  'train_rows': int(len(X_train)),
                  'test_rows': int(len(X_test))},
        'cv_macro_f1_on_train': cv_results,
        'selected_model': best_name,
        'test_accuracy': round(float(accuracy), 4),
        'test_macro_f1': round(float(macro_f1), 4),
        'baseline_most_frequent_accuracy': round(float(baseline_accuracy), 4),
        'per_class': {c: {k: round(float(v), 4)
                          for k, v in report[c].items()}
                      for c in CLASS_ORDER},
        'confusion_matrix': {'labels': CLASS_ORDER,
                             'matrix': matrix.tolist()},
        'scikit_learn_version': sklearn.__version__,
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__,
    }
    with open(METRICS_PATH, 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2)

    print(f'\nSaved model:   {MODEL_PATH}')
    print(f'Saved metrics: {METRICS_PATH}')


if __name__ == '__main__':
    main()
