"""
Shared feature preparation for SleepWell.

Both train_model.py (training) and app.py (inference) import these
functions, so the model always receives features prepared in exactly
the same way.

Model input features (from the existing SleepWell form):
    sleep_hours         - Daily Sleep Hours (float, hours)
    bedtime_hours       - Bedtime converted to hours after 12:00 noon
                          (e.g. 22:00 -> 10.0, 01:30 -> 13.5), so that
                          late-evening and after-midnight bedtimes are
                          on one continuous scale
    activity_per_week   - Physical Activity per Week bucket:
                          '0', '1-2', '3-4' or '5-7'

Stress Level is collected and saved by the form, but it is NOT a model
feature: the training dataset has no stress variable (see README.md).
"""

from datetime import datetime

import pandas as pd

FEATURE_COLUMNS = ['sleep_hours', 'bedtime_hours', 'activity_per_week']
NUMERIC_FEATURES = ['sleep_hours', 'bedtime_hours']
CATEGORICAL_FEATURES = ['activity_per_week']
ACTIVITY_BUCKETS = ['0', '1-2', '3-4', '5-7']

# Target labels, derived from the dataset's measured sleep efficiency
GOOD_THRESHOLD = 0.85   # >= 85% is the commonly used "normal" cut-off
FAIR_THRESHOLD = 0.75   # 75% to <85% = Fair, <75% = Poor (project choice)


def bedtime_to_hours_after_noon(hour, minute):
    """Convert a clock time to hours after 12:00 noon (0 to <24)."""
    return ((hour + minute / 60.0) - 12.0) % 24.0


def bedtime_string_to_hours(bedtime):
    """'HH:MM' string from the form -> hours after noon."""
    parsed = datetime.strptime(bedtime, '%H:%M')
    return bedtime_to_hours_after_noon(parsed.hour, parsed.minute)


def exercise_count_to_bucket(count):
    """Number of exercise days per week -> the form's activity bucket."""
    count = float(count)
    if count < 0.5:
        return '0'
    if count < 2.5:
        return '1-2'
    if count < 4.5:
        return '3-4'
    return '5-7'


def efficiency_to_label(efficiency):
    """Measured sleep efficiency (0-1) -> Good / Fair / Poor."""
    if efficiency >= GOOD_THRESHOLD:
        return 'Good'
    if efficiency >= FAIR_THRESHOLD:
        return 'Fair'
    return 'Poor'


def build_feature_frame(sleep_hours, bedtime, activity):
    """
    Build the one-row model input from validated form values.

    sleep_hours: float, bedtime: 'HH:MM', activity: one of ACTIVITY_BUCKETS
    """
    return pd.DataFrame([{
        'sleep_hours': float(sleep_hours),
        'bedtime_hours': bedtime_string_to_hours(bedtime),
        'activity_per_week': str(activity),
    }], columns=FEATURE_COLUMNS)
