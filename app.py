
from flask import Flask, render_template, request, redirect, url_for, jsonify
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text
from datetime import datetime
import math
import os
from types import SimpleNamespace

import joblib

from ml_features import build_feature_frame, FEATURE_COLUMNS

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'sleep_model.joblib')

# Public demo mode (set SLEEPWELL_PUBLIC_MODE=1 on Render):
# predictions are shown but NOT saved, and the Records page does not
# list database records. SQLite persistence is demonstrated locally.
PUBLIC_MODE = os.environ.get('SLEEPWELL_PUBLIC_MODE') == '1'

# Database Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///sleep.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)


# Database Model
class SleepRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sleeping_hours = db.Column(db.Float, nullable=False)
    bedtime = db.Column(db.String(5), nullable=False)
    stress_level = db.Column(db.String(20), nullable=False)
    physical_activity = db.Column(db.String(20), nullable=False)
    sleep_quality = db.Column(db.String(20), nullable=False)
    score = db.Column(db.Integer, nullable=False)
    # 'ml' = scikit-learn model (score holds confidence in %),
    # 'rule-based' = Homework 1 rules (score holds points out of 9)
    prediction_method = db.Column(
        db.String(20), nullable=False, default='rule-based'
    )


@app.context_processor
def inject_mode():
    return {'public_mode': PUBLIC_MODE}


# Load the trained ML model once, when the application starts
model = None
model_error = None

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:  # reported by /health and on the form
    model_error = f'{type(exc).__name__}: {exc}'
    app.logger.error('Could not load ML model: %s', model_error)


# Machine learning prediction (replaces the Homework 1 rules)
def predict_sleep_quality(hours, bedtime, activity):

    features = build_feature_frame(hours, bedtime, activity)

    quality = str(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    class_probabilities = {
        str(label): round(float(p), 4)
        for label, p in zip(model.classes_, probabilities)
    }

    return quality, class_probabilities[quality], class_probabilities


# Server-side Validation
def validate_inputs(hours, bedtime, stress, activity):

    if not all([hours, bedtime, stress, activity]):
        return 'Please fill in all required fields.'

    try:
        hours = float(hours)
    except ValueError:
        return 'Please enter a valid number of sleep hours.'

    if not math.isfinite(hours) or not 0.1 <= hours <= 24:
        return 'Sleep hours must be between 0.1 and 24.'

    try:
        parsed_time = datetime.strptime(bedtime, '%H:%M')

        if parsed_time.strftime('%H:%M') != bedtime:
            return 'Please enter a valid bedtime.'

    except ValueError:
        return 'Please enter a valid bedtime.'

    if stress not in ['low', 'moderate', 'high']:
        return 'Please select a valid stress level.'

    if activity not in ['0', '1-2', '3-4', '5-7']:
        return 'Please select a valid physical activity level.'

    return None


REQUIRED_API_FIELDS = [
    'sleepingHours', 'bedtime', 'stressLevel', 'physicalActivity'
]


# Home Page
@app.route('/', methods=['GET', 'POST'])
def home():

    if request.method == 'POST':

        hours = request.form.get('sleepingHours', '').strip()
        bedtime = request.form.get('bedtime', '')
        stress = request.form.get('stressLevel', '')
        activity = request.form.get('physicalActivity', '')

        error = validate_inputs(
            hours, bedtime, stress, activity
        )

        if error:
            return render_template(
                'index.html',
                error=error,
                form_data=request.form,
                result=None
            ), 400

        if model is None:
            return render_template(
                'index.html',
                error='The prediction model is not available. '
                      'Please try again later.',
                form_data=request.form,
                result=None
            ), 503

        hours = float(hours)

        quality, confidence, _ = predict_sleep_quality(
            hours, bedtime, activity
        )

        if PUBLIC_MODE:
            # Show the prediction without storing visitor data
            result = SimpleNamespace(
                sleeping_hours=hours,
                bedtime=bedtime,
                stress_level=stress,
                physical_activity=activity,
                sleep_quality=quality,
                score=round(confidence * 100)
            )
            return render_template(
                'index.html',
                error=None,
                form_data={},
                result=result
            )

        new_record = SleepRecord(
            sleeping_hours=hours,
            bedtime=bedtime,
            stress_level=stress,
            physical_activity=activity,
            sleep_quality=quality,
            score=round(confidence * 100),
            prediction_method='ml'
        )

        db.session.add(new_record)
        db.session.commit()

        return redirect(
            url_for('home', saved=new_record.id)
        )

    saved_id = request.args.get('saved', type=int)

    result = (
        db.session.get(SleepRecord, saved_id)
        if saved_id is not None and not PUBLIC_MODE else None
    )

    return render_template(
        'index.html',
        error=None,
        form_data={},
        result=result
    )


# About Page
@app.route('/about')
def about():
    return render_template('about.html')


# Records Page
@app.route('/records')
def records():

    if PUBLIC_MODE:
        return render_template('records.html', records=[])

    all_records = SleepRecord.query.order_by(
        SleepRecord.id.desc()
    ).all()

    return render_template(
        'records.html',
        records=all_records
    )


# Prediction API (JSON)
@app.route('/predict', methods=['POST'])
def predict_api():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            'error': 'Request body must be a JSON object.',
            'required_fields': REQUIRED_API_FIELDS
        }), 400

    missing = [f for f in REQUIRED_API_FIELDS if f not in data]

    if missing:
        return jsonify({
            'error': 'Missing required field(s): ' + ', '.join(missing),
            'required_fields': REQUIRED_API_FIELDS
        }), 400

    hours = data['sleepingHours']

    if isinstance(hours, bool) or not isinstance(hours, (int, float, str)):
        return jsonify({
            'error': 'Please enter a valid number of sleep hours.',
            'field': 'sleepingHours'
        }), 400

    hours = str(hours).strip()
    bedtime = data['bedtime']
    stress = data['stressLevel']
    activity = data['physicalActivity']

    if not all(isinstance(v, str) for v in (bedtime, stress, activity)):
        return jsonify({
            'error': 'bedtime, stressLevel and physicalActivity '
                     'must be strings.'
        }), 400

    error = validate_inputs(hours, bedtime, stress, activity)

    if error:
        return jsonify({'error': error}), 400

    if model is None:
        return jsonify({
            'error': 'Model is not loaded.',
            'detail': model_error
        }), 503

    quality, confidence, probabilities = predict_sleep_quality(
        float(hours), bedtime, activity
    )

    return jsonify({
        'prediction': quality,
        'confidence': confidence,
        'probabilities': probabilities,
        'model': type(model.named_steps['model']).__name__,
        'features_used': FEATURE_COLUMNS,
        'input': {
            'sleepingHours': float(hours),
            'bedtime': bedtime,
            'stressLevel': stress,
            'physicalActivity': activity
        },
        'note': 'stressLevel is validated but not used by the model '
                '(the training dataset has no stress variable).'
    }), 200


# Service status
@app.route('/health', methods=['GET'])
def health():

    status = {
        'status': 'ok' if model is not None else 'error',
        'model_loaded': model is not None
    }

    if model is not None:
        status['model'] = type(model.named_steps['model']).__name__
        status['features'] = FEATURE_COLUMNS
    else:
        status['model_error'] = model_error

    return jsonify(status), 200 if model is not None else 503


# Create Database Tables
with app.app_context():
    db.create_all()

    # Add the new column to databases created by Homework 1
    columns = [c['name'] for c in inspect(db.engine).get_columns('sleep_record')]

    if 'prediction_method' not in columns:
        db.session.execute(text(
            "ALTER TABLE sleep_record ADD COLUMN prediction_method "
            "VARCHAR(20) NOT NULL DEFAULT 'rule-based'"
        ))
        db.session.commit()


if __name__ == '__main__':
    app.run(debug=True)
