# SleepWell – Sleep Quality Prediction (DS432 Homework 2)

SleepWell is a Flask web application, built by DS432 Group 1 (Web Development for Data Science, Taibah University). Users enter their sleep habits, a trained scikit-learn model predicts a sleep quality category (Good / Fair / Poor), and each valid entry is saved in a local SQLite database.

**Public deployment (Render):** https://sleepwell-ds432.onrender.com

- Health check: https://sleepwell-ds432.onrender.com/health
- Prediction API: `POST https://sleepwell-ds432.onrender.com/predict`

> The free Render service sleeps when it is idle, so the first request after a pause can take up to about a minute.

## Team

DS432 Group 1. Member names, university IDs and contributions are deliberately **not** published in this public repository. They are included in the private submission package.


## What the application does

| Route | Method | Purpose |
|---|---|---|
| `/` | GET, POST | Home page with the existing form. POST validates the input on the server, runs the ML model, saves the record (local version) and shows the prediction. |
| `/about` | GET | About page |
| `/records` | GET | Lists the saved records with a SQLAlchemy query (local version) |
| `/predict` | POST | JSON prediction API |
| `/health` | GET | Service status, including whether the model loaded |

Storage uses Flask-SQLAlchemy with SQLite (`sqlite:///sleep.db`, kept in `instance/sleep.db`). Records saved in Homework 1 are kept and labelled "rule-based". New records are labelled "ML model". For ML records, the score column holds the model's confidence in percent.

**Public demo privacy.** On Render the variable `SLEEPWELL_PUBLIC_MODE=1` is set. In this mode predictions are shown but **not saved**, and the Records page **does not list database records**. The project brief requires SQLite persistence only locally, not in the cloud. The repository contains no database file (`instance/` is git-ignored) and no personal information about group members.

## Dataset

- **Name:** Sleep Efficiency Dataset
- **Publisher:** Kaggle user "Equilibriumm", https://www.kaggle.com/datasets/equilibriumm/sleep-efficiency
- **File:** `data/Sleep_Efficiency.csv` (452 rows, 15 columns, 41,366 bytes, SHA-256 `1e2a1c44f992c49b18b31fc53e268601f1a8c940a270282e0e11d7739cc92793`). Each row is one test subject: age, gender, bedtime, wake-up time, sleep duration, sleep efficiency, sleep-stage percentages, awakenings, caffeine, alcohol, smoking status and exercise frequency.
- **How the file was obtained:** Kaggle could not be reached directly from the build environment. The CSV was therefore downloaded from four independent public GitHub repositories that redistribute it, and all four copies were byte-for-byte identical. The row/column counts and file size match the Kaggle listing (41.37 kB).
- **Licence:** Kaggle lists no explicit licence. The file is used here for an educational, non-commercial course project, and the rights stay with the original authors.

### Dataset limitations (please read)

- **Unclear provenance.** The Kaggle page does not document who collected the data, where, or how. Results should not be taken as findings about any real population.
- **Small sample.** There are 452 subjects, and 446 have no missing values in the columns we use.
- **Different variable meanings.** "Exercise frequency" in the dataset counts exercise sessions per week (0–5). We map it onto the form's "days per week" buckets (0, 1-2, 3-4, 5-7). The dataset has no 6–7 values, so the "5-7" bucket is learned from "5" only.
- **Limited bedtime range.** Bedtimes in the data fall between 21:00 and 02:30. Predictions for bedtimes far outside that range are extrapolations.
- **No stress variable.** See the next section.
- **Not a medical tool.** Predictions are for education only and are not a medical assessment.

## Model

| Item | Value |
|---|---|
| Task | 3-class classification |
| Prediction target | `sleep_quality`, derived from measured *Sleep efficiency*: **Good** ≥ 0.85, **Fair** 0.75 to < 0.85, **Poor** < 0.75. The 85% cut-off is the commonly used "normal" sleep efficiency; the 75% split between Fair and Poor is a project choice. |
| Input features | `sleep_hours` (Daily Sleep Hours), `bedtime_hours` (Bedtime converted to hours after 12:00 noon, e.g. 22:00 → 10, 01:30 → 13.5), `activity_per_week` (Physical Activity per Week bucket, one-hot encoded) |
| Algorithm | `RandomForestClassifier` (300 trees, `min_samples_leaf=5`, `random_state=42`), inside a scikit-learn `Pipeline` with `StandardScaler` + `OneHotEncoder` |
| Artifact | `model/sleep_model.joblib`: the whole pipeline, so preprocessing and model are saved together |
| Training script | `train_model.py`. Metrics are written to `model/metrics.json` |
| Shared preprocessing | `ml_features.py`, used by both `train_model.py` and `app.py`, so training and inference prepare features identically |

### Stress Level is collected and stored, but not used by the model

The form still asks for Stress Level. It is validated on the server and saved with each record in SQLite, and the API requires it as well. **It is not a model feature**, because the Sleep Efficiency Dataset has no stress variable. Inventing a relationship between stress and the target would not be valid. The website and the `/predict` response both say this.

### Evaluation method

1. The 446 usable rows are split **once** into training and test sets: 80/20, **stratified** by class, `random_state=42` (356 training rows, 90 test rows).
2. **Model selection uses the training set only.** Logistic Regression and Random Forest are compared with 5-fold stratified cross-validation, scored by macro-F1. Scaling and one-hot encoding sit **inside the Pipeline**, so in each fold they are fitted on that fold's training data only.
3. The selected model is refitted on the full training set and evaluated **once** on the held-out test set.
4. A majority-class baseline is reported for comparison.

### Actual results (unchanged, not tuned on the test set)

| Metric | Value |
|---|---|
| CV macro-F1 on training set: Logistic Regression | 0.3444 |
| CV macro-F1 on training set: Random Forest (selected) | 0.3964 |
| **Test accuracy** | **0.4778 (47.8%)** |
| Test macro-F1 | 0.3801 |
| Majority-class baseline accuracy | 0.4444 (44.4%) |

Per-class results on the test set (90 rows):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Good | 0.51 | 0.82 | 0.63 | 40 |
| Fair | 0.27 | 0.15 | 0.19 | 20 |
| Poor | 0.50 | 0.23 | 0.32 | 30 |

Confusion matrix (rows = true class, columns = predicted class; order Good, Fair, Poor): `[[33, 3, 4], [14, 3, 3], [18, 5, 7]]`

**Interpretation.** The model is only slightly better than always predicting "Good". It does well at recognising Good sleep, but rarely predicts Fair or Poor correctly. Sleep hours, bedtime and exercise frequency on their own carry little information about sleep efficiency in this dataset. Other columns, such as awakenings, alcohol and smoking, are more predictive, but they are not on the SleepWell form. **These are the real results, and they were not adjusted to look better.**

### Methodology and leakage checks (`verify_methodology.py`, report in `model/methodology_report.json`)

| Check | Result |
|---|---|
| Target or other sleep-outcome columns (efficiency, sleep stages, awakenings, wake-up time) used as features | none |
| Preprocessing fitted inside the Pipeline (no fitting on test data) | yes |
| Subject IDs unique; IDs shared between train and test | unique; 0 shared |
| Exact duplicate rows in the file (ignoring ID) | 0 |
| Test rows whose (coarse) feature values also occur in training | 78 of 90. These are different subjects with the same rounded inputs (bedtimes on a 30-minute grid, durations in half hours, 4 activity buckets), so this is not leakage. |
| Repeated 80/20 split, 30 seeds: accuracy | mean 48.2% ± 3.4% (min 40.0%, max 54.4%); baseline mean 44.4%; model beats baseline on 24/30 splits |
| Permutation test (training CV, 100 label shuffles) | macro-F1 0.3964 vs 0.2988 with shuffled labels, p = 0.0198 |

Disclosure: before writing `train_model.py`, a short exploration on the full dataset compared a few label thresholds and algorithms. The thresholds used were **not** the best-scoring option in that exploration, so the choice did not inflate the reported result. The final model selection in `train_model.py` uses training data only.

## Run locally (Windows)

```bat
cd SleepWell
py -3.13 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py          REM trains and saves model\sleep_model.joblib
python verify_methodology.py   REM optional: methodology checks
python app.py                  REM http://127.0.0.1:5000
```

On macOS or Linux, use `python3 -m venv venv` and `source venv/bin/activate`.

## API examples

PowerShell:

```powershell
# Health
Invoke-RestMethod http://127.0.0.1:5000/health

# Valid prediction (HTTP 200)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/predict -ContentType 'application/json' `
  -Body '{"sleepingHours": 8, "bedtime": "22:30", "stressLevel": "low", "physicalActivity": "3-4"}'

# Invalid request (HTTP 400)
curl.exe -i -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" `
  -d "{\"sleepingHours\": 30, \"bedtime\": \"22:30\", \"stressLevel\": \"low\", \"physicalActivity\": \"3-4\"}"
```

curl (macOS/Linux, or Git Bash):

```bash
curl https://sleepwell-ds432.onrender.com/health
curl -X POST https://sleepwell-ds432.onrender.com/predict -H "Content-Type: application/json" \
  -d '{"sleepingHours": 8, "bedtime": "22:30", "stressLevel": "low", "physicalActivity": "3-4"}'
```

Request fields: `sleepingHours` (number, 0.1–24), `bedtime` (`"HH:MM"`, 24-hour), `stressLevel` (`"low"`, `"moderate"` or `"high"`), `physicalActivity` (`"0"`, `"1-2"`, `"3-4"` or `"5-7"`).

Example valid response:

```json
{
  "prediction": "Good",
  "confidence": 0.5936,
  "probabilities": {
    "Fair": 0.2768,
    "Good": 0.5936,
    "Poor": 0.1296
  },
  "model": "RandomForestClassifier",
  "features_used": [
    "sleep_hours",
    "bedtime_hours",
    "activity_per_week"
  ],
  "input": {
    "sleepingHours": 8.0,
    "bedtime": "22:30",
    "stressLevel": "low",
    "physicalActivity": "3-4"
  },
  "note": "stressLevel is validated but not used by the model (the training dataset has no stress variable)."
}
```

A request that is not JSON, is missing a field, or has an out-of-range value returns **HTTP 400** with a JSON `error` message. If the model failed to load, `/health` returns **HTTP 503** with `"model_loaded": false`.

## Deployment (Render)

- `render.yaml` defines a free Python web service. The build command is `pip install -r requirements.txt`, and the start command is `gunicorn app:app --workers 1 --bind 0.0.0.0:$PORT`. The health check path is `/health`, and `SLEEPWELL_PUBLIC_MODE=1` is set.
- `.python-version` pins Python 3.13, the version used to train the model locally. `requirements.txt` pins exact package versions, so the saved model loads with the same scikit-learn version it was trained with.
- The trained model (`model/sleep_model.joblib`) is committed and deployed with the code. Render does not retrain it.

## Project structure

```
SleepWell/
├── app.py                  Flask app: routes, validation, SQLite, ML inference, API
├── ml_features.py          shared feature preparation (training + inference)
├── train_model.py          trains and evaluates the model, saves the artifact
├── verify_methodology.py   leakage / stability / permutation checks
├── data/Sleep_Efficiency.csv
├── model/                  sleep_model.joblib, metrics.json, methodology_report.json
├── templates/              index.html, about.html, records.html
├── static/                 style.css, app.js, images/sleep.png
├── requirements.txt
├── render.yaml
└── .python-version
```
