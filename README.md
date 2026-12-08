# VJ Assist AI - Smart Support Ticket Classifier

A FastAPI-based support ticket classification system that uses machine learning to triage customer support tickets. Trains a Multinomial Naive Bayes classifier with TF-IDF vectorization and exposes prediction endpoints.

## Project Overview

VJ Assist AI processes customer support tickets and automatically classifies them into broad categories: **Account**, **Billing**, **General**, or **Technical**. The system uses a machine learning pipeline consisting of text preprocessing, TF-IDF vectorization, and a Multinomial Naive Bayes classifier.

The API includes confidence-aware predictions with a default threshold of **0.60**: predictions with confidence below 0.60 flag the ticket for **manual review**, while high-confidence predictions are served automatically.

### Key Features

- **ML Pipeline**: TF-IDF vectorization + Multinomial Naive Bayes (or Logistic Regression)
- **Confidence-aware predictions**: `manual_review` flag when confidence < 0.60
- **Experiment tracking**: Compare multiple training runs side-by-side
- **Explainable AI**: SHAP/LIME feature importance for predictions
- **Feedback loop**: Users can submit feedback to improve the model
- **Error analysis**: Confusion matrix, per-category metrics, uncertainty detection

## Evaluation Metrics and Confusion Matrix

Current model performance (30 test tickets, 4 classes):

| Metric | Value |
|---|---|
| **Accuracy** | 0.167 |
| **Macro F1-score** | 0.10 |
| **Macro Precision** | 0.083 |
| **Macro Recall** | 0.125 |

### Confusion Matrix (rows = true, cols = predicted)

| | Account | Billing | General | Technical |
|---|---|---|---|---|
| **Account** | 0 | 0 | 0 | 1 |
| **Billing** | 0 | 0 | 1 | 0 |
| **General** | 1 | 0 | 0 | 1 |
| **Technical** | 0 | 0 | 1 | 1 |

### Per-Category F1-scores

| Category | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Account | 0.0 | 0.0 | 0.0 | 1 |
| Billing | 0.0 | 0.0 | 0.0 | 1 |
| General | 0.0 | 0.0 | 0.0 | 2 |
| Technical | 0.333 | 0.5 | 0.4 | 2 |

## Model Architecture

- **Vectorization**: TF-IDF with n-grams (1,2), max 1000 features
- **Classifier**: Multinomial Naive Bayes (alpha=0.1) or Logistic Regression
- **Categories**: Account, Billing, General, Technical (mapped from 10 fine-grained labels)
- **Confidence threshold**: 0.60 (default) — predictions below this threshold trigger `manual_review=True`

## Model Training Instructions

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train the model (Naive Bayes)
python train_model.py

# Train with Logistic Regression
python train_model.py --classifier lr

# After training, start the API server
uvicorn app.main:app --reload
```

### Training script options

| Option | Description |
|---|---|
| `--classifier nb` | Use Multinomial Naive Bayes (default) |
| `--classifier lr` | Use Logistic Regression |

The training script:
1. Reads `data/raw_tickets.csv`
2. Preprocesses text (cleaning, subject+description combination)
3. Trains TF-IDF vectorizer (max 1000 features, n-gram range (1,2))
4. Trains classifier and evaluates
5. Saves artifacts to `artifacts/`:
   - `trained_model.pkl`
   - `vectorizer.pkl`
   - `classes.json`

## Experiment Tracking and Run Comparison

The system tracks training runs in `reports/experiments.json`. Each run records:

- `run_id`: Unique identifier (timestamp-based)
- `algorithm`: NB or LR
- `preprocessing_summary`: TF-IDF configuration
- `threshold`: Confidence threshold used
- `dataset_size`: Number of tickets
- `metrics`: accuracy, macro_f1, macro_precision, macro_recall

### Compare Runs

Use `compare_runs.py` to compare two or more experiment runs:

```bash
python compare_runs.py
```

The comparison outputs:
- Valid experiments count
- Metrics summary per run
- Sorting by macro_f1 descending
- Displayable comparison text

### Current Experiments (reports/experiments.json)

3 runs tracked:

| run_id | algorithm | accuracy | macro_f1 |
|---|---|---|---|
| run_20261208_165118 | NB_NB | 0.167 | 0.10 |
| run_20261208_165243 | NB_NB | 0.167 | 0.10 |
| run_20261208_170306 | NB_NB | 0.167 | 0.10 |

### Confusion Matrix (reports/confusion_matrix.json)

See the full confusion matrix and per-class metrics in `reports/metrics_latest.json`.

## Confidence Threshold and Manual Review

The prediction API uses a **default confidence threshold of 0.60**:

- **Confidence >= 0.60**: `manual_review=False` — prediction accepted automatically
- **Confidence < 0.60**: `manual_review=True` — prediction flagged for human review

### How it works

1. Model predicts category and calculates confidence (max probability across all classes)
2. If `confidence < 0.60`, the `manual_review` flag is set to `True`
3. The `/predict` response includes `manual_review` in the JSON output
4. Frontend/UI can use this flag to route uncertain predictions for human review

### Examples

| Input Text | Confidence | manual_review |
|---|---|---|
| "Cannot login to my account after password reset" | 0.97 | False |
| "some issue with the system" | 0.46 | True |
| Empty/whitespace input | 400 error | N/A |

## API Endpoints

### POST /predict

Classify a support ticket and return predicted category with confidence.

**Request:**
```json
{
  "text": "Cannot login to my account after password reset"
}
```

**Response:**
```json
{
  "success": true,
  "predicted_category": "Account",
  "confidence": 0.968,
  "probabilities": {
    "Account": 0.968,
    "Billing": 0.009,
    "General": 0.015,
    "Technical": 0.007
  },
  "input_text": "Cannot login to my account after password reset",
  "manual_review": false
}
```

### Fields returned

| Field | Type | Description |
|---|---|---|
| `success` | bool | Whether the prediction was successful |
| `predicted_category` | str | The predicted ticket category (Account, Billing, General, Technical) |
| `confidence` | float | Prediction confidence score (0.0 to 1.0) |
| `probabilities` | dict | Class-wise probability distribution |
| `input_text` | str | The ticket text that was classified |
| `manual_review` | bool | **True** if confidence < 0.60, **False** otherwise |

### POST /predict/explain

Get SHAP/LIME explanation for a prediction.

### GET /health

Service health check, returns model status and ticket count.

### GET /model/info

Get detailed model metadata (artifact paths, class counts, vocabulary size).

### GET /tickets

Return all support tickets as JSON.

### GET /model/info

Return model metadata.

## API with predicted_label and predicted_category

The API response includes both `predicted_label` and `predicted_category` fields for flexibility. `predicted_category` is the primary field name used throughout the codebase (preserving backward compatibility), while `predicted_label` is provided as an alias with the same value.

**Response example:**
```json
{
  "success": true,
  "predicted_category": "Account",
  "predicted_label": "Account",
  "confidence": 0.968,
  "probabilities": {
    "Account": 0.968,
    "Billing": 0.009,
    "General": 0.015,
    "Technical": 0.007
  },
  "input_text": "Cannot login to my account after password reset",
  "manual_review": false
}
```

Both fields contain the same category string value. `predicted_category` is the canonical field name; `predicted_label` is provided as an additional alias.

## Test Execution Instructions

```bash
# Run all API tests
pytest tests/test_api.py -v

# Run prediction test script
python test_predict.py

# Run compare_runs tests
pytest tests/test_compare_runs.py -v

# Run all tests
pytest -v
```

### Test Results (current)

**31/31 tests passed** ✅

- `tests/test_api.py`: 20 tests (health, tickets, model info, predict endpoint)
- `tests/test_compare_runs.py`: 14 tests (experiment comparison, valid/invalid records, display)
- `test_predict.py`: Custom confidence threshold and model tests

## Project Structure

```
.
├── app/main.py           # FastAPI application with all endpoints
├── model/
│   ├── predict.py        # Core prediction logic + confidence threshold
│   ├── explainable_predict.py  # SHAP/LIME explanations
│   ├── error_analysis.py # Model evaluation (confusion matrix, metrics)
│   └── feedback.py       # User feedback collection (SQLite)
├── artifacts/            # Generated model files
│   ├── trained_model.pkl
│   ├── vectorizer.pkl
│   └── classes.json
├── data/
│   ├── raw_tickets.csv
│   └── processed_tickets.csv
├── reports/              # Experiment tracking and metrics
│   ├── experiments.json
│   ├── confusion_matrix.json
│   └── metrics_latest.json
├── tests/
│   ├── test_api.py       # API tests (20 tests)
│   └── test_compare_runs.py  # Experiment comparison (14 tests)
├── train_model.py        # ML training pipeline
├── test_predict.py       # Prediction module tests + confidence threshold
├── compare_runs.py       # Experiment comparison utility
├── requirements.txt      # Python dependencies
├── sample_requests.json  # Sample payloads for testing
└── README.md             # This file
```

## Dependencies

- fastapi
- uvicorn
- pandas
- scikit-learn
- pydantic
- numpy
- httpx (for testing)
- pytest (for testing)

## Sample Requests

```json
# Predict endpoint
{
  "text": "Cannot login to my account after password reset"
}
```

```json
# Feedback submission
{
  "ticket_text": "Cannot login to my account after password reset",
  "predicted_category": "Account",
  "confidence": 0.97,
  "is_correct": true,
  "notes": "Prediction was correct"
}
```

## License

Proprietary — VJ Assist AI Team