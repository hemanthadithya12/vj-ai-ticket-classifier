# VJ Assist AI - Smart Support Ticket Classifier

A FastAPI-based support ticket classification system for triaging customer support tickets using Machine Learning.

## Features

- **Day 1**: Core API with ticket management endpoints.
- **Day 2**: Data preprocessing pipeline with text cleaning and feature engineering.
- **Day 3**: Baseline Machine Learning training and prediction.
  - TF-IDF text vectorization.
  - Multinomial Naive Bayes classification.
  - `POST /predict` endpoint for real-time ticket categorization.
  - Modular structure for training and inference.

## Setup

1. Create and activate virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Machine Learning Pipeline

### 1. Train the Model
Run the training script to process the data, train the baseline classifier, and save artifacts:
```bash
python train_model.py
```
This will create model artifacts in the `artifacts/` directory:
- `trained_model.pkl`: The serialized Naive Bayes model.
- `vectorizer.pkl`: The fitted TF-IDF vectorizer.
- `classes.json`: The list of predictable categories.

### 2. Start the API Server
```bash
uvicorn app.main:app --reload
```

### 3. Test Predictions
You can test the prediction endpoint using the provided test script:
```bash
python test_predict.py
```

Or using `curl`:
```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Cannot login to my account after password reset"}'
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service status, total tickets, and model status |
| `/predict` | POST | Classify a new support ticket category |
| `/tickets` | GET | Returns all support tickets as JSON array |
| `/tickets/{id}` | GET | Returns a single ticket by ID |
| `/model/info` | GET | Metadata about the trained model |

## Dataset

The model is trained on `data/processed_tickets.csv`, which contains 30 support tickets with categories like:
- account access
- crash
- data import
- payment
- scanner
- checkout
- report
- authentication
- ...and more.

## Project Structure

```
.
├── app/
│   └── main.py           # FastAPI application with /predict
├── artifacts/            # Trained model artifacts (generated)
│   ├── trained_model.pkl
│   ├── vectorizer.pkl
│   └── classes.json
├── data/
│   ├── raw_tickets.csv   # Raw ticket data
│   └── processed_tickets.csv # Cleaned data for training
├── model/
│   └── predict.py        # Prediction logic module
├── tests/
│   └── test_api.py       # Basic API tests
├── requirements.txt      # Python dependencies
├── train_model.py        # ML training pipeline script
├── test_predict.py       # Prediction test script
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