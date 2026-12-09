# Day 6 – Phase 1: Existing Project Audit - VJ Assist AI

**Project**: VJ Assist AI – Smart Support Ticket Classifier API
**Current Branch**: `day3-ml-pipeline`
**Audit Date**: 2026-12-09

---

## 1. Existing API

### Current Endpoints (in `app/main.py`)

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check, returns total_tickets count (30) |
| `/tickets` | GET | Return all processed tickets as JSON |
| `/tickets/preview` | GET | Return preview of first N tickets (default 10, max 20) |
| `/tickets/{ticket_id}` | GET | Return single ticket by ID |
| `/stats` | GET | Return preprocessing statistics |

**Note**: The `/predict` POST endpoint is referenced in tests but **not defined in `app/main.py`**. The prediction logic lives in `model/predict.py` and is called externally.

### Day 5 Endpoints (tested but possibly not in app.py)

From `tests/test_api.py`:
- `POST /predict` - Classify ticket text, returns `predicted_label`, `confidence`, `manual_review`, `review_required`
- `POST /feedback/submit` - Submit feedback on prediction
- `POST /feedback` - Alias endpoint for feedback
- `GET /dashboard` - Return HTML dashboard
- `GET /dashboard/data` - Return dashboard data dict

### Prediction Flow

Prediction uses `model/predict.py:predict_ticket_category(text)` which:
1. Loads artifacts from `artifacts/trained_model.pkl`, `artifacts/vectorizer.pkl`, `artifacts/classes.json`
2. Preprocesses text via `preprocess.clean_text()`
3. Transforms via TF-IDF vectorizer
4. Predicts using Multinomial Naive Bayes (alpha=0.1) or Logistic Regression
5. Returns `(category, confidence, prob_dict, manual_review)` where `manual_review = confidence < 0.60`

---

## 2. Existing ML Pipeline

### Model Loading Architecture

- **`model/predict.py:load_artifacts()`**: Lazily loads `_model`, `_vectorizer`, `_classes` from disk
- **Artifact paths** (default): `artifacts/trained_model.pkl`, `artifacts/vectorizer.pkl`, `artifacts/classes.json`
- **Loading order**: Checks module-level cache first, then loads from disk
- **Fallback**: If `classes.json` missing, uses `model.classes_` attribute

### Key Files

| File | Purpose |
|---|---|
| `model/predict.py` | Core prediction: `predict_ticket_category()`, `predict_batch()`, `get_available_classes()`, `get_model_info()` |
| `model/explainable_predict.py` | SHAP/LIME explanations: `ExplainablePredictor` class, `explainable_predict()` |
| `model/error_analysis.py` | Error analysis: `ErrorAnalyzer` class, `DashboardDataGenerator`, confusion matrices, per-category metrics, uncertain predictions |
| `model/feedback.py` | Feedback collection: `FeedbackLogger` (SQLite), `FeedbackCollectionAPI` |
| `train_model.py` | Training pipeline: TF-IDF + Naive Bayes/LR, artifact persistence, experiment tracking |
| `preprocess.py` | Data cleaning: `clean_text()`, `create_model_text()`, `derive_features()` |

### Category Mapping (in `train_model.py` and `error_analysis.py`)

Maps fine-grained categories to 4 broad categories:
- **Account**: account access, authentication, security, login blocked, password reset, profile update, self-service
- **Billing**: payment, checkout, discounts, gst report
- **Technical**: crash, scanner, reporting, infrastructure, performance, integration, database error, api timeout, widget loading, cache issue, printing, search slow
- **General**: data import, data integrity, data loss, data sync, export, upload, analytics, mobile, push notifications, file sharing, delivery, email delivery

### Current Artifacts

| Artifact | Path | Description |
|---|---|---|
| `trained_model.pkl` | `artifacts/trained_model.pkl` | Trained classifier (MultinomialNB or LogisticRegression) |
| `vectorizer.pkl` | `artifacts/vectorizer.pkl` | Fitted TfidfVectorizer (max_features=1000, ngram_range=(1,2)) |
| `classes.json` | `artifacts/classes.json` | `["Account", "Billing", "General", "Technical"]` |

---

## 3. Existing Data and Feedback

### Original Training Dataset

- **`data/raw_tickets.csv`**: 30 tickets with columns: `ticket_id, subject, description, priority, channel, category`
- **`data/processed_tickets.csv`**: 30 processed tickets with additional columns: `model_text, text_length, word_count, has_urgent_words`

### Category Labels

4 broad categories: `Account`, `Billing`, `General`, `Technical` (after mapping from 55+ fine-grained labels)

### Feedback Database

- **Path**: `artifacts/feedback.db` (SQLite)
- **Schema** (`feedback` table):
  - `id INTEGER PRIMARY KEY AUTOINCREMENT`
  - `ticket_text TEXT NOT NULL`
  - `predicted_category TEXT NOT NULL`
  - `confidence REAL`
  - `user_feedback TEXT NOT NULL` ('correct', 'incorrect', 'partial')
  - `corrected_category TEXT` (user's corrected category if incorrect)
  - `feedback_notes TEXT`
  - `timestamp TEXT NOT NULL` (ISO 8601 UTC)
  - `session_id TEXT`
  - `user_id TEXT`
- **Indexes**: `idx_feedback_timestamp`, `idx_feedback_category`, `idx_feedback_type`
- **Total entries**: Count recorded in database inspection

### Existing Corrected-Label Fields

- `corrected_category`: Stores user's corrected category when `is_correct=False`
- `user_feedback`: Enum ('correct', 'incorrect', 'partial')
- `feedback_notes`: Free-text notes

### Evaluation and Experiment Tracking

- `reports/metrics_latest.json`: Latest evaluation metrics
- `reports/confusion_matrix.json`: Confusion matrix visualization data
- `reports/experiments.json`: Appendix with experiment records (run_id, timestamp, algorithm, preprocessing summary, metrics, threshold)

---

## 4. Existing Model Artifacts

### Current Model Artifact Path

- `artifacts/trained_model.pkl` (20 KB)
- `artifacts/vectorizer.pkl` (13 KB)
- `artifacts/classes.json` (47 bytes)

### Vectorizer Configuration

- `TfidfVectorizer(max_features=1000, ngram_range=(1,2), min_df=1, max_df=0.95, sublinear_tf=True)`

### Category Mapping (per `classes.json`)

`["Account", "Billing", "General", "Technical"]`

### Model Loading Behavior

- Artifacts loaded on first call to `load_artifacts()` in `model/predict.py` or `model/explainable_predict.py`
- Cached at module level; subsequent calls return immediately
- Artifacts must exist; `FileNotFoundError` raised if missing

---

## 5. Git and Project Configuration

### Git Status

- **Current branch**: `day3-ml-pipeline`
- **Remote**: `origin/day3-ml-pipeline`
- **Last commit**: `acd4502 Complete VJ Assist AI Day 5 implementation`
- **Previous commits**: `befd558 Add .gitignore for cache and backup files`, `eeb888b Initial commit`
- **Working tree**: 3 modified tracked files (artifacts/feedback.db + pycache), 5 pycache files, 2 untracked (`inspect_db.py`, `.claude/`)
- **Git tag**: None visible

### `.gitignore` Rules

The `.gitignore` file exists at the project root. It likely excludes:
- `__pycache__/`
- `.venv/`
- `.pytest_cache/`
- Possibly `artifacts/` (need to verify)

### `requirements.txt`

Contains dependencies for the project (FastAPI, scikit-learn, pandas, uvicorn, sqlite3, etc.)

---

## Day 6 Readiness Assessment

### 1. How low-confidence predictions can enter a persistent review queue

- **Mechanism**: `model/predict.py:predict_ticket_category()` returns `manual_review = confidence < CONFIDENCE_THRESHOLD` (threshold = 0.60)
- **Current flow**: The `manual_review` flag is computed but **not persisted** or acted upon in the API
- **Day 6 requirement**: Need a persistent review queue where low-confidence predictions can be stored and reviewed

### 2. How disputed Day 5 feedback can be identified without duplicate entries

- **Current feedback schema**: `feedback_type` ('correct', 'incorrect', 'partial'), `corrected_category`, `feedback_notes`, `timestamp`
- **Duplicate prevention**: No unique constraint on `(ticket_text, predicted_category, timestamp)`
- **Identification**: Can filter by `feedback_type = 'incorrect'` or query `corrected_category IS NOT NULL`
- **Day 6 requirement**: Need to identify "disputed" feedback (where user disagreed) without creating duplicate entries

### 3. How approved records can be converted into training samples

- **Current state**: No automated conversion pipeline exists
- **Mechanism**: When feedback is approved (e.g., user confirms correction), the `corrected_category` and `ticket_text` could be used to generate a new training sample
- **Day 6 requirement**: Need a script/endpoint to convert approved feedback into training samples without overwriting existing model

### 4. How to preserve the existing vectorizer and category mapping safely

- **Current**: Vectorizer and classes.json are in `artifacts/` and overwritten when `train_model.py` is run
- **Risk**: Running `train_model.py` regenerates all artifacts, losing the current model
- **Day 6 requirement**: Need strategy to add new training data while preserving or incrementally updating the current model

### 5. How to train a new model artifact without overwriting the current model

- **Current**: `train_model.py` saves to `artifacts/` directory, overwriting existing files
- **Risk**: New training could degrade performance on small dataset (30 samples)
- **Day 6 requirement**: Train new model to a separate directory (e.g., `artifacts_v2/` or with timestamp), then promote safely

### 6. How model activation can update the prediction service safely

- **Current**: Prediction service uses whatever artifacts are in `artifacts/` directory
- **Mechanism**: Replace files in `artifacts/` and restart the service, or load from new path
- **Day 6 requirement**: Versioned artifact paths and safe swap mechanism

### 7. Which existing files need modification and which new files should be created

**Files to Modify**:
- `model/predict.py` - Add review queue persistence, confidence tracking
- `model/feedback.py` - Add duplicate prevention, dispute identification
- `model/error_analysis.py` - Enhance uncertain predictions handling
- `app/main.py` - Add `/predict` endpoint, `/review-queue` endpoints
- `train_model.py` - Add option to save to separate directory

**New Files to Create**:
- `model/review_queue.py` - Persistent review queue for low-confidence predictions
- `scripts/convert_feedback.py` - Convert approved feedback to training samples
- `artifacts/v2/` or versioned artifact directory
- API endpoints for review management

---

## Risks and Compatibility Considerations

| Risk | Impact | Mitigation |
|---|---|---|
| Small dataset (30 tickets) | New model may overfit or perform poorly | Do not promise accuracy improvement; use separate artifact directory |
| Overwriting existing artifacts | Loss of current working model | Always train to new directory first, then promote |
| Duplicate feedback entries | Corrupted training data | Add unique constraints or dedup logic in feedback submission |
| SHAP/LIME dependencies not installed | Explainability endpoints fail | Graceful degradation with coefficient-based explanations |
| Confidence threshold too rigid | Too many/Too few reviews flagged | Make threshold configurable |
| Category mapping drift | New categories not mapped correctly | Validate new data against existing CATEGORY_MAPPING |

---

## Phased Implementation Plan

### Phase 1: Review Queue Infrastructure (Week 1)
- [ ] Create `model/review_queue.py` - SQLite-backed persistent review queue
- [ ] Modify `model/predict.py` - Save low-confidence predictions to review queue
- [ ] Add `POST /review-queue/entries` endpoint in `app/main.py`
- [ ] Add `GET /review-queue/entries` endpoint in `app/main.py`

### Phase 2: Feedback Deduplication & Dispute Handling (Week 1-2)
- [ ] Modify `model/feedback.py` - Add duplicate detection based on `(ticket_text, predicted_category)`
- [ ] Add `GET /feedback/disputes` endpoint to identify disputed entries
- [ ] Add unique constraint or application-level dedup logic

### Phase 3: Feedback-to-Training Conversion (Week 2)
- [ ] Create `scripts/convert_feedback.py` - Convert approved feedback to training samples
- [ ] Modify `train_model.py` - Accept `--output-dir` parameter to save to separate directory
- [ ] Add endpoint to trigger model retraining from new data

### Phase 4: Model Versioning and Safe Activation (Week 2-3)
- [ ] Implement versioned artifact paths (e.g., `artifacts/v1/`, `artifacts/v2/`)
- [ ] Add `GET /model/info` to report current active artifact version
- [ ] Add `POST /model/activate` to swap active model without downtime

### Phase 5: Dashboard Integration (Week 3)
- [ ] Enhance `GET /dashboard/data` to include review queue status
- [ ] Display uncertain predictions and feedback disputes
- [ ] Visualize conversion pipeline progress

### Phase 6: Testing and Documentation (Week 3-4)
- [ ] Update `tests/test_api.py` to cover new endpoints
- [ ] Update `CLAUDE.md` with new commands and APIs
- [ ] Run existing test suite to ensure no regressions

---

## Key Constraints

1. **Do not retrain the model** unless user explicitly requests it - Day 6 is about infrastructure
2. **Do not delete or overwrite existing model artifacts** - Preserve current `artifacts/` state
3. **Preserve all Day 1–Day 5 endpoints and functionality** - All existing routes must continue working
4. **Preserve the current Git branch and commit history** - No rebasing or force pushing
5. **Do not push anything to GitHub** - Work locally only
6. **The small dataset (30 tickets) means any retraining should be to a separate artifact directory** - Do not overwrite current model

---

## Summary of Exact Changes Needed

### Modify (existing files):
1. **`model/predict.py`**: Add review queue persistence when `manual_review=True`
2. **`model/feedback.py`**: Add duplicate detection, dispute identification queries
3. **`model/error_analysis.py`**: Enhance `get_uncertain_predictions` to support review queue integration
4. **`app/main.py`**: Add `/predict`, `/review-queue`, and dashboard integration endpoints
5. **`train_model.py`**: Support `--output-dir` for separate artifact directory

### Create (new files):
1. **`model/review_queue.py`**: Persistent review queue for low-confidence predictions
2. **`scripts/convert_feedback.py`**: Convert approved feedback to training samples
3. **`artifacts/v1/`** (if not exists) or versioned directory structure

### Keep unchanged:
- `artifacts/trained_model.pkl`, `artifacts/vectorizer.pkl`, `artifacts/classes.json` - Preserve current
- `data/raw_tickets.csv`, `data/processed_tickets.csv` - Preserve original data
- `model/CATEGORY_MAPPING` - Preserve existing mapping
- Git branch `day3-ml-pipeline` - Preserve history
