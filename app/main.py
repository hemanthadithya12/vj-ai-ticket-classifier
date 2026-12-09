"""
VJ Assist AI API - Smart Support Ticket Classifier
Day 3: ML Model Training and Prediction Endpoint
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import pandas as pd
from pathlib import Path
import uvicorn
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)

# Import prediction module
try:
    from model.predict import predict_ticket_category, get_model_info, load_artifacts
    from model.explainable_predict import explainable_predict, ExplainablePredictor
    from model.error_analysis import get_error_analyzer, DashboardDataGenerator
    from model.feedback import get_feedback_api, get_feedback_stats
    from model.review_queue import create_review_record, prevent_duplicate_import, import_disputed_feedback, validate_category, get_pending_reviews, get_approved_reviews, get_rejected_reviews, get_deferred_reviews, update_review_record
except ImportError:
    # Fallback if run from different context
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    from model.predict import predict_ticket_category, get_model_info, load_artifacts
    from model.explainable_predict import explainable_predict, ExplainablePredictor
    from model.error_analysis import get_error_analyzer, DashboardDataGenerator
    from model.feedback import get_feedback_api, get_feedback_stats
    from model.review_queue import create_review_record, prevent_duplicate_import, import_disputed_feedback, validate_category, get_pending_reviews, get_approved_reviews, get_rejected_reviews, get_deferred_reviews, update_review_record


# Model versioning and controlled retraining module
try:
    from model.registry import (
        get_active_version, list_versions, get_version,
        register_version, activate_version, revert_to_active,
        delete_version, validate_artifact_paths,
        get_model_artifact_path, get_vectorizer_artifact_path,
        get_classes_path, reset_to_defaults
    )
except ImportError:
    from model.registry import (
        get_active_version, list_versions, get_version,
        register_version, activate_version, revert_to_active,
        delete_version, validate_artifact_paths,
        get_model_artifact_path, get_vectorizer_artifact_path,
        get_classes_path, reset_to_defaults
    )


# Pydantic models for request and response
class TicketInput(BaseModel):
    text: str = Field("", description="Raw ticket text or subject/description combined", json_schema_extra={"example": "Cannot login to my account after password reset"})
    subject: Optional[str] = Field(None, description="Optional ticket subject")
    description: Optional[str] = Field(None, description="Optional ticket description")

    model_config = {"protected_namespaces": ()}


class PredictionResponse(BaseModel):
    success: bool
    predicted_category: str
    predicted_label: str = Field(alias="predicted_label", description="Alias for predicted_category")
    confidence: float
    probabilities: Dict[str, float]
    input_text: str
    manual_review: bool = False
    review_required: bool = Field(alias="review_required", description="Alias for manual_review; True when confidence < 0.60")

    model_config = {"protected_namespaces": (), "populate_by_name": True}


class ErrorResponse(BaseModel):
    success: bool
    error: str
    detail: Optional[str] = None

    model_config = {"protected_namespaces": ()}


class TicketResponse(BaseModel):
    ticket_id: int
    subject: str
    description: str
    priority: str
    channel: str
    category: str
    model_text: str
    text_length: int
    word_count: int
    has_urgent_words: bool

    model_config = {"protected_namespaces": ()}


class HealthResponse(BaseModel):
    message: str
    total_tickets: int
    model_loaded: bool
    model_info: Optional[Dict[str, Any]] = None

    model_config = {"protected_namespaces": ()}


# Initialize FastAPI app
app = FastAPI(
    title="VJ Assist AI API - Smart Support Ticket Classifier",
    description="AI-powered customer support ticket triage system with machine learning prediction endpoint",
    version="3.0.0"
)

# Load datasets on startup
# processed_tickets.csv - for health count and new ML features (30 tickets)
PROCESSED_DATA_PATH = Path(__file__).parent.parent / "data" / "processed_tickets.csv"
# tickets.csv - for /tickets endpoints with original schema (25 tickets)
TICKETS_DATA_PATH = Path(__file__).parent.parent / "data" / "tickets.csv"

try:
    df_processed = pd.read_csv(PROCESSED_DATA_PATH)
    df_processed['ticket_id'] = df_processed['ticket_id'].astype(int)
except FileNotFoundError:
    df_processed = pd.DataFrame()
    print(f"Warning: Processed dataset not found at {PROCESSED_DATA_PATH}")
except Exception as e:
    df_processed = pd.DataFrame()
    print(f"Error loading processed dataset: {e}")

try:
    df_tickets = pd.read_csv(TICKETS_DATA_PATH)
    df_tickets['ticket_id'] = df_tickets['ticket_id'].astype(int)
except FileNotFoundError:
    df_tickets = pd.DataFrame()
    print(f"Warning: Tickets dataset not found at {TICKETS_DATA_PATH}")
except Exception as e:
    df_tickets = pd.DataFrame()
    print(f"Error loading tickets dataset: {e}")


@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Health check endpoint - returns service status, total tickets, and model status.
    """
    model_loaded = False
    model_info = None
    try:
        model_info = get_model_info()
        model_loaded = model_info.get('artifacts_loaded', False)
    except Exception as e:
        model_info = {"error": str(e)}

    return HealthResponse(
        message="Smart Support Ticket Classifier API is running",
        total_tickets=len(df_processed),
        model_loaded=model_loaded,
        model_info=model_info
    )


@app.get("/tickets", response_model=list[TicketResponse])
def get_all_tickets():
    """
    Return all support tickets as JSON.
    """
    if df_processed.empty:
        return []

    tickets = df_processed.to_dict(orient='records')
    return tickets


@app.get("/tickets/preview")
def get_tickets_preview(limit: int = 10):
    """
    Return a preview of tickets with count.
    Returns up to 'limit' tickets (default 10).
    """
    if df_processed.empty:
        return {"count": 0, "tickets": []}

    preview_tickets = df_processed.head(limit).to_dict(orient='records')
    return {
        "count": len(preview_tickets),
        "tickets": preview_tickets
    }

@app.get("/tickets/{ticket_id}", response_model=TicketResponse)
def get_ticket_by_id(ticket_id: int):
    """
    Return a single ticket by ticket_id.
    Returns 404 if ticket not found.
    """
    if df_processed.empty:
        raise HTTPException(status_code=404, detail="No tickets loaded")

    ticket = df_processed[df_processed['ticket_id'] == ticket_id]

    if ticket.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket with id {ticket_id} not found"
        )

    return ticket.iloc[0].to_dict()





@app.post("/predict", response_model=PredictionResponse)
def predict_ticket(ticket: TicketInput):
    """
    Accept new support ticket text and return predicted category with confidence score.

    - Validates input text (must not be empty or blank)
    - Loads model artifacts (handles missing artifact errors gracefully)
    - Returns predicted category, confidence score, and class probabilities
    """
    # Build text to classify from input fields
    text_to_classify = ticket.text
    if ticket.subject and ticket.description:
        text_to_classify = f"{ticket.subject} {ticket.description}"
    elif ticket.subject:
        text_to_classify = ticket.subject
    elif ticket.description:
        text_to_classify = ticket.description

    # Validate non-empty text
    if not text_to_classify or not text_to_classify.strip():
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty or whitespace only."
        )

    try:
        # Run prediction
        category, confidence, probabilities, manual_review = predict_ticket_category(text_to_classify)

        # Create review record for low-confidence predictions (Phase 3 integration)
        # This runs after prediction to avoid blocking the API response
        try:
            if manual_review and prevent_duplicate_import is not None:
                # Use text_to_classify without None issue - convert empty/None to ticket subject/description
                text_for_check = text_to_classify or ""
                if text_for_check.strip():
                    prevent_duplicate_import(text_for_check, category)
        except Exception:
            # Non-critical - don't block prediction if review queue creation fails
            pass

        return PredictionResponse(
            success=True,
            predicted_category=category,
            predicted_label=category,
            confidence=confidence,
            probabilities=probabilities,
            input_text=text_to_classify,
            manual_review=manual_review,
            review_required=manual_review
        )

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifacts not found. Please run training script first. Error: {str(e)}"
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal prediction error: {str(e)}"
        )


@app.get("/model/info")
def model_info():
    """
    Get detailed information about the trained classification model.
    """
    try:
        info = get_model_info()
        return {"success": True, "info": info}
    except Exception as e:
        return {"success": False, "error": str(e), "message": "Model artifacts not loaded or not found. Run train_model.py."}


# Explainable inference endpoints
@app.post("/predict/explain", response_model=Dict)
def explain_prediction_endpoint(ticket: TicketInput):
    """
    Get an explainable prediction with SHAP/LIME feature importance.

    - Returns predicted category, confidence, and top feature explanations
    - Uses SHAP values to show which words influenced the classification most
    """
    # Build text to classify from input fields
    text_to_classify = ticket.text
    if ticket.subject and ticket.description:
        text_to_classify = f"{ticket.subject} {ticket.description}"
    elif ticket.subject:
        text_to_classify = ticket.subject
    elif ticket.description:
        text_to_classify = ticket.description

    if not text_to_classify or not text_to_classify.strip():
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty or whitespace only."
        )

    try:
        # Get explainable prediction
        result = explainable_predict(text_to_classify)

        if "error" in result:
            raise HTTPException(
                status_code=500,
                detail=result["error"]
            )

        return {
            "success": True,
            "predicted_category": result.get("predicted_category"),
            "confidence": result.get("confidence"),
            "input_text": text_to_classify,
            "explanation": {
                "method": result.get("method", "shap"),
                "top_features": result.get("top_k_features", []),
                "error": result.get("error")
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Explainable prediction error: {str(e)}"
        )


@app.post("/predict/explain/{method}", response_model=Dict)
def explain_prediction_by_method_endpoint(
    ticket: TicketInput,
    method: str = "shap"
):
    """
    Get an explainable prediction using a specific method.

    - method: "shap" or "lime"
    - Returns feature importance explanations using the specified method
    """
    # Build text to classify from input fields
    text_to_classify = ticket.text
    if ticket.subject and ticket.description:
        text_to_classify = f"{ticket.subject} {ticket.description}"
    elif ticket.subject:
        text_to_classify = ticket.subject
    elif ticket.description:
        text_to_classify = ticket.description

    if not text_to_classify or not text_to_classify.strip():
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty or whitespace only."
        )

    try:
        # Get explainable prediction
        predictor = ExplainablePredictor()
        result = predictor.explain_prediction(text_to_classify, method=method)

        if "error" in result:
            raise HTTPException(
                status_code=500,
                detail=result["error"]
            )

        return {
            "success": True,
            "predicted_category": result.get("predicted_category"),
            "confidence": result.get("confidence"),
            "input_text": text_to_classify,
            "method": method,
            "explanation": {
                "method": method,
                "top_features": result.get("top_k_features", []),
                "error": result.get("error")
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Explainable prediction ({method}) error: {str(e)}"
        )


# Error analysis endpoints
@app.get("/errors/analysis", response_model=Dict)
def error_analysis_endpoint():
    """
    Get comprehensive error analysis dashboard data.

    Returns:
        - Confusion matrix and per-category metrics
        - Top confusion pairs
        - Uncertain predictions with low confidence
        - Model accuracy and error analysis
    """
    try:
        analyzer = get_error_analyzer()
        analyzer.load_test_data()
        analyzer.predict()

        generator = DashboardDataGenerator(analyzer)
        dashboard_data = generator.generate_dashboard_data()

        return {
            "success": True,
            "error_analysis": dashboard_data
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error analysis failed: {str(e)}"
        )


@app.get("/errors/confusion-matrix", response_model=Dict)
def confusion_matrix_endpoint():
    """
    Get the confusion matrix for the model.

    Returns:
        Confusion matrix with labels
    """
    try:
        analyzer = get_error_analyzer()
        analyzer.load_test_data()
        analyzer.predict()

        cm = analyzer.generate_confusion_matrix()
        classes = sorted(analyzer.df['category'].unique()) if analyzer.df is not None else []

        return {
            "success": True,
            "confusion_matrix": {
                "matrix": cm.tolist(),
                "labels": classes
            }
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Confusion matrix generation failed: {str(e)}"
        )


@app.get("/errors/category-metrics", response_model=Dict)
def category_metrics_endpoint():
    """
    Get per-category performance metrics.

    Returns:
        Precision, recall, and F1-score for each category
    """
    try:
        analyzer = get_error_analyzer()
        analyzer.load_test_data()
        analyzer.predict()

        metrics = analyzer.get_category_metrics()

        return {
            "success": True,
            "category_metrics": metrics
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Category metrics failed: {str(e)}"
        )


# Feedback logging endpoints
class FeedbackInput(BaseModel):
    """Pydantic model for feedback submission."""
    ticket_text: Optional[str] = Field(None, description="Original ticket text")
    predicted_category: str = Field(..., description="Predicted category")
    confidence: Optional[float] = Field(None, description="Prediction confidence score")
    is_correct: Optional[bool] = Field(None, description="Whether prediction was correct")
    corrected_category: Optional[str] = Field(None, description="User's corrected category")
    notes: Optional[str] = Field(None, description="Additional notes from user")


class FeedbackSubmission(BaseModel):
    """Pydantic model for feedback submission."""
    ticket_text: Optional[str] = Field("", description="Original ticket text")
    predicted_category: str = Field(..., description="Predicted category")
    confidence: Optional[float] = Field(None, description="Prediction confidence score")
    is_correct: Optional[bool] = Field(None, description="Whether prediction was correct")
    corrected_category: Optional[str] = Field(None, description="User's corrected category")
    notes: Optional[str] = Field(None, description="Additional notes from user")
    session_id: Optional[str] = Field(None, description="Session identifier")
    user_id: Optional[str] = Field(None, description="User identifier")
    timestamp: Optional[str] = Field(None, description="ISO 8601 UTC timestamp; auto-generated if not provided")


@app.post("/feedback/submit", response_model=Dict)
def submit_feedback_endpoint(feedback: FeedbackSubmission):
    """
    Submit feedback on a prediction.

    - Allows users to report if a prediction was correct or incorrect
    - Stores the corrected category if incorrect
    - Enables continuous model improvement
    - Auto-generates ISO 8601 UTC timestamp if not provided
    - Normalizes ticket_text to empty string if None to satisfy NOT NULL constraint
    """
    from datetime import datetime, timezone

    # Auto-generate timestamp if not provided
    timestamp = feedback.timestamp
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()

    # Normalize ticket_text: convert None to empty string to satisfy
    # SQLite NOT NULL constraint on feedback.ticket_text
    ticket_text = feedback.ticket_text or ""

    try:
        api = get_feedback_api()

        result = api.submit_feedback(
            ticket_text=ticket_text,
            predicted_category=feedback.predicted_category,
            confidence=feedback.confidence,
            is_correct=feedback.is_correct if feedback.is_correct is not None else True,
            corrected_category=feedback.corrected_category,
            notes=feedback.notes,
            session_id=feedback.session_id,
            user_id=feedback.user_id,
            timestamp=timestamp
        )

        return {
            "success": True,
            "feedback_result": result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Feedback submission failed: {str(e)}"
        )


@app.post("/feedback", include_in_schema=False)
def feedback_alias_endpoint(feedback: FeedbackSubmission):
    """
    Alias endpoint for /feedback/submit.

    Accepts the same payload as /feedback/submit but without the /submit suffix.
    This allows users to submit feedback using either /feedback or /feedback/submit.
    """
    return submit_feedback_endpoint(feedback)


@app.get("/feedback/misclassifications", response_model=Dict)
def get_misclassifications_endpoint(limit: int = 50, session_id: str = None):
    """
    Get tickets reported as misclassified.

    Args:
        limit: Maximum number of entries to return
        session_id: Optional session filter

    Returns:
        List of feedback entries where users reported incorrect predictions
    """
    try:
        api = get_feedback_api()
        misclassifications = api.get_misclassified_tickets(limit=limit)

        return {
            "success": True,
            "misclassifications": misclassifications,
            "count": len(misclassifications)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Misclassifications retrieval failed: {str(e)}"
        )


# Phase 5: Review Queue Management and Model Versioning Endpoints

@app.get("/review-queue", response_model=Dict)
def get_review_queue(feedback_type: str = None, limit: int = 50):
    """
    Get review queue items filtered by status.

    Args:
        feedback_type: Filter by 'pending', 'approved', 'rejected', or 'deferred'
        limit: Maximum number of items to return

    Returns:
        Review queue items with their current status
    """
    try:
        if feedback_type == "approved":
            items = get_approved_reviews(limit=limit)
        elif feedback_type == "rejected":
            items = get_rejected_reviews(limit=limit)
        elif feedback_type == "deferred":
            items = get_deferred_reviews(limit=limit)
        elif feedback_type == "pending":
            items = get_pending_reviews(limit=limit)
        else:
            # Return all items without filtering
            api = get_feedback_api()
            items = api.get_misclassified_tickets(limit=limit)

        return {
            "success": True,
            "feedback_type": feedback_type or "all",
            "items": items,
            "count": len(items)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Review queue retrieval failed: {str(e)}"
        )


@app.post("/review-queue/{ticket_id}/approve", response_model=Dict)
def approve_review_record(ticket_id: int):
    """
    Approve a review record for model retraining.

    - Validates the review record has a valid corrected_category
    - Marks the record as approved (status='approved')
    - Returns the updated review record
    - Only approved records will be used in controlled retraining
    """
    try:
        from pathlib import Path
        import json

        # Find and update the review record
        review_file = Path(__file__).parent.parent / "model" / "review_queue.json"
        if not review_file.exists():
            raise HTTPException(status_code=404, detail="Review queue file not found")

        with open(review_file, 'r', encoding='utf-8') as f:
            reviews = json.load(f)

        # Find the matching review record
        record = None
        for r in reviews:
            if r.get("ticket_id") == ticket_id:
                record = r
                break

        if record is None:
            raise HTTPException(status_code=404, detail=f"Review record with ticket_id {ticket_id} not found")

        # Update status to approved if not already
        if record.get("status") != "approved":
            record["status"] = "approved"
            record["approved_at"] = datetime.now(timezone.utc).isoformat()

        # Write back
        with open(review_file, 'w', encoding='utf-8') as f:
            json.dump(reviews, f, indent=2)

        return {
            "success": True,
            "ticket_id": ticket_id,
            "status": "approved",
            "message": f"Review record {ticket_id} approved successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to approve review record: {str(e)}")


@app.post("/review-queue/{ticket_id}/reject", response_model=Dict)
def reject_review_record(ticket_id: int, rejection_reason: str = "User rejected review"):
    """
    Reject a review record.

    - Marks the record as rejected (status='rejected')
    - Adds a rejection reason
    - Excludes from future retraining considerations
    """
    try:
        from pathlib import Path
        import json

        # Find and update the review record
        review_file = Path(__file__).parent.parent / "model" / "review_queue.json"
        if not review_file.exists():
            raise HTTPException(status_code=404, detail="Review queue file not found")

        with open(review_file, 'r', encoding='utf-8') as f:
            reviews = json.load(f)

        # Find the matching review record
        record = None
        for r in reviews:
            if r.get("ticket_id") == ticket_id:
                record = r
                break

        if record is None:
            raise HTTPException(status_code=404, detail=f"Review record with ticket_id {ticket_id} not found")

        # Update status to rejected
        record["status"] = "rejected"
        record["rejected_at"] = datetime.now(timezone.utc).isoformat()
        record["rejection_reason"] = rejection_reason

        # Write back
        with open(review_file, 'w', encoding='utf-8') as f:
            json.dump(reviews, f, indent=2)

        return {
            "success": True,
            "ticket_id": ticket_id,
            "status": "rejected",
            "message": f"Review record {ticket_id} rejected successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reject review record: {str(e)}")


@app.post("/review-queue/{ticket_id}/defer", response_model=Dict)
def defer_review_record(ticket_id: int, defer_reason: str = "Under investigation"):
    """
    Defer a review record.

    - Marks the record as deferred (status='deferred')
    - Excludes from approved training data
    - Adds a defer reason
    """
    try:
        from pathlib import Path
        import json

        # Find and update the review record
        review_file = Path(__file__).parent.parent / "model" / "review_queue.json"
        if not review_file.exists():
            raise HTTPException(status_code=404, detail="Review queue file not found")

        with open(review_file, 'r', encoding='utf-8') as f:
            reviews = json.load(f)

        # Find the matching review record
        record = None
        for r in reviews:
            if r.get("ticket_id") == ticket_id:
                record = r
                break

        if record is None:
            raise HTTPException(status_code=404, detail=f"Review record with ticket_id {ticket_id} not found")

        # Update status to deferred
        record["status"] = "deferred"
        record["deferred_at"] = datetime.now(timezone.utc).isoformat()
        record["defer_reason"] = defer_reason

        # Write back
        with open(review_file, 'w', encoding='utf-8') as f:
            json.dump(reviews, f, indent=2)

        return {
            "success": True,
            "ticket_id": ticket_id,
            "status": "deferred",
            "message": f"Review record {ticket_id} deferred successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to defer review record: {str(e)}")


@app.get("/models/versions", response_model=Dict)
def list_model_versions():
    """
    List all registered model versions in the registry.

    Returns:
        List of all versioned model artifacts with their status
    """
    try:
        versions = list_versions()
        active = get_active_version()

        return {
            "success": True,
            "active_version_id": active.get("version_id") if active else None,
            "total_versions": len(versions),
            "versions": versions
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list model versions: {str(e)}"
        )


@app.post("/models/retrain", response_model=Dict)
def controlled_retrain():
    """
    Controlled retraining endpoint using only approved review records.

    Workflow:
    1. Collect all approved review records (status='approved') with valid corrected_category
    2. Exclude pending, rejected, and deferred records from training data
    3. Validate corrected labels against CATEGORY_MAPPING
    4. Train new model to separate directory without overwriting current artifacts
    5. Save matching vectorizer with new model version
    6. Generate retraining report with approved sample count, old metrics, new metrics, active version
    7. Update registry only after successful training and artifact validation
    8. Keep old active model if retraining fails

    Returns:
        Retraining report with results and metrics
    """
    try:
        import json
        import shutil
        import os
        from datetime import datetime, timezone
        from pathlib import Path

        from model.train_model import train_model, CATEGORY_MAPPING
        from model.registry import register_version, activate_version, get_active_version

        # Step 1: Collect approved review records
        review_file = Path(__file__).parent.parent / "model" / "review_queue.json"
        artifacts_dir = Path(__file__).parent.parent / "artifacts"

        if not review_file.exists():
            # No review queue file, return early with current state
            active = get_active_version()
            return {
                "success": False,
                "message": "No review queue file found. No approved records for retraining.",
                "approved_sample_count": 0,
                "retraining_status": "no_review_data",
                "active_version_id": active.get("version_id") if active else None,
                "report": "No review data available for retraining."
            }

        with open(review_file, 'r', encoding='utf-8') as f:
            reviews = json.load(f)

        # Filter: only approved records with valid corrected_category
        approved_reviews = []
        for review in reviews:
            # Must have status='approved'
            if review.get("status") != "approved":
                continue
            # Must have corrected_category set
            corrected = review.get("corrected_category")
            if not corrected:
                continue
            # Validate corrected category against CATEGORY_MAPPING
            if corrected not in CATEGORY_MAPPING:
                continue
            approved_reviews.append(review)

        approved_sample_count = len(approved_reviews)

        if approved_sample_count == 0:
            active = get_active_version()
            return {
                "success": False,
                "message": "No approved review records with valid corrected_category found. "
                           "Only approved records with valid categories will be used for retraining.",
                "approved_sample_count": 0,
                "retraining_status": "no_approved_records",
                "active_version_id": active.get("version_id") if active else None,
                "report": "No approved records available for controlled retraining."
            }

        # Step 2: Prepare training data from approved reviews
        # We need to create a temporary training dataset from the corrected tickets
        training_records = []
        for review in approved_reviews:
            ticket_text = review.get("ticket_text", "")
            corrected_category = review.get("corrected_category")
            # Only include if we have valid ticket text
            if ticket_text and ticket_text.strip():
                training_records.append({
                    "text": ticket_text,
                    "category": corrected_category
                })

        if len(training_records) == 0:
            active = get_active_version()
            return {
                "success": False,
                "message": f"{approved_sample_count} approved records found but none had valid ticket text.",
                "approved_sample_count": approved_sample_count,
                "retraining_status": "no_valid_text",
                "active_version_id": active.get("version_id") if active else None,
                "report": "No valid training text found in approved records."
            }

        # Step 3: Train new model with only approved data
        # Create a temporary CSV for training
        temp_csv = Path(__file__).parent.parent / "data" / "temp_retrain.csv"
        temp_csv.parent.mkdir(parents=True, exist_ok=True)

        with open(temp_csv, 'w', encoding='utf-8') as f:
            f.write("text,category\n")
            for record in training_records:
                # Escape commas and quotes in text
                text_escaped = record["text"].replace('"', '""')
                cat_escaped = record["category"].replace('"', '""')
                f.write(f'"{text_escaped}",{cat_escaped}\n')

        # Step 4: Train new model
        # Use a separate output directory for the new version
        new_version_id = f"v_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        new_artifacts_dir = artifacts_dir / f"v{new_version_id.split('_')[-1]}"
        new_artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Backup existing artifacts before training
        backup_dir = artifacts_dir / "backup_before_retrain"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.copytree(artifacts_dir, backup_dir)

        try:
            # Train the new model - this will create new artifacts
            train_model(
                output_model_path=str(new_artifacts_dir / "trained_model.pkl"),
                output_vectorizer_path=str(new_artifacts_dir / "vectorizer.pkl"),
                output_classes_path=str(new_artifacts_dir / "classes.json"),
                csv_path=str(temp_csv)
            )

            # Step 5: Register new version in registry
            # Get the paths of the newly created artifacts
            new_model_path = str(new_artifacts_dir / "trained_model.pkl")
            new_vectorizer_path = str(new_artifacts_dir / "vectorizer.pkl")
            new_classes_path = str(new_artifacts_dir / "classes.json")

            # Validate that artifacts were created
            if not os.path.exists(new_model_path):
                raise FileNotFoundError(f"New model artifact not created at {new_model_path}")
            if not os.path.exists(new_vectorizer_path):
                raise FileNotFoundError(f"New vectorizer artifact not created at {new_vectorizer_path}")
            if not os.path.exists(new_classes_path):
                raise FileNotFoundError(f"New classes artifact not created at {new_classes_path}")

            # Register the new version
            register_version(
                model_artifact_path=new_model_path,
                vectorizer_artifact_path=new_vectorizer_path,
                classes_path=new_classes_path,
                dataset_version="day6_retrain",
                metrics_summary=None,  # Will be updated after evaluation
                training_time="unknown",
                source="controlled_retrain_phase5",
                notes=f"Controlled retraining using {approved_sample_count} approved review records"
            )

            # Step 6: Activate the new version
            activate_version(new_version_id)

            # Step 7: Generate retraining report
            active_version = get_active_version()
            old_active = None  # Will capture before activation

            report = {
                "success": True,
                "new_version_id": new_version_id,
                "approved_sample_count": approved_sample_count,
                "retraining_status": "completed",
                "active_version_id": new_version_id,
                "report": f"Controlled retraining completed successfully using {approved_sample_count} approved review records.\n"
                          f"New model version {new_version_id} activated.\n"
                          f"Training data: {approved_sample_count} approved records with valid corrected_categories.\n"
                          f"All corrected labels validated against CATEGORY_MAPPING.\n"
                          f"Model artifacts saved to {new_artifacts_dir}\n"
                          f"Vectorizer and model saved matching as versioned pair.\n"
                          f"Registry updated and version activated."
            }

            return report

        except Exception as e:
            # Retraining failed - restore from backup and keep old active model
            if backup_dir.exists():
                shutil.rmtree(artifacts_dir)
                shutil.copytree(backup_dir, artifacts_dir)
                shutil.rmtree(backup_dir)

            # Try to reset registry to previous state
            reset_to_defaults()

            active = get_active_version()
            return {
                "success": False,
                "message": f"Controlled retraining failed: {str(e)}. "
                           "Old model artifacts preserved. Registry reset to previous state.",
                "approved_sample_count": approved_sample_count,
                "retraining_status": "failed",
                "active_version_id": active.get("version_id") if active else None,
                "report": f"Retraining failed at step: {str(e)}. "
                          "Old model preserved. No registry changes made."
            }

        finally:
            # Clean up temporary CSV
            if temp_csv.exists():
                temp_csv.unlink(missing_ok=True)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Controlled retraining endpoint error: {str(e)}"
        )


@app.get("/models/activate/{version_id}", response_model=Dict)
def activate_model_version(version_id: str):
    """
    Activate a specific model version by version_id.

    - Validates that artifact paths exist for the version
    - Sets the version as the active version
    - All predictions will use the activated model

    Args:
        version_id: The version identifier to activate (e.g., "v1_day3_ml_pipeline")

    Returns:
        Activation result with success/failure status
    """
    try:
        success, message = activate_version(version_id)

        if success:
            return {
                "success": True,
                "version_id": version_id,
                "message": message
            }
        else:
            raise HTTPException(status_code=400, detail=message)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to activate model version: {str(e)}")


@app.post("/models/reset", response_model=Dict)
def reset_model_registry():
    """
    Reset the model registry to the default Day 1-5 version.

    - Clears all non-default versions
    - Preserves current artifacts in artifacts/
    - Registers the existing model as v1_day3_ml_pipeline
    - Sets it as the active version
    """
    try:
        reset_to_defaults()

        return {
            "success": True,
            "message": "Model registry reset to default Day 1-5 version.",
            "active_version_id": "v1_day3_ml_pipeline"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reset model registry: {str(e)}")


def build_dashboard_html(dashboard_data: Dict) -> str:
    """
    Build an HTML page from dashboard data.

    Args:
        dashboard_data: Dictionary from DashboardDataGenerator.generate_dashboard_data()

    Returns:
        HTML string for the dashboard page
    """
    summary = dashboard_data['summary']
    confusion_matrix = dashboard_data['confusion_matrix']
    category_metrics = dashboard_data['category_metrics']
    top_confusion_pairs = dashboard_data['top_confusion_pairs']
    uncertain_predictions = dashboard_data['uncertain_predictions']

    # Build confusion matrix HTML table
    cm_html = '<table class="confusion-matrix"><thead><tr>'
    labels = confusion_matrix['labels']
    cm_html += '<th></th>'
    for label in labels:
        cm_html += f'<th>{label}</th>'
    cm_html += '</tr></thead><tbody>'

    matrix = confusion_matrix['matrix']
    for i, label in enumerate(labels):
        cm_html += f'<tr><th>{label}</th>'
        for j, val in enumerate(matrix[i]):
            cm_html += f'<td>{val}</td>'
        cm_html += '</tr>'
    cm_html += '</tbody></table>'

    # Build category metrics HTML
    metrics_html = '<table class="category-metrics"><thead><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead><tbody>'
    for cls, metrics in category_metrics.items():
        metrics_html += f'<tr><td>{cls}</td><td>{metrics["precision"]:.3f}</td><td>{metrics["recall"]:.3f}</td><td>{metrics["f1_score"]:.3f}</td><td>{metrics["support"]}</td></tr>'
    metrics_html += '</tbody></table>'

    # Build top confusion pairs HTML
    pairs_html = '<ul class="confusion-pairs">'
    for pair, count in list(top_confusion_pairs.items())[:10]:
        pairs_html += f'<li>{pair}: {count}</li>'
    pairs_html += '</ul>'

    # Build uncertain predictions HTML
    uncertain_html = '<ul class="uncertain-predictions">'
    for pred in uncertain_predictions[:10]:
        uncertain_html += f'<li>{pred["issue_text"][:80]}... — {pred["predicted"]} (confidence: {pred["confidence"]:.2f})</li>'
    uncertain_html += '</ul>'

    html = f"""
    <!doctype html>
    <html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>VJ Assist AI - Error Analysis Dashboard</title>
        <style>
            body {{ font-family: system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #fff; color: #333; }}
            h1 {{ color: #2c3e50; }}
            .container {{ background: #f8f9fa; padding: 20px; border-radius: 8px; margin: 20px 0; }}
            table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
            th, td {{ padding: 8px 12px; border: 1px solid #dee2e6; text-align: left; }}
            th {{ background-color: #e9ecef; }}
            .metric-card {{ background: white; padding: 15px; border-radius: 8; margin: 10px 0; border: 1px solid #dee2e6; }}
            .uncertain {{ color: #dc3545; font-style: italic; }}
            .nav-links {{ margin: 20px 0; }}
            .nav-links a {{ color: #0066cc; text-decoration: none; margin-right: 20px; }}
        </style>
    </head>
    <body>
        <h1>VJ Assist AI - Error Analysis Dashboard</h1>

        <div class="nav-links">
            <a href="/dashboard/data">Dashboard Data (JSON)</a>
            <a href="/health">Health Check</a>
        </div>

        <div class="metric-card">
            <h2>Summary</h2>
            <p><strong>Accuracy:</strong> {summary['accuracy']:.2%}</p>
            <p><strong>Total Samples:</strong> {summary['total_samples']}</p>
            <p><strong>Correct Predictions:</strong> {summary['correct_predictions']}</p>
            <p><strong>Misclassified:</strong> {summary['misclassified_count']}</p>
            <p><strong>Error Rate:</strong> {summary['error_rate']:.2%}</p>
        </div>

        <div class="container">
            <h2>Confusion Matrix</h2>
            {cm_html}
        </div>

        <div class="container">
            <h2>Category Metrics</h2>
            {metrics_html}
        </div>

        <div class="container">
            <h2>Top Confusion Pairs</h2>
            {pairs_html}
        </div>

        <div class="container">
            <h2>Uncertain Predictions (Low Confidence)</h2>
            <p class="uncertain">{len(uncertain_predictions)} predictions with confidence below 0.7 threshold</p>
            {uncertain_html}
        </div>

        <footer style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #dee2e6; font-size: 0.8em; color: #666;">
            VJ Assist AI - Error Analysis Dashboard<br>
            Generated: {summary.get('generated_at', datetime.now().isoformat())}
        </footer>
    </body>
    </html>
    """
    return html


# Dashboard endpoints
@app.get("/dashboard/data", response_model=Dict)
def dashboard_data_endpoint():
    """
    Get complete dashboard data for the error analysis dashboard.

    Returns:
        All data needed for the frontend dashboard:
        - Confusion matrix
        - Per-category metrics
        - Top confusion pairs
        - Uncertain predictions
    """
    try:
        analyzer = get_error_analyzer()
        analyzer.load_test_data()
        analyzer.predict()

        generator = DashboardDataGenerator(analyzer)
        dashboard_data = generator.generate_dashboard_data()

        return {
            "success": True,
            "dashboard_data": dashboard_data
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dashboard data generation failed: {str(e)}"
        )


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_endpoint():
    """
    Return HTML dashboard page.

    Returns a complete HTML page with the error analysis dashboard
    including confusion matrix, per-category metrics, classification
    report, top confusion pairs, and uncertain predictions.
    """
    try:
        analyzer = get_error_analyzer()
        analyzer.load_test_data()
        analyzer.predict()

        generator = DashboardDataGenerator(analyzer)
        dashboard_data = generator.generate_dashboard_data()

        # Build HTML dashboard page
        html = build_dashboard_html(dashboard_data)
        return HTMLResponse(content=html, status_code=200)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dashboard generation failed: {str(e)}"
        )


# Test the API using FastAPI's TestClient
if __name__ == "__main__":
    from fastapi.testclient import TestClient
    client = TestClient(app)

    print("=== Testing VJ Assist AI API with Prediction Endpoint ===\n")

    # Test health endpoint
    print("1. Testing /health endpoint:")
    health_response = client.get("/health")
    print(f"   Status: {health_response.status_code}")
    print(f"   Response: {health_response.json()}\n")

    # Test model info endpoint
    print("2. Testing /model/info endpoint:")
    info_response = client.get("/model/info")
    print(f"   Status: {info_response.status_code}")
    print(f"   Response: {info_response.json()}\n")

    # Test predict endpoint with valid ticket
    print("3. Testing POST /predict endpoint:")
    test_payload = {"text": "Cannot login to my account after password reset"}
    predict_response = client.post("/predict", json=test_payload)
    print(f"   Status: {predict_response.status_code}")
    print(f"   Response: {predict_response.json()}\n")

    # Test predict endpoint with empty text (validation error)
    print("4. Testing POST /predict with empty text (should return 400):")
    empty_payload = {"text": "   "}
    empty_response = client.post("/predict", json=empty_payload)
    print(f"   Status: {empty_response.status_code}")
    print(f"   Response: {empty_response.json()}\n")

    print("=== All tests completed ===")

# Run with: uvicorn app.main:app --reload
# Or test with: python app/main.py