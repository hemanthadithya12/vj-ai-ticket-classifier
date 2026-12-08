"""
VJ Assist AI API - Smart Support Ticket Classifier
Day 3: ML Model Training and Prediction Endpoint
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import pandas as pd
from pathlib import Path
import uvicorn
import logging

logging.basicConfig(level=logging.INFO)

# Import prediction module
try:
    from model.predict import predict_ticket_category, get_model_info, load_artifacts
    from model.explainable_predict import explainable_predict, ExplainablePredictor
    from model.error_analysis import get_error_analyzer, DashboardDataGenerator
    from model.feedback import get_feedback_api, get_feedback_stats
except ImportError:
    # Fallback if run from different context
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    from model.predict import predict_ticket_category, get_model_info, load_artifacts
    from model.error_analysis import get_error_analyzer, DashboardDataGenerator
    from model.feedback import get_feedback_api, get_feedback_stats


# Pydantic models for request and response
class TicketInput(BaseModel):
    text: str = Field("", description="Raw ticket text or subject/description combined", json_schema_extra={"example": "Cannot login to my account after password reset"})
    subject: Optional[str] = Field(None, description="Optional ticket subject")
    description: Optional[str] = Field(None, description="Optional ticket description")

    model_config = {"protected_namespaces": ()}


class PredictionResponse(BaseModel):
    success: bool
    predicted_category: str
    confidence: float
    probabilities: Dict[str, float]
    input_text: str

    model_config = {"protected_namespaces": ()}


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
        category, confidence, probabilities = predict_ticket_category(text_to_classify)

        return PredictionResponse(
            success=True,
            predicted_category=category,
            confidence=confidence,
            probabilities=probabilities,
            input_text=text_to_classify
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
    ticket_text: Optional[str] = Field(None, description="Original ticket text")
    predicted_category: str = Field(..., description="Predicted category")
    confidence: Optional[float] = Field(None, description="Prediction confidence score")
    is_correct: Optional[bool] = Field(None, description="Whether prediction was correct")
    corrected_category: Optional[str] = Field(None, description="User's corrected category")
    notes: Optional[str] = Field(None, description="Additional notes from user")
    session_id: Optional[str] = Field(None, description="Session identifier")
    user_id: Optional[str] = Field(None, description="User identifier")


@app.post("/feedback/submit", response_model=Dict)
def submit_feedback_endpoint(feedback: FeedbackSubmission):
    """
    Submit feedback on a prediction.

    - Allows users to report if a prediction was correct or incorrect
    - Stores the corrected category if incorrect
    - Enables continuous model improvement
    """
    try:
        api = get_feedback_api()

        result = api.submit_feedback(
            ticket_text=feedback.ticket_text,
            predicted_category=feedback.predicted_category,
            confidence=feedback.confidence,
            is_correct=feedback.is_correct if feedback.is_correct is not None else True,
            corrected_category=feedback.corrected_category,
            notes=feedback.notes,
            session_id=feedback.session_id,
            user_id=feedback.user_id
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


@app.get("/feedback/stats", response_model=Dict)
def feedback_statistics_endpoint():
    """
    Get feedback statistics and metrics.

    Returns:
        - Total number of feedback entries
        - Breakdown by feedback type (correct/incorrect)
        - Distribution by predicted category
        - Common corrections reported
    """
    try:
        stats = get_feedback_stats()

        return {
            "success": True,
            "feedback_statistics": stats
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Feedback statistics failed: {str(e)}"
        )


@app.get("/feedback/misclassifications", response_model=Dict)
def feedback_misclassifications_endpoint(
    limit: int = 50,
    session_id: str = None
):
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


# Dashboard data endpoint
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


# Test the API using FastAPI's TestClient
if __name__ == "__main__":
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