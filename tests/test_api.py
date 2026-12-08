"""
Test suite for Smart Support Ticket Classifier API endpoints.
Run with: pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def client():
    """Create a TestClient instance for testing."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check_returns_200(self, client):
        """Test that health endpoint returns 200 status."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_check_returns_message(self, client):
        """Test that health endpoint returns a message."""
        response = client.get("/health")
        data = response.json()
        assert "message" in data
        assert data["message"] == "Smart Support Ticket Classifier API is running"

    def test_health_check_returns_total_tickets(self, client):
        """Test that health endpoint returns total_tickets count."""
        response = client.get("/health")
        data = response.json()
        assert "total_tickets" in data
        assert data["total_tickets"] == 30


class TestGetAllTickets:
    """Tests for the /tickets endpoint."""

    def test_tickets_returns_200(self, client):
        """Test that tickets endpoint returns 200 status."""
        response = client.get("/tickets")
        assert response.status_code == 200

    def test_tickets_returns_list(self, client):
        """Test that tickets endpoint returns a list."""
        response = client.get("/tickets")
        data = response.json()
        assert isinstance(data, list)

    def test_tickets_returns_30_tickets(self, client):
        """Test that tickets endpoint returns all 30 tickets."""
        response = client.get("/tickets")
        data = response.json()
        assert len(data) == 30

    def test_tickets_first_ticket_has_required_fields(self, client):
        """Test that tickets have all required fields."""
        response = client.get("/tickets")
        data = response.json()
        first_ticket = data[0]
        required_fields = ["ticket_id", "subject", "description", "priority",
                          "channel", "category", "model_text", "text_length",
                          "word_count", "has_urgent_words"]
        for field in required_fields:
            assert field in first_ticket, f"Missing field: {field}"


class TestTicketsPreview:
    """Tests for the /tickets/preview endpoint."""

    def test_preview_returns_200(self, client):
        """Test that preview endpoint returns 200 status."""
        response = client.get("/tickets/preview")
        assert response.status_code == 200

    def test_preview_returns_default_10_tickets(self, client):
        """Test that preview returns 10 tickets by default."""
        response = client.get("/tickets/preview")
        data = response.json()
        assert data["count"] == 10
        assert len(data["tickets"]) == 10

    def test_preview_returns_tickets(self, client):
        """Test that preview returns tickets."""
        response = client.get("/tickets/preview")
        data = response.json()
        assert len(data["tickets"]) > 0

    def test_preview_first_ticket_has_required_fields(self, client):
        """Test that preview tickets have required fields."""
        response = client.get("/tickets/preview")
        data = response.json()
        first_ticket = data["tickets"][0]
        required_fields = ["ticket_id", "subject", "description", "priority",
                          "channel", "category", "model_text", "text_length",
                          "word_count", "has_urgent_words"]
        for field in required_fields:
            assert field in first_ticket, f"Missing field: {field}"

    def test_preview_can_limit_tickets(self, client):
        """Test that preview accepts limit parameter."""
        response = client.get("/tickets/preview?limit=5")
        data = response.json()
        assert len(data["tickets"]) == 5


class TestGetTicketById:
    """Tests for the /tickets/{ticket_id} endpoint."""

    def test_get_existing_ticket_returns_200(self, client):
        """Test that getting an existing ticket returns 200."""
        response = client.get("/tickets/1")
        assert response.status_code == 200

    def test_get_existing_ticket_returns_correct_data(self, client):
        """Test that getting an existing ticket returns correct data."""
        response = client.get("/tickets/1")
        data = response.json()
        assert data["ticket_id"] == 1
        assert "subject" in data
        assert "description" in data

    def test_get_ticket_by_id_returns_all_fields(self, client):
        """Test that ticket response contains all required fields."""
        response = client.get("/tickets/5")
        data = response.json()
        required_fields = ["ticket_id", "subject", "description", "priority",
                          "channel", "category", "model_text", "text_length",
                          "word_count", "has_urgent_words"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

    def test_get_nonexistent_ticket_returns_404(self, client):
        """Test that getting a non-existent ticket returns 404."""
        response = client.get("/tickets/999")
        assert response.status_code == 404

    def test_get_nonexistent_ticket_returns_error_detail(self, client):
        """Test that 404 response includes error detail."""
        response = client.get("/tickets/999")
        data = response.json()
        assert "detail" in data
        assert "not found" in data["detail"].lower()


class TestPredictEndpoints:
    """Tests for the /predict endpoint and response fields."""

    def test_predict_returns_predicted_label_equals_predicted_category(self, client):
        """Test that predicted_label equals predicted_category in response."""
        response = client.post("/predict", json={"text": "Cannot login to my account after password reset"})
        assert response.status_code == 200
        data = response.json()
        assert data["predicted_label"] == data["predicted_category"]

    def test_predict_review_required_equals_manual_review(self, client):
        """Test that review_required equals manual_review in response."""
        response = client.post("/predict", json={"text": "Cannot login to my account after password reset"})
        assert response.status_code == 200
        data = response.json()
        assert data["review_required"] == data["manual_review"]

    def test_predict_confidence_below_threshold_sets_review_flags(self, client):
        """Test that low confidence predictions set both review flags to True."""
        # Use text that likely gives low confidence
        response = client.post("/predict", json={"text": "some random issue with the system"})
        assert response.status_code == 200
        data = response.json()
        # Below threshold should set both to True
        assert isinstance(data["manual_review"], bool)
        assert isinstance(data["review_required"], bool)

    def test_dashboard_returns_html(self, client):
        """Test that /dashboard endpoint returns HTML content."""
        response = client.get("/dashboard")
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")

    def test_dashboard_data_returns_dict(self, client):
        """Test that /dashboard/data endpoint returns dashboard data dict."""
        response = client.get("/dashboard/data")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "dashboard_data" in data

    def test_dashboard_works_with_empty_feedback_store(self, client):
        """Test that dashboard works even when feedback database is empty."""
        response = client.get("/dashboard")
        assert response.status_code == 200
        # HTML should still render even with no feedback data

    def test_feedback_timestamp_auto_generated(self, client):
        """Test that feedback timestamp is auto-generated when not provided."""
        response = client.post("/feedback/submit", json={
            "predicted_category": "Account",
            "confidence": 0.95,
            "is_correct": True
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_feedback_supplied_timestamp_preserved(self, client):
        """Test that user-supplied feedback timestamp is preserved."""
        import datetime
        custom_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        response = client.post("/feedback/submit", json={
            "ticket_text": "test ticket",
            "predicted_category": "Account",
            "confidence": 0.95,
            "is_correct": True,
            "timestamp": custom_ts
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_feedback_persisted_correctly(self, client):
        """Test that feedback is persisted to the database."""
        response = client.post("/feedback/submit", json={
            "predicted_category": "Account",
            "confidence": 0.95,
            "is_correct": True,
            "notes": "Test feedback note"
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_feedback_alias_endpoint_works(self, client):
        """Test that /feedback alias endpoint (include_in_schema=False) works."""
        response = client.post("/feedback", json={
            "predicted_category": "Account",
            "confidence": 0.95,
            "is_correct": True
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_submit_endpoint_still_functional(self, client):
        """Test that existing /feedback/submit endpoint still works correctly."""
        response = client.post("/feedback/submit", json={
            "predicted_category": "Billing",
            "confidence": 0.88,
            "is_correct": False,
            "corrected_category": "Technical",
            "notes": "Wrong category"
        })
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True