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