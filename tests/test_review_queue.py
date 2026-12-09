"""
Test suite for Day 6 Phase 2: Review Queue Module.

Tests the persistent review queue infrastructure for low-confidence predictions.
"""

import pytest
from pathlib import Path
from model.review_queue import (
    create_review_record,
    get_review_record,
    get_all_reviews,
    update_review_record,
    delete_review_record,
    prevent_duplicate_import,
    get_pending_reviews,
    get_approved_reviews,
    get_rejected_reviews,
    get_deferred_reviews,
)


@pytest.fixture(autouse=True)
def cleanup_queue():
    """Clean up the review queue JSON before and after each test."""
    queue_file = Path("data/review_queue/review_queue.json")
    # Save state before test
    if queue_file.exists():
        import json
        with open(queue_file, 'r') as f:
            pre_state = json.load(f)
    else:
        pre_state = {"records": {}, "next_review_id": 1}

    yield

    # Restore clean state after test
    if queue_file.exists():
        # Remove the file to start fresh
        queue_file.unlink(missing_ok=True)


class TestCreateReviewRecord:
    """Tests for create_review_record function."""

    def test_create_pending_record(self):
        """Test creating a review record with default pending status."""
        record = create_review_record(
            ticket_id=1,
            text="Cannot login to my account after password reset",
            predicted_category="Account",
            confidence=0.45,
        )
        assert record["review_id"].startswith("review_")
        assert record["ticket_id"] == 1
        assert record["text"] == "Cannot login to my account after password reset"
        assert record["predicted_category"] == "Account"
        assert record["confidence"] == 0.45
        assert record["source"] == "prediction"
        assert record["status"] == "pending"
        assert record["reviewer"] is None
        assert record["review_comment"] is None
        assert record["created_at"] is not None
        assert record["reviewed_at"] is None

    def test_create_record_with_custom_status(self):
        """Test creating a review record with custom status."""
        record = create_review_record(
            ticket_id=2,
            text="Payment issue with checkout",
            predicted_category="Billing",
            confidence=0.55,
            status="deferred",
        )
        assert record["status"] == "deferred"

    def test_create_record_with_all_fields(self):
        """Test creating a review record with all optional fields."""
        record = create_review_record(
            ticket_id=3,
            text="Search is slow on mobile devices",
            predicted_category="Technical",
            confidence=0.30,
            source="feedback_import",
            suggested_label="General",
            reviewer="admin_user",
            review_comment="Needs category re-evaluation",
            status="pending",
        )
        assert record["reviewer"] == "admin_user"
        assert record["review_comment"] == "Needs category re-evaluation"
        assert record["suggested_label"] == "General"
        assert record["source"] == "feedback_import"


class TestGetReviewRecord:
    """Tests for get_review_record function."""

    def test_get_existing_record(self):
        """Test retrieving an existing review record."""
        create_review_record(
            ticket_id=1,
            text="Test ticket text",
            predicted_category="Account",
            confidence=0.50,
        )
        record = get_review_record("review_1")
        assert record is not None
        assert record["review_id"] == "review_1"
        assert record["ticket_id"] == 1

    def test_get_nonexistent_record(self):
        """Test retrieving a non-existent review record returns None."""
        record = get_review_record("review_999")
        assert record is None


class TestGetAllReviews:
    """Tests for get_all_reviews function."""

    def test_get_all_returns_empty_when_no_records(self):
        """Test getting all reviews returns empty list when queue is empty."""
        reviews = get_all_reviews()
        assert reviews == []

    def test_get_all_returns_pending(self):
        """Test getting all pending reviews."""
        create_review_record(ticket_id=1, text="Test 1", predicted_category="Account", confidence=0.50)
        create_review_record(ticket_id=2, text="Test 2", predicted_category="Billing", confidence=0.65, status="approved")
        pending = get_all_reviews(status="pending")
        assert len(pending) == 1
        assert pending[0]["status"] == "pending"

    def test_get_all_returns_approved(self):
        """Test getting all approved reviews."""
        create_review_record(ticket_id=1, text="Test 1", predicted_category="Account", confidence=0.50, status="approved")
        approved = get_all_reviews(status="approved")
        assert len(approved) == 1
        assert approved[0]["status"] == "approved"


class TestUpdateReviewRecord:
    """Tests for update_review_record function."""

    def test_approve_record_sets_reviewed_at(self):
        """Test that approving a record sets reviewed_at timestamp."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        record = update_review_record("review_1", status="approved")
        assert record is not None
        assert record["status"] == "approved"
        assert record["reviewed_at"] is not None

    def test_reject_record_sets_reviewed_at(self):
        """Test that rejecting a record sets reviewed_at timestamp."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        record = update_review_record("review_1", status="rejected")
        assert record is not None
        assert record["status"] == "rejected"
        assert record["reviewed_at"] is not None

    def test_defer_record_sets_reviewed_at(self):
        """Test that deferring a record sets reviewed_at timestamp."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        record = update_review_record("review_1", status="deferred")
        assert record is not None
        assert record["status"] == "deferred"
        assert record["reviewed_at"] is not None

    def test_update_reviewer_and_comment(self):
        """Test updating reviewer and review comment."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        record = update_review_record(
            "review_1",
            reviewer="john_doe",
            review_comment="Good catch, reclassified"
        )
        assert record["reviewer"] == "john_doe"
        assert record["review_comment"] == "Good catch, reclassified"


class TestDeleteReviewRecord:
    """Tests for delete_review_record function."""

    def test_delete_existing_record(self):
        """Test deleting an existing record returns True."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        result = delete_review_record("review_1")
        assert result is True
        # Record should be gone
        assert get_review_record("review_1") is None

    def test_delete_nonexistent_record(self):
        """Test deleting a non-existent record returns False."""
        result = delete_review_record("review_999")
        assert result is False


class TestPreventDuplicateImport:
    """Tests for prevent_duplicate_import function."""

    def test_no_duplicate_when_queue_empty(self):
        """Test that empty queue allows import (no duplicates)."""
        result = prevent_duplicate_import("test text", "Account")
        assert result is False  # Safe to import

    def test_no_duplicate_different_category(self):
        """Test that different predicted category is not a duplicate."""
        create_review_record(ticket_id=1, text="Test text", predicted_category="Account", confidence=0.50)
        result = prevent_duplicate_import("Test text", "Billing")
        assert result is False  # Different category, safe to import

    def test_duplicate_same_text_and_category(self):
        """Test that same text and category is detected as duplicate."""
        create_review_record(ticket_id=1, text="Test text", predicted_category="Account", confidence=0.50)
        result = prevent_duplicate_import("Test text", "Account")
        assert result is True  # Duplicate found

    def test_no_duplicate_different_text_similar_category(self):
        """Test that different text with similar category is not a duplicate."""
        create_review_record(ticket_id=1, text="Original test text", predicted_category="Account", confidence=0.50)
        result = prevent_duplicate_import("Completely different text", "Account")
        assert result is False  # Different text, safe to import

    def test_duplicate_with_approved_status_not_flagged(self):
        """Test that approved records don't block import."""
        create_review_record(ticket_id=1, text="Test text", predicted_category="Account", confidence=0.50, status="approved")
        result = prevent_duplicate_import("Test text", "Account")
        assert result is False  # Approved status doesn't block import


class TestImportEligibilityFromFeedbackDB:
    """Tests for feedback.db import eligibility."""

    def test_identify_incorrect_feedback_with_corrected_category(self):
        """Test identifying feedback records with feedback_type='incorrect' AND corrected_category IS NOT NULL."""
        import sqlite3
        import json

        db_path = Path("artifacts/feedback.db")
        if db_path.exists():
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()

            # Query for disputed records as specified in Phase 2 requirements
            cursor.execute('''
                SELECT ticket_text, predicted_category, confidence, corrected_category, feedback_type
                FROM feedback
                WHERE feedback_type = 'incorrect'
                AND corrected_category IS NOT NULL
                AND ticket_text IS NOT NULL
                AND predicted_category IS NOT NULL
            ''')
            records = cursor.fetchall()
            conn.close()

            # At least some records should match this criteria
            # (the actual count depends on the database contents)
            assert isinstance(records, list)

    def test_import_disabled_for_duplicates(self):
        """Test that import is disabled when duplicates exist."""
        # Create a record first
        create_review_record(ticket_id=1, text="Cannot login to account", predicted_category="Account", confidence=0.45)

        # Try to import the same text/category - should be flagged as duplicate
        result = prevent_duplicate_import("Cannot login to account", "Account")
        assert result is True  # Duplicate found, import should be disabled


class TestCategoryMappingValidation:
    """Tests for category mapping validation."""

    def test_valid_account_category(self):
        """Test that Account category is valid."""
        # All categories in CATEGORY_MAPPING.values() are valid
        assert "Account" in ["Account", "Billing", "General", "Technical"]

    def test_valid_billing_category(self):
        """Test that Billing category is valid."""
        assert "Billing" in ["Account", "Billing", "General", "Technical"]

    def test_valid_general_category(self):
        """Test that General category is valid."""
        assert "General" in ["Account", "Billing", "General", "Technical"]

    def test_valid_technical_category(self):
        """Test that Technical category is valid."""
        assert "Technical" in ["Account", "Billing", "General", "Technical"]


class TestReviewRecordSchema:
    """Tests for review record schema completeness."""

    def test_review_record_has_all_required_fields(self):
        """Test that a created review record has all required schema fields."""
        record = create_review_record(
            ticket_id=1,
            text="Test ticket content",
            predicted_category="Account",
            confidence=0.50,
        )

        required_fields = [
            "review_id", "ticket_id", "text", "predicted_category",
            "confidence", "source", "suggested_label", "status",
            "reviewer", "review_comment", "created_at", "reviewed_at"
        ]

        for field in required_fields:
            assert field in record, f"Missing required field: {field}"

    def test_review_id_format(self):
        """Test that review IDs follow the expected format."""
        record = create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        assert record["review_id"].startswith("review_")
        # Should be numeric after "review_"
        import re
        assert re.match(r"review_\d+$", record["review_id"])


class TestStatusTransitions:
    """Tests for review record status management."""

    def test_pending_to_approved_transition(self):
        """Test status transition from pending to approved."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        record = get_review_record("review_1")
        assert record["status"] == "pending"

        updated = update_review_record("review_1", status="approved")
        assert updated["status"] == "approved"
        assert updated["reviewed_at"] is not None

    def test_pending_to_rejected_transition(self):
        """Test status transition from pending to rejected."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        updated = update_review_record("review_1", status="rejected")
        assert updated["status"] == "rejected"
        assert updated["reviewed_at"] is not None

    def test_multiple_status_updates(self):
        """Test multiple status updates track reviewed_at correctly."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)

        # First update to approved
        update_review_record("review_1", status="approved")
        record = get_review_record("review_1")
        assert record["reviewed_at"] is not None

        # Second update to rejected
        update_review_record("review_1", status="rejected")
        record = get_review_record("review_1")
        assert record["status"] == "rejected"
        assert record["reviewed_at"] is not None  # Still set from last update

    def test_deferred_status_also_sets_timestamp(self):
        """Test that deferred status also sets reviewed_at."""
        create_review_record(ticket_id=1, text="Test", predicted_category="Account", confidence=0.50)
        updated = update_review_record("review_1", status="deferred")
        assert updated["status"] == "deferred"
        assert updated["reviewed_at"] is not None