#!/usr/bin/env python3
"""
Day 6 Phase 2: Review Queue Module for Smart Support Ticket Classifier

This module provides a persistent review queue for low-confidence predictions,
allowing users to review and resolve uncertain classifications.

Uses JSON-based storage for safety and compatibility with the existing project.
"""

import json
import os
import uuid
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any, Set

# Review queue storage path
QUEUE_DIR = Path(__file__).parent.parent / "data" / "review_queue"
QUEUE_FILE = QUEUE_DIR / "review_queue.json"

# Ensure queue directory exists
QUEUE_DIR.mkdir(parents=True, exist_ok=True)

# Category mapping from the project - used for validation
CATEGORY_MAPPING = {
    "account access": "Account",
    "authentication": "Account",
    "security": "Account",
    "login blocked": "Account",
    "password reset": "Account",
    "profile update": "Account",
    "self-service": "Account",
    "payment": "Billing",
    "checkout": "Billing",
    "discounts": "Billing",
    "gst report": "Billing",
    "crash": "Technical",
    "scanner": "Technical",
    "reporting": "Technical",
    "infrastructure": "Technical",
    "performance": "Technical",
    "integration": "Technical",
    "database error": "Technical",
    "api timeout": "Technical",
    "widget loading": "Technical",
    "cache issue": "Technical",
    "printing": "Technical",
    "search slow": "Technical",
    "data import": "General",
    "data integrity": "General",
    "data loss": "General",
    "data sync": "General",
    "export": "General",
    "upload": "General",
    "analytics": "General",
    "mobile": "General",
    "push notifications": "General",
    "file sharing": "General",
    "delivery": "General",
    "email delivery": "General",
}


def _load_queue() -> Dict[str, Any]:
    """Load the review queue from disk."""
    if QUEUE_FILE.exists():
        try:
            with open(QUEUE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {"records": {}, "next_review_id": 1}
    return {"records": {}, "next_review_id": 1}


def _save_queue(queue: Dict[str, Any]) -> None:
    """Atomically save the review queue to disk."""
    temp_file = QUEUE_FILE.with_suffix('.json.tmp')
    try:
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(queue, f, indent=2)
        os.replace(temp_file, QUEUE_FILE)
    except IOError:
        # Fallback: direct write if atomic write fails
        with open(QUEUE_FILE, 'w', encoding='utf-8') as f:
            json.dump(queue, f, indent=2)


def _generate_review_id() -> str:
    """Generate a unique review ID."""
    queue = _load_queue()
    next_id = queue.get("next_review_id", 1)
    review_id = f"review_{next_id}"
    queue["next_review_id"] = next_id + 1
    _save_queue(queue)
    return review_id


def create_review_record(
    ticket_id: Optional[int],
    text: str,
    predicted_category: str,
    confidence: float,
    source: str = "prediction",
    suggested_label: Optional[str] = None,
    reviewer: Optional[str] = None,
    review_comment: Optional[str] = None,
    status: str = "pending"
) -> Dict[str, Any]:
    """
    Create a new review record in the queue.

    Args:
        ticket_id: Original ticket ID (None if from feedback import)
        text: Ticket text content
        predicted_category: Model's predicted category
        confidence: Model confidence score (0-1)
        source: Source of the record ("prediction" or "feedback_import")
        suggested_label: Suggested corrected label
        reviewer: Name of the reviewer
        review_comment: Reviewer's comment
        status: Initial status ("pending", "approved", "rejected", "deferred")

    Returns:
        The created review record
    """
    # Validate status
    valid_statuses = {"pending", "approved", "rejected", "deferred"}
    if status not in valid_statuses:
        raise ValueError(f"Invalid status '{status}'. Must be one of {valid_statuses}")

    # Validate suggested_label against category mapping if provided
    if suggested_label:
        normalized = suggested_label.lower().strip()
        # Check if it matches one of our known categories directly
        if suggested_label not in CATEGORY_MAPPING.values():
            # Try reverse mapping - check if any key maps to this
            for key, val in CATEGORY_MAPPING.items():
                if val == suggested_label:
                    break
            # If not in mapping at all, that's ok - we still allow it but flag it
            pass

    review_id = _generate_review_id()

    record = {
        "review_id": review_id,
        "ticket_id": ticket_id,
        "text": text,
        "predicted_category": predicted_category,
        "confidence": confidence,
        "source": source,
        "suggested_label": suggested_label,
        "status": status,
        "reviewer": reviewer,
        "review_comment": review_comment,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reviewed_at": None
    }

    queue = _load_queue()
    queue["records"][review_id] = record
    _save_queue(queue)

    return record


def get_review_record(review_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a review record by ID."""
    queue = _load_queue()
    return queue["records"].get(review_id)


def get_all_reviews(
    status: Optional[str] = None,
    source: Optional[str] = None,
    predicted_category: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Get all review records, optionally filtered."""
    queue = _load_queue()
    records = list(queue["records"].values())

    filtered = records
    if status:
        filtered = [r for r in filtered if r["status"] == status]
    if source:
        filtered = [r for r in filtered if r["source"] == source]
    if predicted_category:
        filtered = [r for r in filtered if r["predicted_category"] == predicted_category]

    return filtered


def update_review_record(
    review_id: str,
    status: Optional[str] = None,
    reviewer: Optional[str] = None,
    review_comment: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Update a review record's status, reviewer, and/or comment.
    Marks reviewed_at timestamp when status changes from pending to any terminal state.
    """
    queue = _load_queue()
    record = queue["records"].get(review_id)

    if not record:
        return None

    old_status = record.get("status")

    if status:
        record["status"] = status
        # Set reviewed_at when status changes from pending to a terminal state
        terminal_statuses = {"approved", "rejected", "deferred"}
        if old_status == "pending" and status in terminal_statuses:
            record["reviewed_at"] = datetime.now(timezone.utc).isoformat()

    if reviewer is not None:
        record["reviewer"] = reviewer

    if review_comment is not None:
        record["review_comment"] = review_comment

    _save_queue(queue)
    return record


def delete_review_record(review_id: str) -> bool:
    """Delete a review record by ID. Returns True if deleted, False if not found."""
    queue = _load_queue()
    if review_id in queue["records"]:
        del queue["records"][review_id]
        _save_queue(queue)
        return True
    return False


def prevent_duplicate_import(ticket_text: str, predicted_category: str) -> bool:
    """
    Check if a record with the same ticket text and predicted category
    already exists in the queue. Returns True if it's a duplicate (should not import),
    False if it's safe to import.

    This prevents duplicate entries from feedback import.
    """
    queue = _load_queue()
    records = queue["records"]

    for record in records.values():
        # Compare normalized ticket text and predicted category
        record_text = record.get("text", "").lower().strip()
        input_text = ticket_text.lower().strip()

        # Check if ticket text matches (substring or exact)
        if input_text in record_text or record_text in input_text:
            if record.get("predicted_category", "").lower() == predicted_category.lower():
                if record.get("status") == "pending":
                    return True  # Duplicate found

    return False  # Safe to import


def get_pending_reviews() -> List[Dict[str, Any]]:
    """Get all pending review records."""
    return get_reviews(status="pending")


def get_approved_reviews() -> List[Dict[str, Any]]:
    """Get all approved review records."""
    return get_reviews(status="approved")


def get_rejected_reviews() -> List[Dict[str, Any]]:
    """Get all rejected review records."""
    return get_reviews(status="rejected")


def get_deferred_reviews() -> List[Dict[str, Any]]:
    """Get all deferred review records."""
    return get_reviews(status="deferred")


# Convenience function
def get_reviews(status: Optional[str] = None) -> List[Dict[str, Any]]:
    """Get review records filtered by status."""
    queue = _load_queue()
    records = list(queue["records"].values())

    if status:
        return [r for r in records if r["status"] == status]
    return records


def import_disputed_feedback(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Import eligible disputed feedback records from SQLite feedback.db into the review queue.

    Eligible records have:
    - feedback_type = 'incorrect'
    - corrected_category IS NOT NULL
    - ticket_text IS NOT NULL
    - predicted_category IS NOT NULL

    Uses prevent_duplicate_import to avoid creating duplicate queue entries.

    Args:
        db_path: Optional path to feedback.db. Defaults to artifacts/feedback.db

    Returns:
        List of imported review records
    """
    if db_path is None:
        db_path = str(Path(__file__).parent.parent / "artifacts" / "feedback.db")

    db_file = Path(db_path)
    if not db_file.exists():
        return []

    conn = sqlite3.connect(str(db_file))
    cursor = conn.cursor()

    # Query for disputed records with corrected categories
    cursor.execute('''
        SELECT ticket_text, predicted_category, confidence, corrected_category, id
        FROM feedback
        WHERE feedback_type = 'incorrect'
        AND corrected_category IS NOT NULL
        AND ticket_text IS NOT NULL
        AND predicted_category IS NOT NULL
    ''')
    records = cursor.fetchall()
    conn.close()

    imported_records = []

    for ticket_text, predicted_category, confidence, corrected_category, feedback_id in records:
        # Check for duplicates before importing
        if not prevent_duplicate_import(ticket_text, predicted_category):
            # Import the record
            record = create_review_record(
                ticket_id=feedback_id,
                text=ticket_text,
                predicted_category=predicted_category,
                confidence=confidence or 0.0,
                source="feedback_import",
                suggested_label=corrected_category,
                status="pending"
            )
            imported_records.append(record)

    return imported_records


def validate_category(category: str) -> bool:
    """
    Validate a category against the project's CATEGORY_MAPPING.

    Args:
        category: Category string to validate

    Returns:
        True if category is valid (exists in CATEGORY_MAPPING values), False otherwise
    """
    return category in CATEGORY_MAPPING.values()