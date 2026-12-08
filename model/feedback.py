#!/usr/bin/env python3
"""
Day 5: Feedback Logging Module for Smart Support Ticket Classifier

This module provides feedback collection and storage for model predictions,
allowing users to report incorrect predictions for continuous improvement.
"""

from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path
import json
import sqlite3

# Database path
DB_PATH = Path(__file__).parent.parent / 'artifacts' / 'feedback.db'


class FeedbackLogger:
    """
    Logger for collecting user feedback on model predictions.
    """

    def __init__(self, db_path: str = None):
        """
        Initialize the feedback logger.

        Args:
            db_path: Path to SQLite database (optional)
        """
        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = DB_PATH

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()

    def _init_database(self):
        """Initialize the database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Create feedback table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_text TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                confidence REAL,
                user_feedback TEXT NOT NULL,
                corrected_category TEXT,
                feedback_type TEXT CHECK(feedback_type IN ('correct', 'incorrect', 'partial')),
                feedback_notes TEXT,
                timestamp TEXT NOT NULL,
                session_id TEXT,
                user_id TEXT
            )
        ''')

        # Create indexes for faster queries
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_feedback_timestamp ON feedback(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_feedback_category ON feedback(predicted_category)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_feedback_type ON feedback(feedback_type)')

        conn.commit()
        conn.close()

    def log_feedback(
        self,
        ticket_text: str,
        predicted_category: str,
        confidence: float = None,
        user_feedback: str = "correct",
        corrected_category: str = None,
        feedback_notes: str = None,
        session_id: str = None,
        user_id: str = None,
        timestamp: str = None
    ) -> int:
        """
        Log a feedback entry.

        Args:
            ticket_text: The original ticket text
            predicted_category: The predicted category
            confidence: Prediction confidence score
            user_feedback: "correct", "incorrect", or "partial"
            corrected_category: User's corrected category (if incorrect)
            feedback_notes: Additional notes from user
            session_id: Optional session identifier
            user_id: Optional user identifier
            timestamp: ISO 8601 UTC timestamp; auto-generated if not provided

        Returns:
            ID of the inserted feedback record
        """
        import datetime
        if timestamp is None:
            timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO feedback (
                ticket_text, predicted_category, confidence, user_feedback,
                corrected_category, feedback_notes, timestamp, session_id, user_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            ticket_text,
            predicted_category,
            confidence,
            user_feedback,
            corrected_category,
            feedback_notes,
            timestamp,
            session_id,
            user_id
        ))

        feedback_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return feedback_id


# Convenience functions
feedback_api = None

def get_feedback_api() -> FeedbackCollectionAPI:
    """Get or create the global feedback API instance."""
    global feedback_api
    if feedback_api is None:
        feedback_api = FeedbackCollectionAPI()
    return feedback_api


def submit_prediction_feedback(
    ticket_text: str,
    predicted_category: str,
    confidence: float = None,
    is_correct: bool = True,
    corrected_category: str = None,
    notes: str = None
) -> Dict:
    """
    Convenience function to submit feedback.

    Args:
        ticket_text: The original ticket text
        predicted_category: The predicted category
        confidence: Prediction confidence
        is_correct: Whether the prediction was correct
        corrected_category: User's corrected category
        notes: Additional notes

    Returns:
        Dictionary with submission result
    """
    api = get_feedback_api()
    return api.submit_feedback(
        ticket_text=ticket_text,
        predicted_category=predicted_category,
        confidence=confidence,
        is_correct=is_correct,
        corrected_category=corrected_category,
        notes=notes
    )


def get_feedback_stats() -> Dict:
    """Get feedback statistics."""
    api = get_feedback_api()
    return api.get_feedback_statistics()


def get_misclassifications(limit: int = 50) -> List[Dict]:
    """Get recent misclassifications."""
    api = get_feedback_api()
    return api.get_misclassified_tickets(limit=limit)


class FeedbackCollectionAPI:
    """
    API wrapper for feedback collection.
    """

    def __init__(self, db_path: str = None):
        """
        Initialize the API wrapper.

        Args:
            db_path: Path to SQLite database (optional)
        """
        self.logger = FeedbackLogger(db_path)

    def submit_feedback(
        self,
        ticket_text: str,
        predicted_category: str,
        confidence: float = None,
        is_correct: bool = True,
        corrected_category: str = None,
        notes: str = None,
        session_id: str = None,
        user_id: str = None,
        timestamp: str = None
    ) -> Dict:
        """
        Submit feedback for a prediction.

        Args:
            ticket_text: The original ticket text
            predicted_category: The predicted category
            confidence: Prediction confidence score
            is_correct: Whether the prediction was correct
            corrected_category: User's corrected category (if incorrect)
            notes: Additional notes
            session_id: Optional session identifier
            user_id: Optional user identifier
            timestamp: ISO 8601 UTC timestamp; auto-generated if not provided

        Returns:
            Dictionary with submission result
        """
        # Auto-generate timestamp if not provided
        if timestamp is None:
            from datetime import datetime, timezone
            timestamp = datetime.now(timezone.utc).isoformat()

        feedback_type = "correct" if is_correct else "incorrect"

        feedback_id = self.logger.log_feedback(
            ticket_text=ticket_text,
            predicted_category=predicted_category,
            confidence=confidence,
            user_feedback=feedback_type,
            corrected_category=corrected_category,
            feedback_notes=notes,
            session_id=session_id,
            user_id=user_id,
            timestamp=timestamp
        )

        return {
            'success': True,
            'feedback_id': feedback_id,
            'message': f"Feedback submitted successfully. Thank you!"
        }

    def get_recent_feedback(self, limit: int = 50, feedback_type: str = None) -> List[Dict]:
        """
        Get recent feedback entries.

        Args:
            limit: Maximum number of entries
            feedback_type: Filter by type

        Returns:
            List of feedback records
        """
        return self.logger.get_feedback(limit=limit, feedback_type=feedback_type)

    def get_feedback_statistics(self) -> Dict:
        """
        Get feedback statistics.

        Returns:
            Dictionary with statistics
        """
        return self.logger.get_feedback_stats()


def test_feedback_system():
    """Test the feedback system."""
    print("Testing feedback system...")

    api = get_feedback_api()

    # Test submitting feedback
    result = submit_prediction_feedback(
        ticket_text="Cannot access my account after password reset",
        predicted_category="Payment",
        confidence=0.75,
        is_correct=False,
        corrected_category="Account",
        notes="User couldn't login, definitely an account access issue"
    )
    print(f"\nSubmit result: {result}")

    # Test getting stats
    stats = get_feedback_stats()
    print(f"\nFeedback stats: {json.dumps(stats, indent=2)}")

    # Test getting misclassifications
    misclassifications = get_misclassified_tickets(limit=5)
    print(f"\nMisclassifications: {len(misclassifications)}")


if __name__ == "__main__":
    test_feedback_system()