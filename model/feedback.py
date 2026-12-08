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
        user_id: str = None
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

        Returns:
            ID of the inserted feedback record
        """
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
            datetime.now().isoformat(),
            session_id,
            user_id
        ))

        feedback_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return feedback_id

    def get_feedback(
        self,
        limit: int = 100,
        feedback_type: str = None,
        category: str = None,
        user_id: str = None
    ) -> List[Dict]:
        """
        Retrieve feedback entries.

        Args:
            limit: Maximum number of entries to return
            feedback_type: Filter by feedback type
            category: Filter by predicted category
            user_id: Filter by user ID

        Returns:
            List of feedback records
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        query = 'SELECT * FROM feedback WHERE 1=1'
        params = []

        if feedback_type:
            query += ' AND feedback_type = ?'
            params.append(feedback_type)

        if category:
            query += ' AND predicted_category = ?'
            params.append(category)

        if user_id:
            query += ' AND user_id = ?'
            params.append(user_id)

        query += ' ORDER BY timestamp DESC LIMIT ?'
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def get_feedback_stats(self) -> Dict:
        """
        Get statistics about logged feedback.

        Returns:
            Dictionary with feedback statistics
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Total feedback count
        cursor.execute('SELECT COUNT(*) FROM feedback')
        total = cursor.fetchone()[0]

        # Count by feedback type
        cursor.execute('''
            SELECT feedback_type, COUNT(*) as count
            FROM feedback
            GROUP BY feedback_type
        ''')
        type_counts = {row[0]: row[1] for row in cursor.fetchall()}

        # Count by category
        cursor.execute('''
            SELECT predicted_category, COUNT(*) as count
            FROM feedback
            GROUP BY predicted_category
            ORDER BY count DESC
            LIMIT 10
        ''')
        category_counts = {row[0]: row[1] for row in cursor.fetchall()}

        # Most common corrections
        cursor.execute('''
            SELECT corrected_category, COUNT(*) as count
            FROM feedback
            WHERE corrected_category IS NOT NULL
            GROUP BY corrected_category
            ORDER BY count DESC
            LIMIT 10
        ''')
        correction_counts = {row[0]: row[1] for row in cursor.fetchall()}

        conn.close()

        return {
            'total_feedback': total,
            'feedback_by_type': type_counts,
            'feedback_by_category': category_counts,
            'common_corrections': correction_counts,
            'generated_at': datetime.now().isoformat()
        }

    def clear_feedback(self, user_id: str = None) -> int:
        """
        Clear feedback entries.

        Args:
            user_id: If provided, only clear feedback for this user

        Returns:
            Number of deleted records
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        if user_id:
            cursor.execute('DELETE FROM feedback WHERE user_id = ?', (user_id,))
        else:
            cursor.execute('DELETE FROM feedback')

        deleted = cursor.rowcount
        conn.commit()
        conn.close()

        return deleted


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
        user_id: str = None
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

        Returns:
            Dictionary with submission result
        """
        feedback_type = "correct" if is_correct else "incorrect"

        feedback_id = self.logger.log_feedback(
            ticket_text=ticket_text,
            predicted_category=predicted_category,
            confidence=confidence,
            user_feedback=feedback_type,
            corrected_category=corrected_category,
            feedback_notes=notes,
            session_id=session_id,
            user_id=user_id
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

    def get_misclassified_tickets(self, limit: int = 50) -> List[Dict]:
        """
        Get tickets that were reported as misclassified.

        Args:
            limit: Maximum number of entries

        Returns:
            List of feedback records for misclassifications
        """
        return self.logger.get_feedback(limit=limit, feedback_type="incorrect")


class FeedbackAnalysis:
    """
    Analyzes feedback data to improve the model.
    """

    def __init__(self, feedback_api: FeedbackCollectionAPI):
        """
        Initialize the analysis module.

        Args:
            feedback_api: FeedbackCollectionAPI instance
        """
        self.api = feedback_api

    def get_misclassification_patterns(self) -> Dict:
        """
        Analyze patterns in misclassifications.

        Returns:
            Dictionary with pattern analysis
        """
        misclassified = self.api.get_misclassified_tickets(limit=1000)

        patterns = {}
        for item in misclassified:
            actual = item.get('corrected_category', 'unknown')
            predicted = item.get('predicted_category', 'unknown')

            key = f"{predicted} -> {actual}"
            patterns[key] = patterns.get(key, 0) + 1

        # Sort by count
        sorted_patterns = sorted(patterns.items(), key=lambda x: x[1], reverse=True)

        return {
            'total_misclassifications': len(misclassified),
            'pattern_counts': dict(sorted_patterns[:50]),
            'generated_at': datetime.now().isoformat()
        }

    def get_feedback_quality_report(self) -> Dict:
        """
        Generate a quality report from feedback data.

        Returns:
            Dictionary with quality metrics
        """
        stats = self.api.get_feedback_statistics()

        total = stats['total_feedback']
        if total == 0:
            return {'message': 'No feedback data available yet'}

        correct = stats['feedback_by_type'].get('correct', 0)
        incorrect = stats['feedback_by_type'].get('incorrect', 0)

        return {
            'total_feedback': total,
            'accuracy_from_feedback': correct / total if total > 0 else 0,
            'correction_requests': incorrect,
            'correction_rate': incorrect / total if total > 0 else 0,
            'feedback_by_category': stats['feedback_by_category'],
            'most_requested_corrections': stats['common_corrections'],
            'confidence_by_category': self._get_confidence_stats(),
            'generated_at': datetime.now().isoformat()
        }

    def _get_confidence_stats(self) -> Dict:
        """
        Get confidence statistics by category.

        Returns:
            Dictionary with confidence stats
        """
        conn = sqlite3.connect(self.api.logger.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT predicted_category,
                   AVG(confidence) as avg_confidence,
                   COUNT(*) as count
            FROM feedback
            WHERE confidence IS NOT NULL
            GROUP BY predicted_category
        ''')

        stats = {row[0]: {'avg_confidence': row[1], 'count': row[2]} for row in cursor.fetchall()}
        conn.close()

        return stats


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


# Test function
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
    misclassifications = get_misclassifications(limit=5)
    print(f"\nMisclassifications: {len(misclassifications)}")


if __name__ == "__main__":
    test_feedback_system()