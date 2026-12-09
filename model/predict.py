#!/usr/bin/env python3
"""
Day 3: Prediction Module for Smart Support Ticket Classifier

This module provides the prediction interface for classifying support tickets.
It loads the trained model and vectorizer artifacts and exposes a simple API.

Usage:
    from model.predict import predict_ticket_category

    label, score = predict_ticket_category("My invoice won't load")
    print(f"Category: {label}, Confidence: {score}")
"""

import pickle
import json
import os
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer

# Import preprocessing to match training
try:
    from preprocess import clean_text
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    from preprocess import clean_text


# Global model cache
_model: Optional[BaseEstimator] = None
_vectorizer: Optional[TfidfVectorizer] = None
_classes: Optional[List[str]] = None

# Confidence threshold for manual review (Day 6: 0.65)
# Predictions with confidence below this threshold will mark manual_review=True
CONFIDENCE_THRESHOLD: float = 0.65

# Default artifact paths
ARTIFACTS_DIR = Path(__file__).parent.parent / 'artifacts'
MODEL_PATH = ARTIFACTS_DIR / 'trained_model.pkl'
VECTORIZER_PATH = ARTIFACTS_DIR / 'vectorizer.pkl'
CLASSES_PATH = ARTIFACTS_DIR / 'classes.json'

# Review queue integration
try:
    from model.review_queue import create_review_record, prevent_duplicate_import
except ImportError:
    create_review_record = None
    prevent_duplicate_import = None


def load_artifacts(artifacts_dir: Optional[Union[str, Path]] = None) -> None:
    """
    Load model artifacts from disk.

    This function lazily loads the model, vectorizer, and class labels
    when first needed. It caches them in module-level variables.

    Args:
        artifacts_dir: Optional path to artifacts directory. If None, uses default.
    """
    global _model, _vectorizer, _classes

    if _model is not None and _vectorizer is not None and _classes is not None:
        return  # Already loaded

    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
    else:
        artifacts_dir = ARTIFACTS_DIR

    model_path = artifacts_dir / 'trained_model.pkl'
    vectorizer_path = artifacts_dir / 'vectorizer.pkl'
    classes_path = artifacts_dir / 'classes.json'

    # Check if artifacts exist
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {model_path}. "
                                "Please run train_model.py first.")
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer artifact not found at: {vectorizer_path}. "
                                "Please run train_model.py first.")

    # Load model
    with open(model_path, 'rb') as f:
        _model = pickle.load(f)

    # Load vectorizer
    with open(vectorizer_path, 'rb') as f:
        _vectorizer = pickle.load(f)

    # Load classes
    if classes_path.exists():
        with open(classes_path, 'r') as f:
            _classes = json.load(f)
    else:
        # Get classes from model if available
        if hasattr(_model, 'classes_'):
            _classes = list(_model.classes_)
        else:
            _classes = []

    print(f"Loaded model with {len(_classes)} classes: {_classes}")


def predict_ticket_category(text: str) -> Tuple[str, float, Dict[str, float], bool]:
    """
    Predict the category of a support ticket.

    Args:
        text: The ticket text (subject + description or just the issue)

    Returns:
        Tuple of (predicted_category, confidence_score, all_class_probabilities, manual_review_flag)

    Raises:
        FileNotFoundError: If model artifacts are not found
        ValueError: If input text is empty or invalid
    """
    if not text or not str(text).strip():
        raise ValueError("Input text cannot be empty")

    load_artifacts()

    if _model is None or _vectorizer is None:
        raise RuntimeError("Model not properly loaded")

    text = clean_text(str(text))

    # Transform text to features
    X = _vectorizer.transform([text])

    # Get prediction and probabilities
    predicted_idx = _model.predict(X)[0]
    probabilities = _model.predict_proba(X)[0]

    # Get class labels
    if hasattr(_model, 'classes_'):
        classes = list(_model.classes_)
    else:
        classes = _classes

    predicted_category = classes[predicted_idx] if isinstance(predicted_idx, (int, np.integer)) else predicted_idx

    # Create probability dictionary
    prob_dict = {cls: float(prob) for cls, prob in zip(classes, probabilities)}

    # Get confidence score for the predicted class
    confidence = float(probabilities.max())

    # Determine if manual review is needed based on confidence threshold
    manual_review = confidence < CONFIDENCE_THRESHOLD

    # Create review record for low-confidence predictions (Phase 3 integration)
    if manual_review and create_review_record is not None:
        # Avoid duplicates - only create if not already in queue
        # Use text variable directly (text parameter is the function argument)
        ticket_text = text  # alias for clarity - the function parameter is named 'text'
        if not prevent_duplicate_import(ticket_text, predicted_category):
            create_review_record(
                ticket_id=None,
                text=ticket_text,
                predicted_category=predicted_category,
                confidence=confidence,
                source="prediction",
                status="pending"
            )

    return predicted_category, confidence, prob_dict, manual_review


def predict_batch(texts: List[str]) -> List[Dict]:
    """
    Predict categories for multiple tickets at once.

    Args:
        texts: List of ticket texts to classify

    Returns:
        List of dictionaries with prediction results
    """
    load_artifacts()

    if not texts:
        return []

    results = []
    for text in texts:
        if not text or not str(text).strip():
            results.append({
                'text': text,
                'error': 'Empty text',
                'prediction': None,
                'confidence': 0.0,
                'manual_review': True
            })
            continue

        try:
            category, confidence, probs, manual_review = predict_ticket_category(text)
            results.append({
                'text': text,
                'prediction': category,
                'confidence': confidence,
                'probabilities': probs,
                'manual_review': manual_review
            })
        except Exception as e:
            results.append({
                'text': text,
                'error': str(e),
                'prediction': None,
                'confidence': 0.0,
                'manual_review': True
            })

    return results


def get_available_classes() -> List[str]:
    """
    Get the list of categories the model can predict.

    Returns:
        List of category names
    """
    load_artifacts()
    return _classes if _classes else []


def get_model_info() -> Dict:
    """
    Get information about the loaded model.

    Returns:
        Dictionary with model metadata
    """
    load_artifacts()

    info = {
        'model_type': type(_model).__name__ if _model else None,
        'num_classes': len(_classes) if _classes else 0,
        'classes': _classes if _classes else [],
        'vocabulary_size': len(_vectorizer.vocabulary_) if _vectorizer else 0,
        'artifacts_loaded': _model is not None and _vectorizer is not None
    }

    return info


# Convenience function for quick testing
def test_prediction():
    """Test the prediction module with sample tickets."""
    print("Testing prediction module...")

    sample_tickets = [
        "Cannot login to my account after password reset",
        "Payment gateway integration returning timeout errors",
        "Barcode scanner not recognizing product codes",
        "Report generation fails for date range greater than 30 days",
        "Two-factor authentication codes not receiving via SMS"
    ]

    for ticket in sample_tickets:
        try:
            category, confidence, probs = predict_ticket_category(ticket)
            print(f"\nTicket: {ticket[:50]}...")
            print(f"  Category: {category}")
            print(f"  Confidence: {confidence:.2%}")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    test_prediction()