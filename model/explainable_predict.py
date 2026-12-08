#!/usr/bin/env python3
"""
Day 5: Explainable Inference Module for Smart Support Ticket Classifier

This module provides explainable predictions using SHAP values and LIME
to show which words/features contribute most to classification decisions.
"""

import pickle
import json
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer

# Import for explainability
try:
    import shap
    import lime
    from lime import lime_text
    USE_SHAP = True
except ImportError:
    USE_SHAP = False
    print("Warning: shap or lime not installed. Install with: pip install shap lime")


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

# Default artifact paths
ARTIFACTS_DIR = Path(__file__).parent.parent / 'artifacts'
MODEL_PATH = ARTIFACTS_DIR / 'trained_model.pkl'
VECTORIZER_PATH = ARTIFACTS_DIR / 'vectorizer.pkl'
CLASSES_PATH = ARTIFACTS_DIR / 'classes.json'


def load_artifacts(artifacts_dir: Optional[Union[str, Path]] = None) -> None:
    """
    Load model artifacts from disk.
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

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {model_path}. "
                                "Please run train_model.py first.")
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer artifact not found at: {vectorizer_path}. "
                                "Please run train_model.py first.")

    with open(model_path, 'rb') as f:
        _model = pickle.load(f)

    with open(vectorizer_path, 'rb') as f:
        _vectorizer = pickle.load(f)

    if classes_path.exists():
        with open(classes_path, 'r') as f:
            _classes = json.load(f)
    else:
        if hasattr(_model, 'classes_'):
            _classes = list(_model.classes_)
        else:
            _classes = []

    print(f"Loaded model with {len(_classes)} classes: {_classes}")


def predict_ticket_category(text: str) -> Tuple[str, float, Dict[str, float]]:
    """
    Predict the category of a support ticket.

    Args:
        text: The ticket text (subject + description or just the issue)

    Returns:
        Tuple of (predicted_category, confidence_score, all_class_probabilities)
    """
    if not text or not str(text).strip():
        raise ValueError("Input text cannot be empty")

    load_artifacts()

    if _model is None or _vectorizer is None:
        raise RuntimeError("Model not properly loaded")

    text = str(text).strip().lower()
    X = _vectorizer.transform([text])

    predicted_idx = _model.predict(X)[0]
    probabilities = _model.predict_proba(X)[0]

    if hasattr(_model, 'classes_'):
        classes = list(_model.classes_)
    else:
        classes = _classes

    predicted_category = classes[predicted_idx] if isinstance(predicted_idx, (int, np.integer)) else predicted_idx
    prob_dict = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
    confidence = float(probabilities.max())

    return predicted_category, confidence, prob_dict


class ExplainablePredictor:
    """
    Wrapper class that provides SHAP and LIME explanations for predictions.
    """

    def __init__(self, model=None, vectorizer=None):
        """
        Initialize the explainable predictor.

        Args:
            model: Trained sklearn classifier (optional, loads if None)
            vectorizer: TfidfVectorizer (optional, loads if None)
        """
        if model is not None and vectorizer is not None:
            self.model = model
            self.vectorizer = vectorizer
        else:
            load_artifacts()
            # Access global variables
            import sys
            current_module = sys.modules[__name__]
            self.model = current_module._model
            self.vectorizer = current_module._vectorizer

        self.classes = list(self.model.classes_) if hasattr(self.model, 'classes_') else []

        # Initialize LIME explainer
        if USE_SHAP:
            # Use shap.TreeExplainer for tree-based models, otherwise LinearExplainer
            try:
                if hasattr(self.model, 'estimator'):  # Pipeline case
                    self._shap_explainer = shap.TreeExplainer(self.model)
                elif hasattr(self.model, 'predict_proba'):
                    # For text models, we use LinearExplainer with background data
                    # or use the model coefficients directly
                    if hasattr(self.model, 'coef_'):
                        # Use model coefficients for explanation instead of SHAP
                        self._shap_explainer = None
                        self._use_coefficients = True
                    else:
                        self._shap_explainer = None
                        self._use_coefficients = False
                else:
                    self._shap_explainer = None
                    self._use_coefficients = False
            except Exception as e:
                print(f"SHAP explainer initialization failed: {e}")
                self._shap_explainer = None
                self._use_coefficients = False

        # Initialize LIME explainer
        self._lime_explainer = lime_text.LimeTextExplainer(class_names=self.classes)

    def get_shap_explanation(self, text: str, top_k: int = 10) -> Dict:
        """
        Get explanation for a prediction using model coefficients or feature log probabilities.

        Args:
            text: Input text to explain
            top_k: Number of top features to return

        Returns:
            Dictionary with explanation details
        """
        try:
            # Get prediction
            pred, conf, probs = predict_ticket_category(text)

            # Get class index
            class_idx = self.classes.index(pred) if pred in self.classes else 0

            # Transform text to get feature values
            X = self.vectorizer.transform([text])

            # Get feature names
            feature_names = self.vectorizer.get_feature_names_out()

            # Get feature values (TF-IDF scores)
            X_array = X.toarray()[0] if hasattr(X, 'toarray') else X[0]

            contributions = []
            for i, (feat_name, feat_val) in enumerate(zip(feature_names, X_array)):
                if feat_val > 0:
                    # Calculate contribution based on model type
                    if hasattr(self.model, 'coef_'):
                        # Logistic Regression - use coefficients
                        contrib = self.model.coef_[class_idx][i] * feat_val
                    elif hasattr(self.model, 'feature_log_prob_'):
                        # Multinomial Naive Bayes - use feature log probabilities
                        # The contribution is proportional to feature_log_prob * feature_value
                        contrib = self.model.feature_log_prob_[class_idx][i] * feat_val
                    else:
                        contrib = feat_val  # Fallback

                    contributions.append((feat_name, contrib, feat_val))

            # Sort by absolute contribution
            contributions.sort(key=lambda x: abs(x[1]), reverse=True)

            top_features = contributions[:top_k]

            return {
                "text": text,
                "predicted_category": pred,
                "confidence": conf,
                "method": "coefficients",
                "top_k_features": [
                    {
                        "feature": feat,
                        "contribution_value": float(contrib),
                        "feature_value": float(feat_val),
                        "contribution": "positive" if contrib > 0 else "negative"
                    }
                    for feat, contrib, feat_val in top_features
                ]
            }

        except Exception as e:
            return {"error": f"Explanation failed: {str(e)}"}

    def get_lime_explanation(self, text: str, num_features: int = 10) -> Dict:
        """
        Get LIME explanation for a prediction.

        Args:
            text: Input text to explain
            num_features: Number of top features to return

        Returns:
            Dictionary with explanation details
        """
        try:
            # Get prediction for reference
            pred, conf, probs = predict_ticket_category(text)

            # Create LIME-specific classifier function that handles empty strings
            def lime_classifier(texts: List[str]) -> np.ndarray:
                """
                LIME-specific classifier that handles empty/whitespace-only strings.

                LIME perturbs text and may pass empty or whitespace-only strings.
                For such inputs, return a uniform probability distribution.
                """
                results = []
                for t in texts:
                    if not t or not str(t).strip():
                        results.append([1.0 / len(self.classes)] * len(self.classes))
                    else:
                        p, c, prob_dict = predict_ticket_category(t)
                        results.append([prob_dict.get(cls, 0.0) for cls in self.classes])
                return np.array(results)

            # Get LIME explanation
            exp = self._lime_explainer.explain_instance(
                text,
                lime_classifier,
                num_features=num_features,
                labels=[self.classes.index(pred)] if pred in self.classes else [0]
            )

            # Format results
            label_idx = self.classes.index(pred) if pred in self.classes else 0
            as_list = exp.as_list(label=label_idx)
            local_pred = exp.predict_proba[label_idx] if hasattr(exp, 'predict_proba') else {}

            return {
                "text": text,
                "predicted_category": pred,
                "confidence": conf,
                "top_k_features": [
                    {
                        "feature": feat,
                        "weight": float(weight)
                    }
                    for feat, weight in as_list[:num_features]
                ]
            }

        except Exception as e:
            return {"error": f"LIME explanation failed: {str(e)}"}

    def explain_prediction(self, text: str, method: str = "shap") -> Dict:
        """
        Get explanation for a prediction using specified method.

        Args:
            text: Input text to explain
            method: "shap" or "lime"

        Returns:
            Dictionary with explanation details
        """
        if method.lower() == "shap":
            return self.get_shap_explanation(text)
        elif method.lower() == "lime":
            return self.get_lime_explanation(text)
        else:
            return {"error": f"Unknown explanation method: {method}"}

    def get_feature_importance_for_category(self, category: str) -> Dict:
        """
        Get overall feature importance for a specific category.

        Args:
            category: Category name

        Returns:
            Dictionary with feature importance
        """
        if not self.classes or category not in self.classes:
            return {"error": f"Category '{category}' not found"}

        if not hasattr(self.model, 'coef_'):
            return {"error": "Model doesn't support coefficient-based importance"}

        class_idx = self.classes.index(category)

        # Get coefficients
        if hasattr(self.model, 'coef_'):
            coef = self.model.coef_[class_idx]
        else:
            return {"error": "Model doesn't support coefficient extraction"}

        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()

        # Sort by absolute coefficient value
        feature_importance = list(zip(feature_names, np.abs(coef), coef))
        feature_importance.sort(key=lambda x: x[1], reverse=True)

        return {
            "category": category,
            "top_features": [
                {
                    "feature": feat,
                    "coefficient": float(coef)
                }
                for feat, _, coef in feature_importance[:50]
            ]
        }


def explainable_predict(input_text: str, method: str = "shap") -> Dict:
    """
    Convenience function to get an explainable prediction.

    Args:
        input_text: The ticket text to classify
        method: Explanation method ("shap" or "lime")

    Returns:
        Dictionary with prediction and explanation
    """
    predictor = ExplainablePredictor()
    return predictor.explain_prediction(input_text, method=method)


# Convenience function for quick testing
def test_explainable_prediction():
    """Test the explainable prediction module with sample tickets."""
    print("Testing explainable prediction module...")

    sample_tickets = [
        "Cannot login to my account after password reset",
        "Payment gateway integration returning timeout errors",
        "Barcode scanner not recognizing product codes"
    ]

    for ticket in sample_tickets:
        try:
            result = explainable_predict(ticket)
            print(f"\nTicket: {ticket[:50]}...")
            print(f"  Category: {result['predicted_category']}")
            print(f"  Confidence: {result['confidence']:.2%}")
            if 'top_k_features' in result:
                print(f"  Top features: {result['top_k_features'][:3]}")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    test_explainable_prediction()