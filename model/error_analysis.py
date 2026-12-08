#!/usr/bin/env python3
"""
Day 5: Error Analysis Module for Smart Support Ticket Classifier

This module provides tools for analyzing model performance, generating
confusion matrices, and identifying misclassification patterns.
"""

import pickle
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score
)
from sklearn.model_selection import cross_val_score
import joblib

# Default paths
ARTIFACTS_DIR = Path(__file__).parent.parent / 'artifacts'
DATA_PATH = Path(__file__).parent.parent / 'data' / 'processed_tickets.csv'

# Category mapping (same as train_model.py)
CATEGORY_MAPPING = {
    # Billing / Payment
    'payment': 'Billing',
    'checkout': 'Billing',
    'discounts': 'Billing',
    'gst report': 'Billing',

    # Technical / System
    'crash': 'Technical',
    'scanner': 'Technical',
    'report': 'Technical',
    'reporting': 'Technical',
    'infrastructure': 'Technical',
    'performance': 'Technical',
    'integration': 'Technical',
    'database error': 'Technical',
    'api timeout': 'Technical',
    'widget loading': 'Technical',
    'cache issue': 'Technical',
    'printing': 'Technical',
    'search slow': 'Technical',

    # Account / Security
    'account access': 'Account',
    'authentication': 'Account',
    'security': 'Account',
    'login blocked': 'Account',
    'password reset': 'Account',
    'profile update': 'Account',
    'self-service': 'Account',

    # Data / General
    'data import': 'General',
    'data integrity': 'General',
    'data loss': 'General',
    'data sync': 'General',
    'export': 'General',
    'upload': 'General',
    'analytics': 'General',
    'mobile': 'General',
    'push notifications': 'General',
    'file sharing': 'General',
    'delivery': 'General',
    'email delivery': 'General'
}


class ErrorAnalyzer:
    """
    Analyzes model errors and provides insights into misclassification patterns.
    """

    def __init__(self, model=None, vectorizer=None, data_path=None):
        """
        Initialize the error analyzer.

        Args:
            model: Trained sklearn classifier (optional, loads if None)
            vectorizer: TfidfVectorizer (optional, loads if None)
            data_path: Path to processed tickets data (optional)
        """
        # Load model artifacts
        if model is not None and vectorizer is not None:
            self.model = model
            self.vectorizer = vectorizer
        else:
            self._load_model_artifacts()

        # Load data
        if data_path:
            self.data_path = Path(data_path)
        else:
            self.data_path = DATA_PATH

        self.df = None
        self.X_test = None
        self.y_test = None
        self.y_pred = None

    def _load_model_artifacts(self):
        """Load model artifacts from disk."""
        model_path = ARTIFACTS_DIR / 'trained_model.pkl'
        vectorizer_path = ARTIFACTS_DIR / 'vectorizer.pkl'

        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at: {model_path}")
        if not vectorizer_path.exists():
            raise FileNotFoundError(f"Vectorizer artifact not found at: {vectorizer_path}")

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)

    def load_test_data(self) -> pd.DataFrame:
        """
        Load and preprocess test data.

        Returns:
            DataFrame with test tickets
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        self.df = pd.read_csv(self.data_path)

        if 'model_text' not in self.df.columns:
            # Preprocess if needed
            raise ValueError("Data missing 'model_text' column. Run preprocessing first.")

        # Apply category mapping to match model categories
        self.df['category'] = self.df['category'].str.lower().map(
            lambda x: CATEGORY_MAPPING.get(x, 'General')
        )

        # Prepare features
        X = self.vectorizer.transform(self.df['model_text'])
        y = self.df['category']

        self.X_test = X
        self.y_test = y

        return self.df

    def predict(self) -> np.ndarray:
        """
        Run predictions on test data.

        Returns:
            Array of predictions
        """
        if self.X_test is None:
            self.load_test_data()

        self.y_pred = self.model.predict(self.X_test)
        return self.y_pred

    def generate_confusion_matrix(self) -> np.ndarray:
        """
        Generate confusion matrix from test data.

        Returns:
            Confusion matrix as numpy array
        """
        if self.y_pred is None:
            self.predict()

        if self.y_test is None:
            self.load_test_data()

        return confusion_matrix(self.y_test, self.y_pred)

    def get_classification_report(self) -> Dict:
        """
        Generate detailed classification report.

        Returns:
            Dictionary with classification metrics per class
        """
        if self.y_pred is None:
            self.predict()

        if self.y_test is None:
            self.load_test_data()

        classes = sorted(self.df['category'].unique())

        report = classification_report(
            self.y_test,
            self.y_pred,
            target_names=classes,
            output_dict=True,
            zero_division=0
        )

        return report

    def get_error_analysis(self) -> Dict:
        """
        Perform comprehensive error analysis.

        Returns:
            Dictionary with error analysis results
        """
        if self.y_pred is None:
            self.predict()

        if self.y_test is None:
            self.load_test_data()

        # Overall accuracy
        accuracy = accuracy_score(self.y_test, self.y_pred)

        # Create error DataFrame
        errors = pd.DataFrame({
            'actual': self.y_test.values,
            'predicted': self.y_pred,
            'is_correct': self.y_test.values == self.y_pred,
            'issue_text': self.df['model_text'].values if 'model_text' in self.df.columns else self.df.get('issue_text', '')
        })

        # Get misclassifications
        misclassifications = errors[errors['is_correct'] == False]

        # Per-class error analysis
        per_class_errors = {}
        for category in errors['actual'].unique():
            cat_errors = misclassifications[misclassifications['actual'] == category]
            if len(cat_errors) > 0:
                # Most common misclassifications for this category
                misclassified_as = cat_errors['predicted'].value_counts().to_dict()
                per_class_errors[category] = {
                    'total_samples': len(errors[errors['actual'] == category]),
                    'correct_predictions': len(cat_errors[cat_errors['is_correct'] == True]),
                    'misclassified_count': len(cat_errors),
                    'error_rate': len(cat_errors) / max(len(errors[errors['actual'] == category]), 1),
                    'misclassified_as': misclassified_as,
                    'sample_texts': cat_errors['issue_text'].head(3).tolist() if 'issue_text' in cat_errors else []
                }

        # Top confusion pairs (actual -> predicted)
        confusion_pairs = {}
        for _, row in misclassifications.iterrows():
            pair = f"{row['actual']} -> {row['predicted']}"
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1

        # Sort by count
        sorted_confusion_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:20]

        return {
            'accuracy': accuracy,
            'total_samples': len(self.y_test),
            'correct_predictions': int((self.y_test == self.y_pred).sum()),
            'misclassified_count': int((self.y_test != self.y_pred).sum()),
            'per_class_errors': per_class_errors,
            'top_confusion_pairs': dict(sorted_confusion_pairs),
            'misclassification_samples': misclassifications[['actual', 'predicted', 'issue_text']].to_dict('records')[:100]
        }

    def get_category_metrics(self) -> Dict:
        """
        Get detailed metrics per category.

        Returns:
            Dictionary with per-category precision, recall, F1
        """
        if self.y_pred is None:
            self.predict()

        if self.y_test is None:
            self.load_test_data()

        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_test, self.y_pred, average=None, zero_division=0
        )

        classes = sorted(self.df['category'].unique())

        metrics = {}
        for i, cls in enumerate(classes):
            metrics[cls] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'support': int(support[i])
            }

        return metrics

    def get_uncertain_predictions(self, threshold: float = 0.6) -> List[Dict]:
        """
        Find predictions with low confidence (high uncertainty).

        Args:
            threshold: Confidence threshold below which predictions are uncertain

        Returns:
            List of uncertain predictions with their probabilities
        """
        if self.y_pred is None:
            self.predict()

        # Get prediction probabilities
        y_proba = self.model.predict_proba(self.X_test)

        uncertainties = []
        for i, (actual, pred, proba) in enumerate(zip(self.y_test, self.y_pred, y_proba)):
            max_prob = proba.max()
            if max_prob < threshold:
                uncertainties.append({
                    'index': int(i),
                    'actual': str(actual),
                    'predicted': str(pred),
                    'confidence': float(max_prob),
                    'probabilities': {self.df['category'].unique()[j]: float(p) for j, p in enumerate(proba) if j < len(self.df['category'].unique())},
                    'issue_text': self.df['model_text'].iloc[i] if 'model_text' in self.df.columns else ''
                })

        return sorted(uncertainties, key=lambda x: x['confidence'])


class DashboardDataGenerator:
    """
    Generates data structures for the error analysis dashboard.
    """

    def __init__(self, analyzer: ErrorAnalyzer):
        """
        Initialize with an ErrorAnalyzer instance.

        Args:
            analyzer: ErrorAnalyzer instance
        """
        self.analyzer = analyzer

    def generate_dashboard_data(self) -> Dict:
        """
        Generate complete dashboard data.

        Returns:
            Dictionary with all data needed for dashboard
        """
        # Get basic metrics
        error_analysis = self.analyzer.get_error_analysis()
        category_metrics = self.analyzer.get_category_metrics()
        classification_report = self.analyzer.get_classification_report()

        # Generate confusion matrix data
        cm = self.analyzer.generate_confusion_matrix()
        classes = sorted(self.analyzer.df['category'].unique())

        # Format confusion matrix for frontend
        confusion_matrix_data = {
            'matrix': cm.tolist(),
            'labels': classes,
            'normalized': (cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]).tolist()
        }

        # Get uncertain predictions
        uncertain = self.analyzer.get_uncertain_predictions(threshold=0.7)

        dashboard_data = {
            'summary': {
                'accuracy': error_analysis['accuracy'],
                'total_samples': error_analysis['total_samples'],
                'correct_predictions': error_analysis['correct_predictions'],
                'misclassified_count': error_analysis['misclassified_count'],
                'error_rate': error_analysis['misclassified_count'] / max(error_analysis['total_samples'], 1),
                'generated_at': datetime.now().isoformat()
            },
            'confusion_matrix': confusion_matrix_data,
            'category_metrics': category_metrics,
            'classification_report': classification_report,
            'top_confusion_pairs': error_analysis['top_confusion_pairs'],
            'misclassifications_by_category': error_analysis['per_class_errors'],
            'uncertain_predictions': uncertain,
            'model_info': self.analyzer.get_model_info() if hasattr(self.analyzer, 'get_model_info') else {}
        }

        return dashboard_data

    def save_dashboard_data(self, output_path: str = None) -> str:
        """
        Save dashboard data to JSON file.

        Args:
            output_path: Path to save the data (optional)

        Returns:
            Path to saved file
        """
        if output_path is None:
            output_path = str(ARTIFACTS_DIR / 'dashboard_data.json')

        data = self.generate_dashboard_data()

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

        return output_path


def get_error_analyzer(model_path: str = None, vectorizer_path: str = None) -> ErrorAnalyzer:
    """
    Convenience function to get an ErrorAnalyzer instance.

    Args:
        model_path: Path to model artifact (optional)
        vectorizer_path: Path to vectorizer artifact (optional)

    Returns:
        ErrorAnalyzer instance
    """
    analyzer = ErrorAnalyzer()
    return analyzer


def generate_error_analysis_report(output_path: str = None) -> Dict:
    """
    Generate and optionally save a complete error analysis report.

    Args:
        output_path: Path to save JSON report (optional)

    Returns:
        Dictionary with error analysis results
    """
    analyzer = ErrorAnalyzer()
    analyzer.load_test_data()
    analyzer.predict()

    generator = DashboardDataGenerator(analyzer)
    dashboard_data = generator.generate_dashboard_data()

    if output_path:
        generator.save_dashboard_data(output_path)

    return dashboard_data


# Test function
def test_error_analysis():
    """Test the error analysis module."""
    print("Testing error analysis module...")

    try:
        analyzer = ErrorAnalyzer()
        analyzer.load_test_data()
        analyzer.predict()

        cm = analyzer.generate_confusion_matrix()
        print(f"\nConfusion matrix shape: {cm.shape}")

        report = analyzer.get_classification_report()
        accuracy = report.get('accuracy', 0)
        print(f"Accuracy: {accuracy:.4f}")

        errors = analyzer.get_error_analysis()
        print(f"Error rate: {errors['misclassified_count']}/{errors['total_samples']}")
        print(f"Top confusion pairs: {errors['top_confusion_pairs'][:3]}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    test_error_analysis()