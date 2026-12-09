#!/usr/bin/env python3
"""
Day 4: Model Evaluation Module for Smart Support Ticket Classifier

Provides comprehensive model evaluation including metrics, confusion matrix,
and experiment tracking integration.
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

from sklearn.metrics import classification_report, confusion_matrix as sk_confusion_matrix, \
    precision_recall_fscore_support, accuracy_score

# Project paths
PROJECT_ROOT = Path(__file__).parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


def ensure_reports_dir() -> Path:
    """Ensure the reports directory exists."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return REPORTS_DIR


def load_classes() -> list:
    """Load category classes from artifacts."""
    classes_path = ARTIFACTS_DIR / "classes.json"
    if classes_path.exists():
        with open(classes_path, 'r') as f:
            return json.load(f)
    return []


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    category_names: list = None
) -> Dict[str, Any]:
    """
    Evaluate model performance and return comprehensive metrics.

    Args:
        model: Trained sklearn classifier
        X_test: Test feature matrix
        y_test: True test labels
        category_names: List of category names for reporting

    Returns:
        Dictionary with evaluation metrics
    """
    if category_names is None:
        category_names = load_classes()

    y_pred = model.predict(X_test)

    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)

    # Classification report with zero_division handling
    report = classification_report(
        y_test, y_pred,
        target_names=category_names,
        output_dict=True,
        zero_division=0
    )

    # Confusion matrix
    cm = sk_confusion_matrix(y_test, y_pred, labels=category_names)

    # Per-class precision, recall, F1, support
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=category_names, zero_division=0
    )

    # Macro averages
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)

    # Per-class metrics dictionary
    per_class = {}
    for i, cls in enumerate(category_names):
        per_class[cls] = {
            'precision': round(float(precision[i]), 4),
            'recall': round(float(recall[i]), 4),
            'f1_score': round(float(f1[i]), 4),
            'support': int(support[i])
        }

    results = {
        'accuracy': round(float(accuracy), 4),
        'macro_avg': {
            'precision': round(float(macro_precision), 4),
            'recall': round(float(macro_recall), 4),
            'f1_score': round(float(macro_f1), 4)
        },
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'category_names': category_names,
        'total_samples': len(y_test),
        'correct_predictions': int((y_pred == y_test).sum()),
        'misclassified': int((y_pred != y_test).sum())
    }

    return results


def save_metrics(
    metrics: Dict[str, Any],
    metrics_path: str = "reports/metrics_latest.json"
) -> Path:
    """
    Save evaluation metrics to JSON file.

    Args:
        metrics: Metrics dictionary from evaluate_model()
        metrics_path: Path to save metrics (relative to project root)

    Returns:
        Path to saved file
    """
    path = ensure_reports_dir() / Path(metrics_path).name
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    return path


def save_confusion_matrix(
    cm: list,
    labels: list,
    path: str = "reports/confusion_matrix.json"
) -> Path:
    """
    Save confusion matrix to JSON file.

    Args:
        cm: Confusion matrix as list of lists
        labels: Category label names
        path: Path to save confusion matrix

    Returns:
        Path to saved file
    """
    path = ensure_reports_dir() / Path(path).name
    data = {
        'matrix': cm,
        'labels': labels,
        'generated_at': datetime.utcnow().isoformat() + 'Z'
    }
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    return path


def append_experiment(
    experiment_path: str,
    record: Dict[str, Any]
) -> Path:
    """
    Append a new experiment record to the experiment log.

    Uses append-if-exists-or-create strategy: reads existing records,
    adds the new record, and writes back - never overwrites earlier runs.

    Args:
        experiment_path: Path to experiments JSON file
        record: Experiment record dictionary to append

    Returns:
        Path to updated experiments file
    """
    path = ensure_reports_dir() / Path(experiment_path).name

    # Read existing records
    existing_records = []
    if path.exists():
        try:
            with open(path, 'r') as f:
                existing_records = json.load(f)
            if not isinstance(existing_records, list):
                existing_records = [existing_records]
        except (json.JSONDecodeError, ValueError):
            existing_records = []

    # Append new record
    existing_records.append(record)

    # Write back - never overwrites earlier records
    with open(path, 'w') as f:
        json.dump(existing_records, f, indent=2, default=str)

    return path


def generate_full_evaluation_report(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    category_names: list = None
) -> Dict[str, Any]:
    """
    Generate a complete evaluation report including all metrics.

    Args:
        model: Trained classifier
        X_test: Test features
        y_test: True test labels
        category_names: Category name list

    Returns:
        Complete evaluation report dictionary
    """
    if category_names is None:
        category_names = load_classes()

    metrics = evaluate_model(model, X_test, y_test, category_names)

    # Add metadata
    report = {
        'generated_at': datetime.utcnow().isoformat() + 'Z',
        'model_info': {
            'num_classes': len(category_names),
            'category_names': category_names
        },
        'evaluation': metrics
    }

    return report


def print_evaluation_summary(metrics: Dict[str, Any]) -> None:
    """
    Print a human-readable summary of evaluation metrics.

    Args:
        metrics: Metrics dictionary from evaluate_model()
    """
    print("=" * 60)
    print("Model Evaluation Summary")
    print("=" * 60)
    print(f"\nOverall Accuracy: {metrics['accuracy']:.4f}")
    print(f"\nMacro-Averaged Metrics:")
    print(f"  Precision: {metrics['macro_avg']['precision']:.4f}")
    print(f"  Recall: {metrics['macro_avg']['recall']:.4f}")
    print(f"  F1-Score: {metrics['macro_avg']['f1_score']:.4f}")

    print(f"\nPer-Class Metrics:")
    print(f"{'Class':<15} {'P':>6} {'R':>6} {'F1':>6} {'Support':>8}")
    print("-" * 42)
    for cls_name, cls_metrics in metrics['per_class'].items():
        print(f"{cls_name:<15} {cls_metrics['precision']:>6.2f} "
              f"{cls_metrics['recall']:>6.2f} {cls_metrics['f1_score']:>6.2f} "
              f"{cls_metrics['support']:>8}")

    print(f"\nConfusion Matrix:")
    cm = metrics['confusion_matrix']
    labels = metrics['category_names']
    # Print header
    header = "      " + " ".join(f"{l:>10}" for l in labels)
    print(header)
    for i, row in enumerate(cm):
        row_str = f"{labels[i]:<6} " + " ".join(f"{v:>10}" for v in row)
        print(row_str)

    print(f"\nTotal: {metrics['total_samples']} samples")
    print(f"Correct: {metrics['correct_predictions']}")
    print(f"Misclassified: {metrics['misclassified']}")
    print("=" * 60)


if __name__ == "__main__":
    # Example usage when run standalone
    from train_model import train_pipeline, load_processed_data

    data_path = "data/processed_tickets.csv"
    print(f"Loading data from: {data_path}")
    df = load_processed_data(data_path)
    categories = df['category'].unique()
    category_names = sorted(categories.tolist())
    print(f"Categories: {category_names}")

    # Quick train-test split for evaluation
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB

    X = df['model_text'].values
    y = df['category'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Vectorize
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_tfidf, y_train)

    # Evaluate
    print("\nEvaluating model...")
    results = evaluate_model(model, X_test_tfidf, y_test, category_names)

    # Save reports
    reports_dir = ensure_reports_dir()
    metrics_path = save_metrics(results, "reports/metrics_latest.json")
    cm_path = save_confusion_matrix(
        results['confusion_matrix'],
        results['category_names'],
        "reports/confusion_matrix.json"
    )

    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {cm_path}")

    # Print summary
    print_evaluation_summary(results)