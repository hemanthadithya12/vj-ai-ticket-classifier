#!/usr/bin/env python3
"""
Day 3: Baseline ML Training Script for Smart Support Ticket Classifier

This script trains a lightweight text classification model using the processed
support ticket data. It implements:
- TF-IDF text vectorization
- Multinomial Naive Bayes classifier (lightweight and deterministic)
- Train/test split with evaluation metrics
- Model and vectorizer persistence for inference
- Model evaluation and experiment tracking (Day 4)

Usage:
    python train_model.py [--data-path PATH] [--model-dir DIR]

Default paths:
    Data: data/processed_tickets.csv
    Model output: artifacts/
"""

import argparse
import pickle
import json
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, Any

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Import evaluation module for Day 4 integration
from evaluation import evaluate_model, save_metrics, save_confusion_matrix, \
    append_experiment, generate_full_evaluation_report, ensure_reports_dir

# Category mapping to reduce high-cardinality classes with single samples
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

def load_processed_data(data_path: str) -> pd.DataFrame:
    """
    Load preprocessed ticket data from CSV.

    Args:
        data_path: Path to processed_tickets.csv

    Returns:
        DataFrame with ticket data including 'model_text' and 'category' columns
    """
    df = pd.read_csv(data_path)

    # Validate required columns
    required_cols = ['model_text', 'category']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Clean any NaN values
    df = df.dropna(subset=['model_text', 'category'])
    df['model_text'] = df['model_text'].astype(str)
    df['category'] = df['category'].astype(str)

    # Apply category mapping to ensure enough samples per class for stratified split
    print(f"      Mapping {len(df['category'].unique())} fine-grained categories to broad categories...")
    df['category'] = df['category'].str.lower().map(lambda x: CATEGORY_MAPPING.get(x, 'General'))

    return df


def prepare_features(
    texts: pd.Series,
    vectorizer: TfidfVectorizer = None,
    fit: bool = True,
    max_features: int = 1000,
    ngram_range: Tuple[int, int] = (1, 2)
) -> Tuple[np.ndarray, TfidfVectorizer]:
    """
    Convert text to TF-IDF features.

    Args:
        texts: Series of text strings
        vectorizer: Existing vectorizer or None to create new one
        fit: Whether to fit the vectorizer (True for training, False for inference)
        max_features: Maximum vocabulary size
        ngram_range: Range of n-grams to extract

    Returns:
        Tuple of (feature matrix, fitted vectorizer)
    """
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=1,
            max_df=0.95,
            sublinear_tf=True
        )

    if fit:
        X = vectorizer.fit_transform(texts)
    else:
        X = vectorizer.transform(texts)

    return X, vectorizer


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classifier_type: str = 'nb'
):
    """
    Train a text classifier.

    Args:
        X_train: Training feature matrix
        y_train: Training labels
        classifier_type: 'nb' for Naive Bayes, 'lr' for Logistic Regression

    Returns:
        Trained classifier
    """
    if classifier_type == 'nb':
        # Multinomial Naive Bayes - lightweight and works well for text
        clf = MultinomialNB(alpha=0.1, fit_prior=True)
    elif classifier_type == 'lr':
        # Logistic Regression - slightly more accurate, slightly heavier
        clf = LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight='balanced',
            random_state=42,
            solver='lbfgs'
        )
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")

    clf.fit(X_train, y_train)
    return clf


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    category_names: list = None
) -> Dict[str, Any]:
    """
    Evaluate model performance and return metrics.

    Args:
        model: Trained classifier
        X_test: Test feature matrix
        y_test: Test labels
        category_names: List of category names for classification report

    Returns:
        Dictionary with evaluation metrics
    """
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    # Using zero_division=0 to handle cases where some classes might not be present in test set
    report = classification_report(y_test, y_pred, target_names=category_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    # Calculate per-class metrics
    # Extract macro avg from sklearn classification report
    macro_avg = report.get('macro avg', {})
    results = {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'macro_avg': {
            'precision': float(macro_avg.get('precision', 0)),
            'recall': float(macro_avg.get('recall', 0)),
            'f1_score': float(macro_avg.get('f1-score', 0))
        },
        'predictions_correct': int((y_pred == y_test).sum()),
        'total_predictions': len(y_test)
    }

    return results


def save_artifacts(
    model,
    vectorizer: TfidfVectorizer,
    label_encoder,
    output_dir: str
) -> None:
    """
    Save trained model, vectorizer, and label encoder to disk.

    Args:
        model: Trained classifier
        vectorizer: Fitted TfidfVectorizer
        label_encoder: Fitted LabelEncoder or classes_ array
        output_dir: Directory to save artifacts
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = output_path / 'trained_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved model to: {model_path}")

    # Save vectorizer
    vectorizer_path = output_path / 'vectorizer.pkl'
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Saved vectorizer to: {vectorizer_path}")

    # Save label encoder (classes_)
    classes_path = output_path / 'classes.json'
    with open(classes_path, 'w') as f:
        json.dump(label_encoder.tolist() if hasattr(label_encoder, 'tolist') else list(label_encoder), f)
    print(f"Saved classes to: {classes_path}")


def train_pipeline(
    data_path: str,
    model_dir: str,
    test_size: float = 0.2,
    random_state: int = 42,
    classifier_type: str = 'nb'
) -> Dict[str, Any]:
    """
    Complete training pipeline.

    Args:
        data_path: Path to processed tickets CSV
        model_dir: Directory to save models
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
        classifier_type: 'nb' or 'lr'

    Returns:
        Training results dictionary
    """
    print("=" * 60)
    print("Smart Support Ticket Classifier - Model Training")
    print("=" * 60)

    # Step 1: Load data
    print(f"\n[1/6] Loading data from: {data_path}")
    df = load_processed_data(data_path)
    print(f"      Loaded {len(df)} tickets")

    # Step 2: Get unique categories
    categories = df['category'].unique()
    category_names = sorted(categories.tolist())
    print(f"      Found {len(category_names)} categories: {category_names}")

    # Step 3: Split data
    print(f"\n[2/6] Splitting data (test_size={test_size})")
    X = df['model_text'].values
    y = df['category'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"      Training samples: {len(X_train)}")
    print(f"      Test samples: {len(X_test)}")

    # Step 4: Prepare features
    print(f"\n[3/6] Converting text to TF-IDF features")
    X_train_tfidf, vectorizer = prepare_features(X_train, fit=True)
    X_test_tfidf, _ = prepare_features(X_test, vectorizer=vectorizer, fit=False)
    print(f"      Feature matrix shape: {X_train_tfidf.shape}")
    print(f"      Vocabulary size: {len(vectorizer.vocabulary_)}")

    # Step 5: Train model
    print(f"\n[4/6] Training {classifier_type.upper()} classifier")
    model = train_classifier(X_train_tfidf, y_train, classifier_type)
    print(f"      Model training complete")

    # Step 6: Evaluate
    print(f"\n[5/6] Evaluating model")
    results = evaluate_model(model, X_test_tfidf, y_test, category_names)

    print(f"\n      ACCURACY: {results['accuracy']:.4f} ({results['predictions_correct']}/{results['total_predictions']} correct)")

    # Print classification report
    print("\n      CLASSIFICATION REPORT:")
    print("-" * 40)
    report_df = pd.DataFrame(results['classification_report']).T
    for idx in report_df.index:
        if idx not in ['accuracy', 'macro avg', 'weighted avg']:
            row = report_df.loc[idx]
            print(f"      {idx}: P={row['precision']:.2f} R={row['recall']:.2f} F1={row['f1-score']:.2f}")

    # Save artifacts
    print(f"\n[6/6] Saving model artifacts to: {model_dir}")
    save_artifacts(model, vectorizer, model.classes_, model_dir)

    # Generate and save evaluation reports (Day 4)
    print("\n[7/7] Generating evaluation reports...")
    reports_dir = ensure_reports_dir()

    # Save metrics_latest.json
    metrics_path = save_metrics(results, "reports/metrics_latest.json")
    print(f"Saved metrics to: {metrics_path}")

    # Save confusion_matrix.json
    cm_path = save_confusion_matrix(
        results['confusion_matrix'],
        category_names,
        "reports/confusion_matrix.json"
    )
    print(f"Saved confusion matrix to: {cm_path}")

    # Append experiment record to experiments.json
    experiment_record = {
        'run_id': f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'algorithm': f"{classifier_type.upper()}_NB" if classifier_type == 'nb' else "LOGISTIC_REGRESSION",
        'preprocessing_summary': f"TF-IDF max_features=1000, ngram_range=(1,2), {len(df)} tickets mapped to {len(category_names)} broad categories",
        'threshold': 0.5,  # Default threshold for reference
        'dataset_size': len(df),
        'metrics': {
            'accuracy': results['accuracy'],
            'macro_f1': results['macro_avg']['f1_score'],
            'macro_precision': results['macro_avg']['precision'],
            'macro_recall': results['macro_avg']['recall']
        }
    }

    experiments_path = append_experiment("reports/experiments.json", experiment_record)
    print(f"Appended experiment record to: {experiments_path}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)

    return {
        'accuracy': results['accuracy'],
        'categories': category_names,
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'vocabulary_size': len(vectorizer.vocabulary_),
        'model_path': str(Path(model_dir) / 'trained_model.pkl'),
        'vectorizer_path': str(Path(model_dir) / 'vectorizer.pkl')
    }


def main():
    parser = argparse.ArgumentParser(description='Train ticket classification model')
    parser.add_argument('--data-path', type=str, default='data/processed_tickets.csv',
                        help='Path to processed tickets CSV')
    parser.add_argument('--model-dir', type=str, default='artifacts',
                        help='Directory to save model artifacts')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Fraction of data for testing')
    parser.add_argument('--classifier', type=str, choices=['nb', 'lr'], default='nb',
                        help='Classifier type: nb (Naive Bayes) or lr (Logistic Regression)')

    args = parser.parse_args()

    # Resolve paths relative to script location
    base_dir = Path(__file__).parent
    data_path = base_dir / args.data_path
    model_dir = base_dir / args.model_dir

    # Run training
    results = train_pipeline(
        str(data_path),
        str(model_dir),
        args.test_size,
        classifier_type=args.classifier
    )

    print(f"\nResults: {json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()
