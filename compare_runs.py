#!/usr/bin/env python3
"""
Day 4: Experiment Comparison Module for Smart Support Ticket Classifier

Compares experiment records from reports/experiments.json, identifies the best
performing run, and displays a summary of all valid experiments.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional


PROJECT_ROOT = Path(__file__).parent
EXPERIMENTS_PATH = PROJECT_ROOT / "reports" / "experiments.json"


def load_experiments(experiment_path: Path = EXPERIMENTS_PATH) -> List[Dict[str, Any]]:
    """
    Load experiment records from the experiments JSON file.

    Args:
        experiment_path: Path to experiments.json

    Returns:
        List of experiment record dictionaries
    """
    if not experiment_path.exists():
        print(f"No experiments file found at: {experiment_path}")
        return []

    try:
        with open(experiment_path, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Error reading experiments file: {e}")
        return []

    if not isinstance(data, list):
        print("Experiments file does not contain a valid list.")
        return [data] if isinstance(data, dict) else []

    return data


def is_valid_experiment(record: Dict[str, Any]) -> bool:
    """
    Check if an experiment record has valid, required metrics.

    A valid record must have:
    - 'metrics' key present
    - 'accuracy' within metrics
    - 'macro_f1' within metrics

    Args:
        record: Experiment record dictionary

    Returns:
        True if the record is valid, False otherwise
    """
    if not isinstance(record, dict):
        return False

    metrics = record.get('metrics')
    if not isinstance(metrics, dict):
        return False

    required_keys = ['accuracy', 'macro_f1', 'macro_precision', 'macro_recall']
    for key in required_keys:
        if key not in metrics:
            return False
        # Check that the value is a valid number (not None, not NaN)
        val = metrics[key]
        if val is None:
            return False
        try:
            float(val)
        except (ValueError, TypeError):
            return False

    # Ensure required run-level fields exist
    required_run_keys = ['run_id', 'algorithm']
    for key in required_run_keys:
        if key not in record or record[key] is None:
            return False

    return True


def extract_metrics(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Extract metrics from a valid experiment record.

    Args:
        record: A valid experiment record dictionary

    Returns:
        Dictionary with extracted metrics, or None if invalid
    """
    if not is_valid_experiment(record):
        return None

    metrics = record['metrics']
    return {
        'run_id': record.get('run_id', 'unknown'),
        'timestamp': record.get('timestamp', 'unknown'),
        'algorithm': record.get('algorithm', 'unknown'),
        'accuracy': float(metrics['accuracy']),
        'macro_precision': float(metrics['macro_precision']),
        'macro_recall': float(metrics['macro_recall']),
        'macro_f1': float(metrics['macro_f1']),
        'per_class': metrics.get('per_class', None),
        'dataset_size': record.get('dataset_size', None),
        'threshold': record.get('threshold', None),
    }


def compare_runs(
    experiment_path: Path = EXPERIMENTS_PATH,
    min_valid: int = 2
) -> Optional[List[Dict[str, Any]]]:
    """
    Compare experiment records and display a summary.

    Reads experiment records from the JSON file, validates them, sorts by
    macro_f1 descending, and displays a comparison. Requires at least
    min_valid valid experiment records.

    Args:
        experiment_path: Path to experiments.json
        min_valid: Minimum number of valid experiments required

    Returns:
        List of validated experiment dicts sorted by macro_f1 descending,
        or None if insufficient valid records.
    """
    # Load all experiment records
    raw_records = load_experiments(experiment_path)

    if not raw_records:
        print("No experiment records found.")
        return None

    # Validate and extract metrics from each record
    valid_experiments = []
    for record in raw_records:
        metrics = extract_metrics(record)
        if metrics is not None:
            valid_experiments.append(metrics)

    # Check minimum valid records requirement
    if len(valid_experiments) < min_valid:
        print(f"Insufficient valid experiment records: {len(valid_experiments)} found, "
              f"requires at least {min_valid}.")
        print("Valid experiments require: run_id, algorithm, and metrics "
              "(accuracy, macro_precision, macro_recall, macro_f1).")
        return None

    # Sort by macro_f1 descending
    valid_experiments.sort(key=lambda x: x['macro_f1'], reverse=True)

    return valid_experiments


def display_comparison(
    experiments: List[Dict[str, Any]],
    show_per_class: bool = True
) -> None:
    """
    Display a formatted comparison of experiment records.

    Args:
        experiments: List of validated experiment dicts sorted by macro_f1 descending
        show_per_class: Whether to include per-class F1 comparison if available
    """
    print("=" * 70)
    print("Experiment Comparison Summary")
    print("=" * 70)

    # Header
    header = f"{'Run ID':<25} {'Timestamp':<30} {'Algorithm':<15} "
    header += f"{'Acc':>6} {'P':>7} {'R':>7} {'F1':>7}"
    print(header)
    print("-" * 70)

    # Display each experiment
    for i, exp in enumerate(experiments):
        per_class_str = ""
        if show_per_class and exp.get('per_class'):
            # Show top 3 per-class F1 scores
            per_class = exp['per_class']
            if per_class:
                sorted_classes = sorted(per_class.items(), key=lambda x: x[1].get('f1_score', 0), reverse=True)[:3]
                per_class_names = [c[0] for c in sorted_classes]
                per_class_f1 = [f"{c[1].get('f1_score', 0):.3f}" for c in sorted_classes]
                per_class_str = f" F1: {', '.join(per_class_f1)} ({', '.join(per_class_names)})"

        row = f"{exp['run_id']:<25} {exp['timestamp']:<30} {exp['algorithm']:<15} "
        row += f"{exp['accuracy']:>6.3f} {exp['macro_precision']:>7.3f} "
        row += f"{exp['macro_recall']:>7.3f} {exp['macro_f1']:>7.3f}"
        print(row + per_class_str)

    # Best-performing run
    best = experiments[0]
    print("-" * 70)
    print(f"Best performing run: {best['run_id']}")
    print(f"  Algorithm: {best['algorithm']}")
    print(f"  Macro F1: {best['macro_f1']:.4f}")
    print(f"  Macro Precision: {best['macro_precision']:.4f}")
    print(f"  Macro Recall: {best['macro_recall']:.4f}")
    print(f"  Accuracy: {best['accuracy']:.4f}")

    # Summary
    print("-" * 70)
    print(f"Total valid experiments: {len(experiments)}")
    print(f"Best macro F1: {best['macro_f1']:.4f}")
    print(f"Worst macro F1: {experiments[-1]['macro_f1']:.4f}")
    print(f"Macro F1 range: {best['macro_f1'] - experiments[-1]['macro_f1']:.4f}")
    print("=" * 70)


def main() -> None:
    """Main entry point for the comparison script."""
    experiments = compare_runs(min_valid=2)

    if experiments is None:
        sys.exit(1)

    display_comparison(experiments, show_per_class=True)


if __name__ == "__main__":
    main()