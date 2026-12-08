"""
Data Preprocessing Pipeline for Smart Support Ticket Classifier
Day 2: Data cleaning, transformation, and feature engineering
"""

import pandas as pd
from pathlib import Path
import re
import warnings

warnings.filterwarnings('ignore')

# Configuration
URGENT_KEYWORDS = ['urgent', 'asap', 'down', 'error', 'failed', 'issue', 'bug', 'critical', 'important']

# Required columns for processed output
REQUIRED_COLUMNS = ['ticket_id', 'subject', 'description', 'priority', 'channel', 'category']


def load_and_validate_csv(file_path: str) -> pd.DataFrame:
    """
    Load CSV file and validate required columns exist.

    Args:
        file_path: Path to the CSV file

    Returns:
        DataFrame with validation checks passed
    """
    df = pd.read_csv(file_path)
    required_cols = ['ticket_id', 'subject', 'description', 'priority', 'channel', 'category']

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    return df


def clean_text(text: str) -> str:
    """
    Clean text by lowercasing, trimming, and removing special characters.

    Args:
        text: Input text string

    Returns:
        Cleaned text string
    """
    if pd.isna(text) or text is None:
        return ""

    text = str(text).strip()
    text = text.lower()
    # Remove special characters but keep spaces and alphanumeric
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def create_model_text(row: pd.Series) -> str:
    """
    Combine subject and description into a single model_text field.

    Args:
        row: DataFrame row containing subject and description

    Returns:
        Combined text string
    """
    subject = clean_text(row['subject']) if pd.notna(row['subject']) else ""
    description = clean_text(row['description']) if pd.notna(row['description']) else ""

    combined = f"{subject} {description}".strip()
    return combined


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the DataFrame.
    - Fill missing priority with 'medium'
    - Fill missing channel with 'portal'
    - Drop rows with empty subject or description after cleaning

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with missing values handled
    """
    df = df.copy()

    # Fill missing priority with 'medium'
    df['priority'] = df['priority'].fillna('medium')

    # Fill missing channel with 'portal'
    df['channel'] = df['channel'].fillna('portal')

    # Drop rows with empty subject or description (after stripping)
    df['subject_clean'] = df['subject'].fillna('').str.strip()
    df['description_clean'] = df['description'].fillna('').str.strip()

    df = df[(df['subject_clean'] != '') & (df['description_clean'] != '')]
    df = df.drop(columns=['subject_clean', 'description_clean'])

    return df.reset_index(drop=True)


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive additional features from the text data.
    - text_length: character count of model_text
    - word_count: number of words in model_text
    - has_urgent_words: boolean flag for presence of urgent keywords

    Args:
        df: DataFrame with model_text column

    Returns:
        DataFrame with additional feature columns
    """
    df = df.copy()

    # Calculate text_length (character count of model_text)
    df["text_length"] = df["model_text"].apply(len)

    # Calculate word_count
    df["word_count"] = df["model_text"].apply(lambda x: len(x.split()) if x else 0)

    # Check for urgent keywords in model_text BEFORE cleaning
    # (clean_text removes some urgent keywords like 'error', 'failed', etc.)
    def check_urgent_words(text: str) -> bool:
        if pd.isna(text):
            return False
        text_lower = str(text).lower()
        return any(keyword in text_lower for keyword in URGENT_KEYWORDS)

    # Add has_urgent_words first, then text metrics
    df["has_urgent_words"] = df["model_text"].apply(check_urgent_words)

    return df


def preprocess_pipeline(raw_csv_path: str, output_csv_path: str = None) -> pd.DataFrame:
    """
    Complete preprocessing pipeline.

    Args:
        raw_csv_path: Path to raw tickets CSV
        output_csv_path: Optional path to save processed CSV

    Returns:
        Processed DataFrame
    """
    # Load data
    df = load_and_validate_csv(raw_csv_path)
    print(f"Loaded {len(df)} tickets from {raw_csv_path}")

    # Handle missing values
    df = handle_missing_values(df)
    print(f"After handling missing values: {len(df)} tickets")

    # Create model_text
    df['model_text'] = df.apply(create_model_text, axis=1)

    # Derive features
    df = derive_features(df)

    # Select and order output columns
    output_columns = REQUIRED_COLUMNS + ['model_text', 'text_length', 'word_count', 'has_urgent_words']
    df = df[output_columns]

    # Save if output path provided
    if output_csv_path:
        df.to_csv(output_csv_path, index=False)
        print(f"Saved {len(df)} processed tickets to {output_csv_path}")

    return df


if __name__ == "__main__":
    # Define paths
    BASE_DIR = Path(__file__).resolve().parent
    RAW_CSV_FILE = BASE_DIR / "data" / "raw_tickets.csv"
    PROCESSED_CSV_FILE = BASE_DIR / "data" / "processed_tickets.csv"

    # Run pipeline
    result = preprocess_pipeline(str(RAW_CSV_FILE), str(PROCESSED_CSV_FILE))
    print(f"\nPreprocessing complete. Output shape: {result.shape}")
    print(f"Columns: {list(result.columns)}")