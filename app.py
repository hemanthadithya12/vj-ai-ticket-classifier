"""
Smart Support Ticket Classifier - Day 2
FastAPI application with preprocessing pipeline and ticket preview endpoint
"""

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
from pathlib import Path
import uvicorn

# Import preprocessing pipeline
from preprocess import preprocess_pipeline


# Initialize FastAPI app
app = FastAPI(
    title="Smart Support Ticket Classifier",
    description="AI-powered customer support ticket triage system with text preprocessing",
    version="2.0.0"
)

# Define paths
BASE_DIR = Path(__file__).resolve().parent
RAW_CSV_FILE = BASE_DIR / "data" / "tickets.csv"
PROCESSED_CSV_FILE = BASE_DIR / "data" / "processed_tickets.csv"

# Global DataFrame for processed tickets
processed_df = None


def load_processed_data() -> pd.DataFrame:
    """
    Load or regenerate processed tickets data.

    Returns:
        DataFrame with processed tickets
    """
    global processed_df

    if processed_df is None:
        # Check if processed file exists
        if PROCESSED_CSV_FILE.exists():
            processed_df = pd.read_csv(PROCESSED_CSV_FILE)
        else:
            # Generate processed data from raw data
            raw_path = BASE_DIR / "data" / "raw_tickets.csv"
            if raw_path.exists():
                processed_df = preprocess_pipeline(str(raw_path), str(PROCESSED_CSV_FILE))
            else:
                processed_df = pd.DataFrame()

    return processed_df


@app.get("/health")
def health_check():
    """
    Health check endpoint - returns service status.
    """
    df = load_processed_data()
    return {
        "message": "Smart Support Ticket Classifier API is running",
        "total_tickets": len(df)
    }


@app.get("/tickets")
def get_all_tickets():
    """
    Return all processed support tickets as JSON.
    """
    df = load_processed_data()
    if df.empty:
        return []
    tickets = df.to_dict(orient='records')
    return tickets


@app.get("/tickets/preview")
def get_tickets_preview(limit: int = 10):
    """
    Return a preview of processed tickets (first N records).

    Args:
        limit: Number of tickets to return (default: 10, max: 20)

    Returns:
        List of processed ticket dictionaries
    """
    df = load_processed_data()

    if df.empty:
        return {
            "error": "No tickets available",
            "tickets": [],
            "count": 0
        }

    # Limit to reasonable number
    limit = min(max(1, limit), 20)

    # Get first N tickets
    preview_df = df.head(limit)
    tickets = preview_df.to_dict(orient='records')

    return {
        "tickets": tickets,
        "count": len(tickets),
        "total_available": len(df),
        "message": f"Showing first {len(tickets)} of {len(df)} processed tickets"
    }


@app.get("/tickets/{ticket_id}")
def get_ticket_by_id(ticket_id: int):
    """
    Return a single ticket by ticket_id.

    Args:
        ticket_id: The ticket ID to look up

    Returns:
        Single ticket dictionary
    """
    df = load_processed_data()

    if df.empty:
        raise HTTPException(status_code=404, detail="No tickets available")

    # Look up by ticket_id
    ticket = df[df['ticket_id'] == ticket_id]

    if ticket.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket with id {ticket_id} not found"
        )

    return ticket.iloc[0].to_dict()


@app.get("/stats")
def get_statistics():
    """
    Return preprocessing statistics.
    """
    df = load_processed_data()

    if df.empty:
        return {"error": "No data available"}

    stats = {
        "total_tickets": len(df),
        "average_text_length": df['text_length'].mean() if 'text_length' in df.columns else None,
        "average_word_count": df['word_count'].mean() if 'word_count' in df.columns else None,
        "tickets_with_urgent_words": df['has_urgent_words'].sum() if 'has_urgent_words' in df.columns else None,
        "priority_distribution": df['priority'].value_counts().to_dict() if 'priority' in df.columns else None,
        "columns": list(df.columns)
    }

    return stats


# Test the API using FastAPI's TestClient (for browser workspace testing)
if __name__ == "__main__":
    client = TestClient(app)

    print("=== Testing Smart Support Ticket Classifier API ===\n")

    # Test health endpoint
    print("1. Testing /health endpoint:")
    health_response = client.get("/health")
    print(f"   Status: {health_response.status_code}")
    print(f"   Response: {health_response.json()}\n")

    # Test all tickets endpoint
    print("2. Testing /tickets endpoint:")
    tickets_response = client.get("/tickets")
    print(f"   Status: {tickets_response.status_code}")
    tickets = tickets_response.json()
    print(f"   Total tickets returned: {len(tickets) if isinstance(tickets, list) else tickets.get('count', 0)}\n")

    # Test preview endpoint
    print("3. Testing /tickets/preview endpoint:")
    preview_response = client.get("/tickets/preview")
    print(f"   Status: {preview_response.status_code}")
    preview_data = preview_response.json()
    print(f"   Message: {preview_data.get('message', 'N/A')}")
    print(f"   First ticket subject: {preview_data['tickets'][0]['subject'] if preview_data.get('tickets') else 'None'}\n")

    # Test single ticket endpoint
    print("4. Testing /tickets/1 endpoint:")
    ticket_1_response = client.get("/tickets/1")
    print(f"   Status: {ticket_1_response.status_code}")
    if ticket_1_response.status_code == 200:
        print(f"   Subject: {ticket_1_response.json()['subject']}\n")

    # Test non-existent ticket
    print("5. Testing /tickets/999 endpoint (should return 404):")
    ticket_999_response = client.get("/tickets/999")
    print(f"   Status: {ticket_999_response.status_code}")
    print(f"   Response: {ticket_999_response.json()}\n")

    print("=== All tests completed ===")

# Run with: python app.py
# Or with uvicorn: uvicorn app:app --reload