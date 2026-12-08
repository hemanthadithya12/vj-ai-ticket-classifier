#!/usr/bin/env python3
"""
Test script for the Smart Support Ticket Classifier Prediction API.
This script tests the POST /predict endpoint with various inputs
and demonstrates the ML model prediction capability.

Usage:
    python test_predict.py

Or with curl (if server is running):
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "Cannot login to account"}'

Expected output:
    A runnable baseline ML-powered support ticket classifier that trains on preprocessed historical tickets,
    saves model artifacts locally, and exposes an API endpoint returning category predictions for new support ticket text.
"""

import json
from pathlib import Path

# Try to use the local TestClient for standalone testing, otherwise use requests
try:
    from app.main import app
    from fastapi.testclient import TestClient
    HAS_TESTCLIENT = True
except ImportError:
    HAS_TESTCLIENT = False


def test_prediction_with_valid_input(client):
    """Test /predict endpoint with valid ticket text."""
    print("Testing POST /predict with valid input...")

    test_cases = [
        {"text": "Cannot login to my account after password reset"},
        {"text": "Payment gateway integration returning timeout errors"},
        {"text": "Barcode scanner not recognizing product codes"},
        {"text": "Report generation fails for date range greater than 30 days"},
        {"text": "Two-factor authentication codes not receiving via SMS"},
    ]

    results = []
    for payload in test_cases:
        response = client.post("/predict", json=payload)
        result = {
            "input": payload,
            "status": response.status_code,
            "response": response.json() if response.status_code == 200 else {"error": response.json()}
        }
        results.append(result)

        if response.status_code == 200:
            data = response.json()
            print(f"  ✓ Input: '{payload['text'][:50]}...'")
            print(f"    Predicted: {data['predicted_category']}, Confidence: {data['confidence']:.2%}\n")
        else:
            print(f"  ✗ Input: '{payload['text'][:50]}...'")
            print(f"    Error: {response.json()}\n")

    return results


def test_prediction_with_empty_input(client):
    """Test /predict endpoint with empty or whitespace-only input."""
    print("Testing POST /predict with empty/whitespace input...")

    test_cases = [
        {"text": ""},
        {"text": "   "},
        {"text": "\t\n"},
        {}
    ]

    results = []
    for payload in test_cases:
        response = client.post("/predict", json=payload)
        result = {
            "input": payload,
            "status": response.status_code,
            "response": response.json()
        }
        results.append(result)

        # Expected: 400 Bad Request for empty input
        if response.status_code == 400:
            print(f"  ✓ Correctly rejected: {payload} -> {response.json()}")
        else:
            print(f"  ✗ Unexpected status {response.status_code} for {payload}")

    return results


def test_health_endpoint(client):
    """Test /health endpoint to check model status."""
    print("Testing GET /health endpoint...")

    response = client.get("/health")
    print(f"  Status: {response.status_code}")
    print(f"  Response: {json.dumps(response.json(), indent=2)}\n")

    return response.json()


def test_model_info_endpoint(client):
    """Test /model/info endpoint."""
    print("Testing GET /model/info endpoint...")

    response = client.get("/model/info")
    print(f"  Status: {response.status_code}")
    data = response.json()
    print(f"  Response: {json.dumps(data, indent=2)}\n")

    return data


def test_missing_model_files():
    """Test prediction behavior when model files are missing."""
    print("Testing prediction with missing model files...")

    # Temporarily rename model files
    artifacts_dir = Path(__file__).parent / "artifacts"
    model_file = artifacts_dir / "trained_model.pkl"
    backup_file = artifacts_dir / "trained_model.pkl.bak"

    if model_file.exists():
        # Move model file temporarily
        import os
        os.rename(model_file, backup_file)
        print("  Temporarily moved model file to test error handling...")

    try:
        # Try to load model - should raise error
        from model.predict import load_artifacts
        try:
            load_artifacts()
            print("  ✗ Expected FileNotFoundError but model loaded successfully")
        except FileNotFoundError as e:
            print(f"  ✓ Correctly raised FileNotFoundError: {e}")
    finally:
        # Restore model file
        if backup_file.exists() and model_file.exists() is False:
            import os
            os.rename(backup_file, model_file)
            print("  Restored model file")


def run_all_tests():
    """Run all test cases."""
    print("=" * 60)
    print("Smart Support Ticket Classifier - Prediction API Test Suite")
    print("=" * 60 + "\n")

    if HAS_TESTCLIENT:
        client = TestClient(app)

        # Test health endpoint
        health = test_health_endpoint(client)

        # Test model info
        model_info = test_model_info_endpoint(client)

        # Test valid predictions
        valid_results = test_prediction_with_valid_input(client)

        # Test invalid (empty) inputs
        empty_results = test_prediction_with_empty_input(client)

        # Summary
        print("\n" + "=" * 60)
        print("Test Summary")
        print("=" * 60)
        print(f"Valid input tests: {len(valid_results)} total")
        print(f"  Successful predictions: {sum(1 for r in valid_results if r['status'] == 200)}")
        print(f"  Failed predictions: {sum(1 for r in valid_results if r['status'] != 200)}")
        print(f"\nEmpty input rejection tests: {len(empty_results)} total")
        print(f"  Correctly rejected (400): {sum(1 for r in empty_results if r['status'] == 400)}")
        print(f"  Unexpectedly accepted: {sum(1 for r in empty_results if r['status'] == 200)}")

        return True
    else:
        print("ERROR: Could not import TestClient. Make sure FastAPI is installed.")
        print("Run: pip install fastapi uvicorn")
        return False


if __name__ == "__main__":
    success = run_all_tests()

    if success:
        print("\n✓ All tests completed!")
        print("\nTo test with curl, first start the server:")
        print("  1. Train the model: python train_model.py")
        print("  2. Start the API: uvicorn app.main:app --reload")
        print("  3. Test endpoint: curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{\"text\": \"Your ticket text\"}'")
    else:
        print("\n✗ Some tests failed or had issues")