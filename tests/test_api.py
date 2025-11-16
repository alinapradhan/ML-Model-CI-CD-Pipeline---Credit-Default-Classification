"""
Tests for API endpoints
"""
import pytest
from fastapi.testclient import TestClient
import sys
import os
import tempfile
import shutil

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ml_pipeline.api import app, load_model_artifacts
from ml_pipeline.train import ModelTrainer
from ml_pipeline.generate_data import generate_credit_default_data


@pytest.fixture
def client():
    """Create test client"""
    return TestClient(app)


@pytest.fixture(scope="module")
def setup_model():
    """Set up a trained model for testing"""
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    model_dir = os.path.join(temp_dir, "models")
    data_file = os.path.join(temp_dir, "data.csv")
    
    # Generate and save data
    data = generate_credit_default_data(n_samples=200, random_state=42)
    data.to_csv(data_file, index=False)
    
    # Train model
    trainer = ModelTrainer(model_type='random_forest')
    X_train, X_test, y_train, y_test = trainer.preprocessor.preprocess_training_data(
        data_file, test_size=0.2
    )
    trainer.train(X_train, y_train)
    trainer.evaluate(X_test, y_test)
    trainer.save_model(model_dir)
    
    # Load model artifacts into app
    load_model_artifacts(model_dir)
    
    yield model_dir
    
    # Cleanup
    shutil.rmtree(temp_dir)


def test_root_endpoint(client):
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data
    assert "endpoints" in data


def test_health_endpoint(client, setup_model):
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data
    assert data["model_loaded"] is True


def test_predict_endpoint(client, setup_model):
    """Test prediction endpoint"""
    # Valid input
    input_data = {
        "credit_score": 700,
        "annual_income": 75000.0,
        "debt_to_income_ratio": 0.35,
        "num_credit_lines": 8,
        "num_late_payments": 1,
        "credit_utilization": 0.45,
        "loan_amount": 25000.0,
        "employment_length": 10,
        "age": 35,
        "num_dependents": 2,
        "monthly_debt_payment": 1500.0,
        "savings_balance": 15000.0,
        "checking_balance": 5000.0,
        "property_value": 250000.0,
        "bankruptcy_flag": 0
    }
    
    response = client.post("/predict", json=input_data)
    assert response.status_code == 200
    
    data = response.json()
    assert "prediction" in data
    assert "probability" in data
    assert "risk_level" in data
    
    assert data["prediction"] in [0, 1]
    assert 0 <= data["probability"] <= 1
    assert data["risk_level"] in ["low", "medium", "high"]


def test_predict_endpoint_validation(client, setup_model):
    """Test prediction endpoint input validation"""
    # Invalid credit score (too high)
    invalid_input = {
        "credit_score": 900,  # Invalid: max is 850
        "annual_income": 75000.0,
        "debt_to_income_ratio": 0.35,
        "num_credit_lines": 8,
        "num_late_payments": 1,
        "credit_utilization": 0.45,
        "loan_amount": 25000.0,
        "employment_length": 10,
        "age": 35,
        "num_dependents": 2,
        "monthly_debt_payment": 1500.0,
        "savings_balance": 15000.0,
        "checking_balance": 5000.0,
        "property_value": 250000.0,
        "bankruptcy_flag": 0
    }
    
    response = client.post("/predict", json=invalid_input)
    assert response.status_code == 422  # Validation error


def test_batch_predict_endpoint(client, setup_model):
    """Test batch prediction endpoint"""
    instances = [
        {
            "credit_score": 700,
            "annual_income": 75000.0,
            "debt_to_income_ratio": 0.35,
            "num_credit_lines": 8,
            "num_late_payments": 1,
            "credit_utilization": 0.45,
            "loan_amount": 25000.0,
            "employment_length": 10,
            "age": 35,
            "num_dependents": 2,
            "monthly_debt_payment": 1500.0,
            "savings_balance": 15000.0,
            "checking_balance": 5000.0,
            "property_value": 250000.0,
            "bankruptcy_flag": 0
        },
        {
            "credit_score": 600,
            "annual_income": 50000.0,
            "debt_to_income_ratio": 0.5,
            "num_credit_lines": 5,
            "num_late_payments": 3,
            "credit_utilization": 0.8,
            "loan_amount": 30000.0,
            "employment_length": 5,
            "age": 30,
            "num_dependents": 1,
            "monthly_debt_payment": 2000.0,
            "savings_balance": 5000.0,
            "checking_balance": 2000.0,
            "property_value": 150000.0,
            "bankruptcy_flag": 0
        }
    ]
    
    response = client.post("/batch_predict", json={"instances": instances})
    assert response.status_code == 200
    
    data = response.json()
    assert len(data) == 2
    
    for prediction in data:
        assert "prediction" in prediction
        assert "probability" in prediction
        assert "risk_level" in prediction
