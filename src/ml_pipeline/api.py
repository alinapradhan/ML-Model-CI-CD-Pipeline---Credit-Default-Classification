"""
FastAPI application for model serving
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
import joblib
import numpy as np
import os
from typing import List, Dict, Any
import json
from contextlib import asynccontextmanager


# Global variables for model and preprocessor
model = None
preprocessor = None
metadata = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup"""
    global model, preprocessor, metadata
    try:
        load_model_artifacts()
    except Exception as e:
        print(f"Warning: Could not load model on startup: {e}")
    yield
    # Cleanup if needed


app = FastAPI(
    title="Credit Default Prediction API",
    description="API for predicting credit default using ML model",
    version="0.1.0",
    lifespan=lifespan
)


class PredictionInput(BaseModel):
    """Input schema for prediction"""
    credit_score: int = Field(..., ge=300, le=850, description="Credit score (300-850)")
    annual_income: float = Field(..., gt=0, description="Annual income in dollars")
    debt_to_income_ratio: float = Field(..., ge=0, le=1, description="Debt to income ratio (0-1)")
    num_credit_lines: int = Field(..., ge=0, description="Number of credit lines")
    num_late_payments: int = Field(..., ge=0, description="Number of late payments")
    credit_utilization: float = Field(..., ge=0, le=1, description="Credit utilization ratio (0-1)")
    loan_amount: float = Field(..., gt=0, description="Loan amount in dollars")
    employment_length: int = Field(..., ge=0, description="Employment length in years")
    age: int = Field(..., ge=18, le=100, description="Age in years")
    num_dependents: int = Field(..., ge=0, description="Number of dependents")
    monthly_debt_payment: float = Field(..., ge=0, description="Monthly debt payment in dollars")
    savings_balance: float = Field(..., ge=0, description="Savings balance in dollars")
    checking_balance: float = Field(..., ge=0, description="Checking balance in dollars")
    property_value: float = Field(..., ge=0, description="Property value in dollars")
    bankruptcy_flag: int = Field(..., ge=0, le=1, description="Bankruptcy flag (0 or 1)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )


class PredictionOutput(BaseModel):
    """Output schema for prediction"""
    prediction: int = Field(..., description="Predicted class (0: no default, 1: default)")
    probability: float = Field(..., description="Probability of default")
    risk_level: str = Field(..., description="Risk level (low, medium, high)")


class BatchPredictionInput(BaseModel):
    """Input schema for batch prediction"""
    instances: List[PredictionInput]


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_type: str = None


def load_model_artifacts(model_dir: str = "models"):
    """Load model, preprocessor, and metadata"""
    global model, preprocessor, metadata
    
    # Load model
    model_path = os.path.join(model_dir, "model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    
    # Load preprocessor
    preprocessor_path = os.path.join(model_dir, "preprocessor.joblib")
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor not found at {preprocessor_path}")
    preprocessor = joblib.load(preprocessor_path)
    
    # Load metadata
    metadata_path = os.path.join(model_dir, "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    
    print("Model artifacts loaded successfully")


@app.get("/", response_model=Dict[str, Any])
async def root():
    """Root endpoint"""
    return {
        "message": "Credit Default Prediction API",
        "version": "0.1.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/batch_predict"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    model_loaded = model is not None
    model_type = metadata.get('model_type') if metadata else None
    
    return HealthResponse(
        status="healthy" if model_loaded else "model not loaded",
        model_loaded=model_loaded,
        model_type=model_type
    )


@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: PredictionInput):
    """Make a single prediction"""
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to dict
        input_dict = input_data.model_dump()
        
        # Get feature columns from preprocessor
        feature_columns = preprocessor['feature_columns']
        
        # Create feature array in correct order
        features = [input_dict[col] for col in feature_columns]
        features_array = np.array([features])
        
        # Scale features
        scaler = preprocessor['scaler']
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = int(model.predict(features_scaled)[0])
        probability = float(model.predict_proba(features_scaled)[0][1])
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "low"
        elif probability < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"
        
        return PredictionOutput(
            prediction=prediction,
            probability=probability,
            risk_level=risk_level
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/batch_predict", response_model=List[PredictionOutput])
async def batch_predict(input_data: BatchPredictionInput):
    """Make predictions for multiple instances"""
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        predictions = []
        for instance in input_data.instances:
            result = await predict(instance)
            predictions.append(result)
        
        return predictions
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
