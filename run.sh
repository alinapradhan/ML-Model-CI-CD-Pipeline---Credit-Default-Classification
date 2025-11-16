#!/bin/bash
# ML Pipeline Quick Start Script

set -e

echo "==================================="
echo "ML Pipeline Quick Start"
echo "==================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

# Set PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd)/src

# Generate data
if [ ! -f "data/credit_default.csv" ]; then
    echo ""
    echo "Generating synthetic dataset..."
    python src/ml_pipeline/generate_data.py --output data/credit_default.csv --n-samples 10000
else
    echo ""
    echo "Dataset already exists. Skipping generation."
fi

# Train model
if [ ! -f "models/model.joblib" ]; then
    echo ""
    echo "Training model..."
    python src/ml_pipeline/train.py --data data/credit_default.csv --model-type xgboost --model-dir models
else
    echo ""
    echo "Model already exists. Skipping training."
    echo "To retrain, delete the models/ directory and run this script again."
fi

# Run tests
echo ""
echo "Running tests..."
python -m pytest tests/ -v

echo ""
echo "==================================="
echo "Setup Complete!"
echo "==================================="
echo ""
echo "To start the API server, run:"
echo "  source venv/bin/activate"
echo "  export PYTHONPATH=\$PYTHONPATH:\$(pwd)/src"
echo "  uvicorn ml_pipeline.api:app --host 0.0.0.0 --port 8000"
echo ""
echo "Then visit:"
echo "  - API: http://localhost:8000"
echo "  - Docs: http://localhost:8000/docs"
echo ""
