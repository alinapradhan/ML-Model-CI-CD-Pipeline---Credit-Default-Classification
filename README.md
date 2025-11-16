 # ML Model CI/CD Pipeline - Credit Default Classification

[![ML Pipeline CI/CD](https://github.com/alinapradhan/random-repo/actions/workflows/ml-pipeline.yml/badge.svg)](https://github.com/alinapradhan/random-repo/actions/workflows/ml-pipeline.yml)

A complete, production-ready ML pipeline for credit default classification featuring:
- **Data versioning** with DVC
- **Model training** with XGBoost/scikit-learn
- **API serving** with FastAPI
- **Automated testing** with pytest
- **CI/CD** with GitHub Actions
- **Containerization** with Docker

## 🎯 Project Overview

This project implements an end-to-end ML pipeline for predicting credit defaults using tabular classification. The pipeline follows MLOps best practices with reproducible data versioning, automated testing, and continuous deployment.

### Key Features

- **Reproducible Pipeline**: DVC tracks data and model versions
- **Robust Testing**: Comprehensive unit and integration tests
- **API-First**: FastAPI service with OpenAPI documentation
- **Production-Ready**: Docker containerization and health checks
- **CI/CD**: Automated testing, building, and deployment to staging

## 📁 Project Structure

```
.
├── src/ml_pipeline/         # Main application code
│   ├── __init__.py
│   ├── generate_data.py     # Synthetic data generation
│   ├── preprocessing.py     # Data preprocessing utilities
│   ├── train.py            # Model training script
│   └── api.py              # FastAPI serving application
├── tests/                   # Test suite
│   ├── test_preprocessing.py
│   ├── test_train.py
│   └── test_api.py
├── data/                    # Data directory (DVC tracked)
│   └── credit_default.csv.dvc
├── models/                  # Trained models
│   ├── model.joblib
│   ├── preprocessor.joblib
│   ├── metrics.json
│   └── metadata.json
├── .github/workflows/       # CI/CD pipeline
│   └── ml-pipeline.yml
├── Dockerfile              # Container configuration
├── requirements.txt        # Python dependencies
└── README.md

```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Docker (optional, for containerization)
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/alinapradhan/random-repo.git
   cd random-repo
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize DVC** (already done, but for reference)
   ```bash
   dvc init
   ```

### Generate Data

Generate synthetic credit default dataset:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
python src/ml_pipeline/generate_data.py --output data/credit_default.csv --n-samples 10000
```

### Train Model

Train the classification model:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
python src/ml_pipeline/train.py \
    --data data/credit_default.csv \
    --model-type xgboost \
    --model-dir models
```

Available model types:
- `xgboost` (default, recommended)
- `random_forest`

### Run Tests

Run the complete test suite:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
python -m pytest tests/ -v
```

Run with coverage:

```bash
python -m pytest tests/ -v --cov=src/ml_pipeline --cov-report=term
```

### Start API Server

Start the FastAPI server:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
uvicorn ml_pipeline.api:app --host 0.0.0.0 --port 8000
```

The API will be available at:
- API: http://localhost:8000
- Interactive docs: http://localhost:8000/docs
- Alternative docs: http://localhost:8000/redoc

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t ml-pipeline:latest .
```

### Run Container

```bash
docker run -p 8000:8000 ml-pipeline:latest
```

### Health Check

```bash
curl http://localhost:8000/health
```

## 📊 API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

Response:
```json
{
  "prediction": 0,
  "probability": 0.15,
  "risk_level": "low"
}
```

### Batch Prediction

```bash
curl -X POST http://localhost:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [
      {
        "credit_score": 700,
        "annual_income": 75000.0,
        ...
      },
      {
        "credit_score": 600,
        "annual_income": 50000.0,
        ...
      }
    ]
  }'
```

## 🔄 CI/CD Pipeline

The GitHub Actions workflow automatically:

1. **Test Stage**: Runs all tests with coverage reporting
2. **Build Stage**: 
   - Generates data and trains model
   - Builds Docker image
   - Caches layers for faster builds
3. **Deploy Stage** (on main/copilot branches):
   - Builds and exports Docker image
   - Runs container for validation
   - Tests health and prediction endpoints
   - Uploads image as artifact

### Triggering the Pipeline

The pipeline runs on:
- Push to `main` or `copilot/*` branches
- Pull requests to `main`

## 📈 Model Performance

The XGBoost model achieves the following metrics on the test set:

- **Accuracy**: ~92.5%
- **Precision**: ~90.5%
- **Recall**: ~73.1%
- **F1 Score**: ~80.9%
- **ROC AUC**: ~92.5%

These metrics are saved in `models/metrics.json` after training.

## 🗂️ Data Versioning with DVC

Track data changes:

```bash
# Add data to DVC
dvc add data/credit_default.csv

# Commit changes
git add data/credit_default.csv.dvc .gitignore
git commit -m "Update dataset"

# Configure remote storage (optional)
dvc remote add -d mystorage s3://mybucket/dvcstore
dvc push
```

Pull data from remote:

```bash
dvc pull
```

## 🧪 Testing

The project includes comprehensive tests:

- **Unit Tests**: Test individual components (preprocessing, training)
- **Integration Tests**: Test API endpoints with real model
- **Coverage**: Aims for >80% code coverage

Run specific test files:

```bash
# Test preprocessing
python -m pytest tests/test_preprocessing.py -v

# Test training
python -m pytest tests/test_train.py -v

# Test API
python -m pytest tests/test_api.py -v
```

## 📋 Dataset Schema

The credit default dataset includes the following features:

| Feature | Type | Description | Range |
|---------|------|-------------|-------|
| credit_score | int | Credit score | 300-850 |
| annual_income | float | Annual income in dollars | 20K-200K |
| debt_to_income_ratio | float | Debt to income ratio | 0-1 |
| num_credit_lines | int | Number of credit lines | 0-20 |
| num_late_payments | int | Number of late payments | 0-10 |
| credit_utilization | float | Credit utilization ratio | 0-1 |
| loan_amount | float | Loan amount in dollars | 5K-100K |
| employment_length | int | Employment length in years | 0-40 |
| age | int | Age in years | 18-80 |
| num_dependents | int | Number of dependents | 0-5 |
| monthly_debt_payment | float | Monthly debt payment | 100-5000 |
| savings_balance | float | Savings balance | 0-50K |
| checking_balance | float | Checking balance | 0-20K |
| property_value | float | Property value | 0-500K |
| bankruptcy_flag | int | Bankruptcy flag | 0 or 1 |
| **default** | int | **Target: Default (1) or No Default (0)** | 0 or 1 |

## 🛠️ Technology Stack

- **ML Framework**: scikit-learn, XGBoost
- **API Framework**: FastAPI, Uvicorn
- **Data Processing**: pandas, numpy
- **Version Control**: DVC (data), Git (code)
- **Testing**: pytest, httpx
- **CI/CD**: GitHub Actions
- **Containerization**: Docker
- **Model Serialization**: joblib

## 📝 Development Guide

### Adding New Features

1. Create a new branch
2. Implement feature with tests
3. Run tests locally
4. Push and create PR
5. CI/CD pipeline validates changes
6. Merge after approval

### Model Retraining

To retrain with new data:

```bash
# Generate new data or update existing
python src/ml_pipeline/generate_data.py --output data/credit_default.csv

# Track with DVC
dvc add data/credit_default.csv
git add data/credit_default.csv.dvc

# Retrain model
python src/ml_pipeline/train.py --data data/credit_default.csv

# Commit changes
git add models/
git commit -m "Retrain model with new data"
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🔗 Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [DVC Documentation](https://dvc.org/doc)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [scikit-learn Documentation](https://scikit-learn.org/)

## 💡 Next Steps

Potential improvements:
- [ ] Add MLflow for experiment tracking
- [ ] Implement model monitoring
- [ ] Add data drift detection
- [ ] Deploy to cloud platform (AWS/GCP/Azure)
- [ ] Add model A/B testing
- [ ] Implement feature store
- [ ] Add automated retraining pipeline

---

**Note**: This is a demo project for learning MLOps concepts. The dataset is synthetic and for educational purposes only.
