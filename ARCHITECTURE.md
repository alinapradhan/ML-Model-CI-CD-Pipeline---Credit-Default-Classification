# ML Pipeline Architecture

## Overview

This document describes the architecture of the ML CI/CD pipeline for credit default classification.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         GitHub Repository                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │    Source    │  │     Data     │  │    Models    │          │
│  │     Code     │  │  (DVC Track) │  │  (Trained)   │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      GitHub Actions (CI/CD)                      │
│  ┌───────────┐  ┌───────────┐  ┌─────────────────┐             │
│  │   Test    │  │   Build   │  │  Deploy Staging │             │
│  │  Stage    │→ │   Stage   │→ │     Stage       │             │
│  └───────────┘  └───────────┘  └─────────────────┘             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Docker Container                            │
│  ┌──────────────────────────────────────────────────────┐       │
│  │                    FastAPI Service                    │       │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐           │       │
│  │  │  Health  │  │ Predict  │  │  Batch   │           │       │
│  │  │  Check   │  │ Endpoint │  │ Predict  │           │       │
│  │  └──────────┘  └──────────┘  └──────────┘           │       │
│  │                                                       │       │
│  │  ┌──────────────────────────────────────────┐       │       │
│  │  │         Trained XGBoost Model            │       │       │
│  │  │         + Preprocessor                   │       │       │
│  │  └──────────────────────────────────────────┘       │       │
│  └──────────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    External Consumers                            │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐                   │
│  │   Web     │  │  Mobile   │  │  Backend  │                   │
│  │   Apps    │  │   Apps    │  │ Services  │                   │
│  └───────────┘  └───────────┘  └───────────┘                   │
└─────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Data Pipeline

**Data Generation**
- Synthetic credit default dataset generation
- 10,000 samples with 15 features
- Realistic feature ranges and distributions
- Imbalanced target: 80% no default, 20% default

**Data Versioning (DVC)**
- Tracks data files with Git-like interface
- Enables data version control and reproducibility
- Supports remote storage backends (S3, GCS, Azure, etc.)

**Preprocessing**
- Feature scaling with StandardScaler
- Train/test split with stratification
- Preprocessing artifact serialization

### 2. Model Training Pipeline

**Training Script** (`train.py`)
- Supports multiple model types (XGBoost, Random Forest)
- Configurable hyperparameters
- Automatic train/test split
- Model evaluation with multiple metrics

**Model Artifacts**
- Trained model (joblib serialized)
- Preprocessor (fitted scaler)
- Metrics (JSON format)
- Metadata (model type, features, timestamp)

**DVC Pipeline** (`dvc.yaml`)
- Defines reproducible pipeline stages
- Tracks dependencies and outputs
- Enables pipeline versioning

### 3. API Service (FastAPI)

**Endpoints**
- `GET /`: Root endpoint with API info
- `GET /health`: Health check and model status
- `POST /predict`: Single prediction
- `POST /batch_predict`: Batch predictions

**Features**
- Automatic API documentation (Swagger UI)
- Input validation with Pydantic
- Error handling and logging
- Model artifact loading on startup

**Model Serving**
- Loads model and preprocessor from disk
- Performs feature scaling
- Returns predictions with probability and risk level

### 4. Containerization (Docker)

**Docker Image**
- Python 3.10 slim base image
- Multi-stage build potential
- Includes trained model artifacts
- Health check endpoint

**Configuration**
- Environment variables for configuration
- Port 8000 exposed for API
- Optimized layer caching

### 5. CI/CD Pipeline (GitHub Actions)

**Test Stage**
- Runs pytest with all tests
- Coverage reporting with codecov
- Validates code quality

**Build Stage**
- Generates synthetic dataset
- Trains XGBoost model
- Builds Docker image
- Uses layer caching for speed

**Deploy Stage**
- Deploys to staging environment
- Runs validation tests
- Checks health and prediction endpoints
- Uploads Docker image as artifact

## Data Flow

### Training Flow

```
Raw Data → Data Generation → DVC Tracking → Preprocessing → 
Model Training → Model Evaluation → Save Artifacts → Version Control
```

### Inference Flow

```
API Request → Input Validation → Preprocessing → Model Prediction → 
Response with Prediction + Probability + Risk Level
```

### CI/CD Flow

```
Git Push → Trigger CI → Run Tests → Build Docker → Train Model → 
Deploy Staging → Validate Endpoints → Upload Artifacts
```

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| ML Framework | XGBoost, scikit-learn | Model training |
| API Framework | FastAPI | RESTful API serving |
| Data Versioning | DVC | Data and model versioning |
| Testing | pytest | Unit and integration testing |
| CI/CD | GitHub Actions | Automated pipeline |
| Containerization | Docker | Deployment packaging |
| Data Processing | pandas, numpy | Data manipulation |
| Model Serialization | joblib | Model persistence |

## Scalability Considerations

### Current Architecture
- Single container deployment
- In-memory model loading
- Synchronous API requests

### Future Enhancements
- Horizontal scaling with load balancer
- Model caching and versioning
- Asynchronous prediction queue
- Distributed training with Spark/Dask
- Model monitoring and drift detection
- A/B testing framework
- Feature store integration
- Cloud deployment (AWS/GCP/Azure)

## Security

- No hardcoded credentials
- Environment variable configuration
- Input validation on all endpoints
- Container security scanning (can be added)
- HTTPS/TLS support (can be configured)

## Monitoring

### Current
- Health check endpoint
- Basic logging
- Test coverage reporting

### Recommended Additions
- Prometheus metrics
- Grafana dashboards
- Log aggregation (ELK stack)
- Model performance monitoring
- Data drift detection
- Alerting on anomalies

## Disaster Recovery

- Code versioned in Git
- Data versioned with DVC
- Models versioned with DVC
- Docker images stored in registry
- Automated deployment pipeline

## Cost Optimization

- Efficient Docker image layers
- Model serialization with joblib (fast loading)
- CPU-based inference (no GPU needed)
- Container resource limits
- Auto-scaling based on demand

---

This architecture provides a solid foundation for production ML deployment while maintaining flexibility for future enhancements.
