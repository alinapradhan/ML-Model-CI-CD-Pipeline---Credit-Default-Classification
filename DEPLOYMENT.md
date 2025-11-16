# Deployment Guide

This guide covers various deployment options for the ML Pipeline service.

## Table of Contents

1. [Local Deployment](#local-deployment)
2. [Docker Deployment](#docker-deployment)
3. [Cloud Deployment](#cloud-deployment)
4. [Production Considerations](#production-considerations)

## Local Deployment

### Quick Start

Use the provided script:

```bash
./run.sh
```

### Manual Setup

1. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate data**
   ```bash
   export PYTHONPATH=$PYTHONPATH:$(pwd)/src
   python src/ml_pipeline/generate_data.py --output data/credit_default.csv
   ```

4. **Train model**
   ```bash
   python src/ml_pipeline/train.py --data data/credit_default.csv
   ```

5. **Start API server**
   ```bash
   uvicorn ml_pipeline.api:app --host 0.0.0.0 --port 8000
   ```

6. **Access the API**
   - API: http://localhost:8000
   - Docs: http://localhost:8000/docs

## Docker Deployment

### Build Image

```bash
docker build -t ml-pipeline:latest .
```

### Run Container

```bash
docker run -d -p 8000:8000 --name ml-pipeline ml-pipeline:latest
```

### Check Health

```bash
curl http://localhost:8000/health
```

### View Logs

```bash
docker logs ml-pipeline
```

### Stop Container

```bash
docker stop ml-pipeline
docker rm ml-pipeline
```

### Docker Compose (Optional)

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - PYTHONPATH=/app/src
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    restart: unless-stopped
```

Run with Docker Compose:

```bash
docker-compose up -d
docker-compose logs -f
docker-compose down
```

## Cloud Deployment

### AWS Deployment

#### Option 1: AWS ECS (Fargate)

1. **Build and push to ECR**
   ```bash
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
   
   docker tag ml-pipeline:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/ml-pipeline:latest
   docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/ml-pipeline:latest
   ```

2. **Create ECS Task Definition**
   ```json
   {
     "family": "ml-pipeline",
     "containerDefinitions": [{
       "name": "api",
       "image": "<account-id>.dkr.ecr.us-east-1.amazonaws.com/ml-pipeline:latest",
       "portMappings": [{
         "containerPort": 8000,
         "protocol": "tcp"
       }],
       "memory": 2048,
       "cpu": 1024,
       "essential": true
     }]
   }
   ```

3. **Create ECS Service**
   - Configure load balancer
   - Set up auto-scaling
   - Configure health checks

#### Option 2: AWS Lambda + API Gateway

Use AWS Lambda with container support for serverless deployment.

### GCP Deployment

#### Cloud Run

1. **Build and push to GCR**
   ```bash
   gcloud builds submit --tag gcr.io/<project-id>/ml-pipeline
   ```

2. **Deploy to Cloud Run**
   ```bash
   gcloud run deploy ml-pipeline \
     --image gcr.io/<project-id>/ml-pipeline \
     --platform managed \
     --region us-central1 \
     --allow-unauthenticated \
     --memory 2Gi \
     --cpu 2
   ```

### Azure Deployment

#### Azure Container Instances

```bash
az container create \
  --resource-group ml-pipeline-rg \
  --name ml-pipeline \
  --image <registry>.azurecr.io/ml-pipeline:latest \
  --cpu 2 \
  --memory 4 \
  --ports 8000 \
  --dns-name-label ml-pipeline-api
```

### Kubernetes Deployment

Create Kubernetes manifests:

**deployment.yaml**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-pipeline
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ml-pipeline
  template:
    metadata:
      labels:
        app: ml-pipeline
    spec:
      containers:
      - name: api
        image: ml-pipeline:latest
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: ml-pipeline-service
spec:
  type: LoadBalancer
  selector:
    app: ml-pipeline
  ports:
  - port: 80
    targetPort: 8000
```

Deploy:
```bash
kubectl apply -f deployment.yaml
kubectl get services
```

## Production Considerations

### 1. Security

- **API Authentication**
  ```python
  # Add to api.py
  from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
  
  security = HTTPBearer()
  
  @app.post("/predict")
  async def predict(
      input_data: PredictionInput,
      credentials: HTTPAuthorizationCredentials = Depends(security)
  ):
      # Verify token
      verify_token(credentials.credentials)
      # ... existing code
  ```

- **HTTPS/TLS**: Use reverse proxy (nginx) or cloud load balancer
- **Rate Limiting**: Implement with slowapi or cloud API gateway
- **Input Sanitization**: Already handled by Pydantic

### 2. Monitoring

- **Prometheus Metrics**
  ```python
  from prometheus_fastapi_instrumentator import Instrumentator
  
  instrumentator = Instrumentator()
  instrumentator.instrument(app).expose(app)
  ```

- **Logging**
  ```python
  import logging
  logging.basicConfig(level=logging.INFO)
  logger = logging.getLogger(__name__)
  ```

- **APM Tools**: New Relic, Datadog, or AWS X-Ray

### 3. Scaling

- **Horizontal Scaling**: Use load balancer + multiple instances
- **Auto-scaling**: Configure based on CPU/memory/request metrics
- **Caching**: Redis for frequent predictions
- **Async Processing**: Celery for batch jobs

### 4. Model Updates

- **Blue-Green Deployment**
  - Deploy new model alongside old
  - Switch traffic after validation
  - Keep old model for rollback

- **Canary Deployment**
  - Route small percentage to new model
  - Monitor metrics
  - Gradually increase traffic

- **Model Registry**
  - Use MLflow or cloud model registry
  - Version control for models
  - A/B testing framework

### 5. Backup and Recovery

- **Data Backup**: Regular DVC pushes to remote storage
- **Model Backup**: Store all model versions in registry
- **Disaster Recovery**: Document recovery procedures
- **Health Checks**: Automated monitoring and alerting

### 6. Performance Optimization

- **Model Optimization**
  - Model quantization
  - ONNX runtime
  - TensorRT for GPU

- **API Optimization**
  - Connection pooling
  - Request batching
  - Async endpoints for long-running tasks

- **Caching**
  - Cache frequent predictions
  - Cache preprocessed features
  - Use CDN for static content

### 7. Cost Optimization

- **Right-sizing**: Monitor and adjust resources
- **Spot Instances**: Use for non-critical workloads
- **Auto-shutdown**: Stop dev/staging during off-hours
- **Cold Start**: Use keep-warm strategies for serverless

## Environment Variables

Configure via environment variables:

```bash
# API Configuration
export API_HOST=0.0.0.0
export API_PORT=8000
export MODEL_DIR=models

# Monitoring
export LOG_LEVEL=INFO
export ENABLE_METRICS=true

# Security
export API_KEY=your-secret-key
export ALLOWED_ORIGINS=*
```

## Health Checks

The API includes health checks for monitoring:

```bash
# Basic health check
curl http://localhost:8000/health

# Response:
# {
#   "status": "healthy",
#   "model_loaded": true,
#   "model_type": "xgboost"
# }
```

## Load Testing

Use tools like Apache Bench, Locust, or k6:

```bash
# Apache Bench
ab -n 1000 -c 10 http://localhost:8000/health

# Locust
locust -f locustfile.py --host=http://localhost:8000
```

## Troubleshooting

### Container won't start
- Check logs: `docker logs ml-pipeline`
- Verify model files exist
- Check port conflicts

### API returns 503
- Model not loaded
- Check file paths
- Verify dependencies installed

### Slow predictions
- Check model size
- Monitor CPU/memory usage
- Consider model optimization

### Memory issues
- Increase container memory
- Reduce model complexity
- Implement request throttling

## Support

For issues or questions:
- Check the [README](README.md)
- Review [Architecture](ARCHITECTURE.md)
- Open an issue on GitHub

---

Remember to always test deployment in a staging environment before production!
