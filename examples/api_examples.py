#!/usr/bin/env python3
"""
Example script demonstrating how to use the ML Pipeline API
"""
import requests
import json
import time

# API endpoint
BASE_URL = "http://localhost:8000"

def check_health():
    """Check if API is healthy"""
    print("=" * 60)
    print("1. Checking API Health")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()
    return response.status_code == 200

def single_prediction():
    """Make a single prediction"""
    print("=" * 60)
    print("2. Single Prediction - Low Risk Customer")
    print("=" * 60)
    
    # Example: Good credit profile
    data = {
        "credit_score": 750,
        "annual_income": 85000.0,
        "debt_to_income_ratio": 0.25,
        "num_credit_lines": 10,
        "num_late_payments": 0,
        "credit_utilization": 0.30,
        "loan_amount": 20000.0,
        "employment_length": 12,
        "age": 40,
        "num_dependents": 2,
        "monthly_debt_payment": 1200.0,
        "savings_balance": 25000.0,
        "checking_balance": 8000.0,
        "property_value": 350000.0,
        "bankruptcy_flag": 0
    }
    
    print("Input Data:")
    print(json.dumps(data, indent=2))
    print()
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status Code: {response.status_code}")
    print("Prediction Result:")
    print(json.dumps(response.json(), indent=2))
    print()

def high_risk_prediction():
    """Make a prediction for high risk customer"""
    print("=" * 60)
    print("3. Single Prediction - High Risk Customer")
    print("=" * 60)
    
    # Example: Poor credit profile
    data = {
        "credit_score": 550,
        "annual_income": 35000.0,
        "debt_to_income_ratio": 0.65,
        "num_credit_lines": 3,
        "num_late_payments": 5,
        "credit_utilization": 0.85,
        "loan_amount": 30000.0,
        "employment_length": 2,
        "age": 28,
        "num_dependents": 3,
        "monthly_debt_payment": 2500.0,
        "savings_balance": 1000.0,
        "checking_balance": 500.0,
        "property_value": 100000.0,
        "bankruptcy_flag": 1
    }
    
    print("Input Data:")
    print(json.dumps(data, indent=2))
    print()
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status Code: {response.status_code}")
    print("Prediction Result:")
    print(json.dumps(response.json(), indent=2))
    print()

def batch_prediction():
    """Make batch predictions"""
    print("=" * 60)
    print("4. Batch Prediction")
    print("=" * 60)
    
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
            "credit_score": 650,
            "annual_income": 55000.0,
            "debt_to_income_ratio": 0.45,
            "num_credit_lines": 5,
            "num_late_payments": 2,
            "credit_utilization": 0.60,
            "loan_amount": 28000.0,
            "employment_length": 6,
            "age": 32,
            "num_dependents": 1,
            "monthly_debt_payment": 1800.0,
            "savings_balance": 8000.0,
            "checking_balance": 3000.0,
            "property_value": 180000.0,
            "bankruptcy_flag": 0
        },
        {
            "credit_score": 600,
            "annual_income": 45000.0,
            "debt_to_income_ratio": 0.55,
            "num_credit_lines": 4,
            "num_late_payments": 4,
            "credit_utilization": 0.75,
            "loan_amount": 32000.0,
            "employment_length": 4,
            "age": 29,
            "num_dependents": 2,
            "monthly_debt_payment": 2200.0,
            "savings_balance": 4000.0,
            "checking_balance": 1500.0,
            "property_value": 150000.0,
            "bankruptcy_flag": 0
        }
    ]
    
    data = {"instances": instances}
    
    print(f"Requesting predictions for {len(instances)} customers...")
    print()
    
    response = requests.post(f"{BASE_URL}/batch_predict", json=data)
    print(f"Status Code: {response.status_code}")
    print("Batch Prediction Results:")
    
    results = response.json()
    for i, result in enumerate(results, 1):
        print(f"\nCustomer {i}:")
        print(f"  Prediction: {'Default' if result['prediction'] == 1 else 'No Default'}")
        print(f"  Probability: {result['probability']:.2%}")
        print(f"  Risk Level: {result['risk_level'].upper()}")
    print()

def performance_test():
    """Simple performance test"""
    print("=" * 60)
    print("5. Performance Test (100 requests)")
    print("=" * 60)
    
    data = {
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
    
    num_requests = 100
    start_time = time.time()
    
    for i in range(num_requests):
        requests.post(f"{BASE_URL}/predict", json=data)
        if (i + 1) % 20 == 0:
            print(f"  Completed {i + 1}/{num_requests} requests...")
    
    end_time = time.time()
    duration = end_time - start_time
    
    print()
    print(f"Total time: {duration:.2f} seconds")
    print(f"Average time per request: {(duration / num_requests) * 1000:.2f} ms")
    print(f"Requests per second: {num_requests / duration:.2f}")
    print()

def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("ML Pipeline API - Example Usage")
    print("=" * 60)
    print()
    
    # Check if API is running
    try:
        if not check_health():
            print("ERROR: API is not healthy. Please start the server first.")
            print("Run: uvicorn ml_pipeline.api:app --host 0.0.0.0 --port 8000")
            return
    except requests.exceptions.ConnectionError:
        print("ERROR: Cannot connect to API. Please start the server first.")
        print("Run: uvicorn ml_pipeline.api:app --host 0.0.0.0 --port 8000")
        return
    
    # Run examples
    single_prediction()
    high_risk_prediction()
    batch_prediction()
    
    # Ask before performance test
    response = input("Run performance test? (y/n): ")
    if response.lower() == 'y':
        performance_test()
    
    print("=" * 60)
    print("Examples Complete!")
    print("=" * 60)
    print()
    print("For more information, visit: http://localhost:8000/docs")
    print()

if __name__ == "__main__":
    main()
