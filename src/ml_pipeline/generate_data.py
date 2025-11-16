"""
Generate synthetic credit default dataset for classification
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import argparse
import os


def generate_credit_default_data(n_samples=10000, random_state=42):
    """
    Generate synthetic credit default dataset with realistic features
    
    Args:
        n_samples: Number of samples to generate
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with features and target
    """
    np.random.seed(random_state)
    
    # Generate base classification data
    X, y = make_classification(
        n_samples=n_samples,
        n_features=15,
        n_informative=10,
        n_redundant=3,
        n_clusters_per_class=2,
        weights=[0.8, 0.2],  # Imbalanced: 80% no default, 20% default
        flip_y=0.05,
        random_state=random_state
    )
    
    # Create meaningful feature names and transform to realistic ranges
    feature_names = [
        'credit_score',
        'annual_income',
        'debt_to_income_ratio',
        'num_credit_lines',
        'num_late_payments',
        'credit_utilization',
        'loan_amount',
        'employment_length',
        'age',
        'num_dependents',
        'monthly_debt_payment',
        'savings_balance',
        'checking_balance',
        'property_value',
        'bankruptcy_flag'
    ]
    
    df = pd.DataFrame(X, columns=feature_names)
    
    # Transform features to realistic ranges
    df['credit_score'] = (df['credit_score'] * 100 + 650).clip(300, 850).astype(int)
    df['annual_income'] = (np.exp(df['annual_income'] + 5) * 5000).clip(20000, 200000).round(2)
    df['debt_to_income_ratio'] = (df['debt_to_income_ratio'] * 0.15 + 0.3).clip(0, 1).round(3)
    df['num_credit_lines'] = (df['num_credit_lines'] * 5 + 5).clip(0, 20).astype(int)
    df['num_late_payments'] = (df['num_late_payments'] * 2 + 2).clip(0, 10).astype(int)
    df['credit_utilization'] = (df['credit_utilization'] * 0.3 + 0.3).clip(0, 1).round(3)
    df['loan_amount'] = (np.exp(df['loan_amount'] + 5) * 2000).clip(5000, 100000).round(2)
    df['employment_length'] = (df['employment_length'] * 5 + 5).clip(0, 40).astype(int)
    df['age'] = (df['age'] * 15 + 40).clip(18, 80).astype(int)
    df['num_dependents'] = (df['num_dependents'] * 2 + 1).clip(0, 5).astype(int)
    df['monthly_debt_payment'] = (np.exp(df['monthly_debt_payment'] + 3) * 100).clip(100, 5000).round(2)
    df['savings_balance'] = (np.exp(df['savings_balance'] + 4) * 500).clip(0, 50000).round(2)
    df['checking_balance'] = (np.exp(df['checking_balance'] + 3) * 200).clip(0, 20000).round(2)
    df['property_value'] = (np.exp(df['property_value'] + 6) * 5000).clip(0, 500000).round(2)
    df['bankruptcy_flag'] = (df['bankruptcy_flag'] > 0).astype(int)
    
    # Add target variable
    df['default'] = y
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic credit default dataset')
    parser.add_argument('--output', type=str, default='data/credit_default.csv',
                        help='Output file path')
    parser.add_argument('--n-samples', type=int, default=10000,
                        help='Number of samples to generate')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Generate data
    print(f"Generating {args.n_samples} samples...")
    df = generate_credit_default_data(n_samples=args.n_samples, random_state=args.random_state)
    
    # Save to CSV
    df.to_csv(args.output, index=False)
    print(f"Data saved to {args.output}")
    print(f"Shape: {df.shape}")
    print(f"\nTarget distribution:")
    print(df['default'].value_counts(normalize=True))
    print(f"\nFirst few rows:")
    print(df.head())


if __name__ == '__main__':
    main()
