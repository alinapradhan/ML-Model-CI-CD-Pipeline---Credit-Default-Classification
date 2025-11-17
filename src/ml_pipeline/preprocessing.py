"""
Data preprocessing utilities
""" 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sklearn.model_selection import test_save_and_load_model


class DataPreprocessor:
    """Preprocess data for credit default classification"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.target_column = 'default'
        
    def load_data(self, filepath):
        """Load data from CSV file"""
        df = pd.read_csv(filepath)
        return df
    
    def prepare_features(self, df, fit=False):
        """
        Prepare features for modeling
        
        Args:
            df: DataFrame with raw features
            fit: Whether to fit the scaler (True for training, False for inference)
            
        Returns:
            Scaled features as numpy array
        """
        if self.feature_columns is None:
            # Get all columns except target
            self.feature_columns = [col for col in df.columns if col != self.target_column]
        
        X = df[self.feature_columns].values
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
            
        return X_scaled
    
    def split_data(self, df, test_size=0.2, random_state=42):
        """
        Split data into train and test sets
        
        Args:
            df: DataFrame with features and target
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Separate features and target
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_training_data(self, filepath, test_size=0.2, random_state=42):
        """
        Load and preprocess training data
        
        Args:
            filepath: Path to CSV file
            test_size: Proportion of data to use for testing
            random_state: Random seed
            
        Returns:
            X_train, X_test, y_train, y_test (all scaled/processed)
        """
        # Load data
        df = self.load_data(filepath)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(df, test_size, random_state)
        
        # Scale features (fit on training data only)
        X_train_scaled = self.prepare_features(X_train, fit=True)
        X_test_scaled = self.prepare_features(X_test, fit=False)
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.values
    
    def preprocess_inference_data(self, data):
        """
        Preprocess data for inference
        
        Args:
            data: DataFrame or dict with feature values
            
        Returns:
            Scaled features ready for prediction
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        
        # Ensure all required features are present
        if self.feature_columns is None:
            raise ValueError("Preprocessor not fitted. Train a model first.")
        
        # Select only the features used in training
        data = data[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(data.values)
        
        return X_scaled
    
    def save(self, filepath):
        """Save preprocessor to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column
        }, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load(self, filepath):
        """Load preprocessor from disk"""
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.feature_columns = data['feature_columns']
        self.target_column = data['target_column']
        print(f"Preprocessor loaded from {filepath}")
        return self
