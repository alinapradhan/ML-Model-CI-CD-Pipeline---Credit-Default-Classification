"""
Tests for data preprocessing
"""
import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ml_pipeline.preprocessing import DataPreprocessor
from ml_pipeline.generate_data import generate_credit_default_data


@pytest.fixture
def sample_data():
    """Generate sample data for testing"""
    return generate_credit_default_data(n_samples=100, random_state=42)


@pytest.fixture
def preprocessor():
    """Create a preprocessor instance"""
    return DataPreprocessor()


def test_load_data(tmp_path, sample_data):
    """Test data loading"""
    # Save sample data
    data_file = tmp_path / "test_data.csv"
    sample_data.to_csv(data_file, index=False)
    
    # Load data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(data_file)
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100
    assert 'default' in df.columns


def test_split_data(preprocessor, sample_data):
    """Test data splitting"""
    X_train, X_test, y_train, y_test = preprocessor.split_data(sample_data)
    
    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_prepare_features(preprocessor, sample_data):
    """Test feature preparation"""
    # Fit on sample data
    X_scaled = preprocessor.prepare_features(sample_data, fit=True)
    
    assert isinstance(X_scaled, np.ndarray)
    assert X_scaled.shape[0] == 100
    assert X_scaled.shape[1] == 15  # All features except target
    
    # Check that scaling was applied (mean should be close to 0)
    assert abs(X_scaled.mean()) < 0.5


def test_preprocess_training_data(preprocessor, tmp_path, sample_data):
    """Test full preprocessing pipeline"""
    # Save sample data
    data_file = tmp_path / "test_data.csv"
    sample_data.to_csv(data_file, index=False)
    
    # Preprocess
    X_train, X_test, y_train, y_test = preprocessor.preprocess_training_data(data_file)
    
    assert isinstance(X_train, np.ndarray)
    assert isinstance(X_test, np.ndarray)
    assert isinstance(y_train, np.ndarray)
    assert isinstance(y_test, np.ndarray)
    
    assert X_train.shape[0] == 80
    assert X_test.shape[0] == 20


def test_save_and_load_preprocessor(preprocessor, tmp_path, sample_data):
    """Test saving and loading preprocessor"""
    # Fit preprocessor
    preprocessor.prepare_features(sample_data, fit=True)
    
    # Save
    save_path = tmp_path / "preprocessor.joblib"
    preprocessor.save(save_path)
    
    assert save_path.exists()
    
    # Load
    new_preprocessor = DataPreprocessor()
    new_preprocessor.load(save_path)
    
    assert new_preprocessor.feature_columns == preprocessor.feature_columns
    assert new_preprocessor.target_column == preprocessor.target_column


def test_preprocess_inference_data(preprocessor, sample_data):
    """Test preprocessing for inference"""
    # Fit preprocessor
    preprocessor.prepare_features(sample_data, fit=True)
    
    # Test with dict input
    input_dict = sample_data.drop(columns=['default']).iloc[0].to_dict()
    X_scaled = preprocessor.preprocess_inference_data(input_dict)
    
    assert isinstance(X_scaled, np.ndarray)
    assert X_scaled.shape == (1, 15)
    
    # Test with DataFrame input
    input_df = sample_data.drop(columns=['default']).iloc[:5]
    X_scaled = preprocessor.preprocess_inference_data(input_df)
    
    assert isinstance(X_scaled, np.ndarray)
    assert X_scaled.shape == (5, 15)
