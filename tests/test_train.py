"""
Tests for model training
"""
import pytest
import numpy as np
import sys
import os
import tempfile
import shutil

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ml_pipeline.train import ModelTrainer
from ml_pipeline.generate_data import generate_credit_default_data


@pytest.fixture
def sample_data():
    """Generate sample data for testing"""
    return generate_credit_default_data(n_samples=200, random_state=42)


@pytest.fixture
def trained_trainer(tmp_path, sample_data):
    """Create and train a model trainer"""
    # Save data
    data_file = tmp_path / "train_data.csv"
    sample_data.to_csv(data_file, index=False)
    
    # Create and train
    trainer = ModelTrainer(model_type='random_forest')
    X_train, X_test, y_train, y_test = trainer.preprocessor.preprocess_training_data(
        data_file, test_size=0.2
    )
    trainer.train(X_train, y_train)
    
    return trainer, X_test, y_test


def test_model_creation():
    """Test model creation"""
    # Test XGBoost
    trainer = ModelTrainer(model_type='xgboost')
    model = trainer.create_model()
    assert model is not None
    
    # Test Random Forest
    trainer = ModelTrainer(model_type='random_forest')
    model = trainer.create_model()
    assert model is not None
    
    # Test invalid model type
    with pytest.raises(ValueError):
        trainer = ModelTrainer(model_type='invalid')
        trainer.create_model()


def test_model_training(trained_trainer):
    """Test model training"""
    trainer, X_test, y_test = trained_trainer
    
    assert trainer.model is not None
    assert hasattr(trainer.model, 'predict')
    assert hasattr(trainer.model, 'predict_proba')


def test_model_evaluation(trained_trainer):
    """Test model evaluation"""
    trainer, X_test, y_test = trained_trainer
    
    metrics = trainer.evaluate(X_test, y_test)
    
    assert isinstance(metrics, dict)
    assert 'accuracy' in metrics
    assert 'precision' in metrics
    assert 'recall' in metrics
    assert 'f1_score' in metrics
    assert 'roc_auc' in metrics
    assert 'confusion_matrix' in metrics
    
    # Check that metrics are in valid ranges
    assert 0 <= metrics['accuracy'] <= 1
    assert 0 <= metrics['precision'] <= 1
    assert 0 <= metrics['recall'] <= 1
    assert 0 <= metrics['f1_score'] <= 1
    assert 0 <= metrics['roc_auc'] <= 1


def test_model_predictions(trained_trainer):
    """Test model predictions"""
    trainer, X_test, y_test = trained_trainer
    
    # Test predict
    predictions = trainer.model.predict(X_test)
    assert len(predictions) == len(X_test)
    assert all(p in [0, 1] for p in predictions)
    
    # Test predict_proba
    probas = trainer.model.predict_proba(X_test)
    assert probas.shape == (len(X_test), 2)
    assert all(0 <= p <= 1 for row in probas for p in row)


def test_save_and_load_model(trained_trainer, tmp_path):
    """Test saving and loading model"""
    trainer, X_test, y_test = trained_trainer
    
    # Save model
    model_dir = tmp_path / "models"
    trainer.save_model(model_dir)
    
    # Check that files were created
    assert (model_dir / "model.joblib").exists()
    assert (model_dir / "preprocessor.joblib").exists()
    assert (model_dir / "metrics.json").exists()
    assert (model_dir / "metadata.json").exists()
    
    # Load model
    new_trainer = ModelTrainer(model_type='random_forest')
    new_trainer.load_model(model_dir)
    
    assert new_trainer.model is not None
    assert new_trainer.preprocessor is not None
    
    # Test that loaded model makes same predictions
    original_pred = trainer.model.predict(X_test)
    loaded_pred = new_trainer.model.predict(X_test)
    
    assert np.array_equal(original_pred, loaded_pred)
