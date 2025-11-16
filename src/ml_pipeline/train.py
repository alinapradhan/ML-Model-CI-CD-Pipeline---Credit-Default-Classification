"""
Model training module
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
import joblib
import json
import os
import argparse
from datetime import datetime

from ml_pipeline.preprocessing import DataPreprocessor


class ModelTrainer:
    """Train and evaluate classification models"""
    
    def __init__(self, model_type='xgboost'):
        """
        Initialize trainer
        
        Args:
            model_type: 'xgboost' or 'random_forest'
        """
        self.model_type = model_type
        self.model = None
        self.preprocessor = DataPreprocessor()
        self.metrics = {}
        
    def create_model(self):
        """Create a new model instance"""
        if self.model_type == 'xgboost':
            self.model = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss'
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self.model
    
    def train(self, X_train, y_train):
        """Train the model"""
        if self.model is None:
            self.create_model()
        
        print(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        print("Training completed!")
        
        return self.model
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        self.metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred)),
            'recall': float(recall_score(y_test, y_pred)),
            'f1_score': float(f1_score(y_test, y_pred)),
            'roc_auc': float(roc_auc_score(y_test, y_pred_proba)),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        print("\n=== Model Evaluation ===")
        print(f"Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"Precision: {self.metrics['precision']:.4f}")
        print(f"Recall:    {self.metrics['recall']:.4f}")
        print(f"F1 Score:  {self.metrics['f1_score']:.4f}")
        print(f"ROC AUC:   {self.metrics['roc_auc']:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return self.metrics
    
    def save_model(self, model_dir='models'):
        """Save model and preprocessor"""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(model_dir, 'model.joblib')
        joblib.dump(self.model, model_path)
        print(f"Model saved to {model_path}")
        
        # Save preprocessor
        preprocessor_path = os.path.join(model_dir, 'preprocessor.joblib')
        self.preprocessor.save(preprocessor_path)
        
        # Save metrics
        metrics_path = os.path.join(model_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        print(f"Metrics saved to {metrics_path}")
        
        # Save metadata
        metadata = {
            'model_type': self.model_type,
            'trained_at': datetime.now().isoformat(),
            'feature_columns': self.preprocessor.feature_columns
        }
        metadata_path = os.path.join(model_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to {metadata_path}")
        
    def load_model(self, model_dir='models'):
        """Load model and preprocessor"""
        # Load model
        model_path = os.path.join(model_dir, 'model.joblib')
        self.model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")
        
        # Load preprocessor
        preprocessor_path = os.path.join(model_dir, 'preprocessor.joblib')
        self.preprocessor.load(preprocessor_path)
        
        # Load metrics
        metrics_path = os.path.join(model_dir, 'metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                self.metrics = json.load(f)
        
        return self


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Train credit default classification model')
    parser.add_argument('--data', type=str, default='data/credit_default.csv',
                        help='Path to training data')
    parser.add_argument('--model-type', type=str, default='xgboost',
                        choices=['xgboost', 'random_forest'],
                        help='Type of model to train')
    parser.add_argument('--model-dir', type=str, default='models',
                        help='Directory to save model')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set size')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = ModelTrainer(model_type=args.model_type)
    
    # Load and preprocess data
    print(f"Loading data from {args.data}...")
    X_train, X_test, y_train, y_test = trainer.preprocessor.preprocess_training_data(
        args.data, test_size=args.test_size
    )
    
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    
    # Train model
    trainer.train(X_train, y_train)
    
    # Evaluate model
    trainer.evaluate(X_test, y_test)
    
    # Save model
    trainer.save_model(args.model_dir)
    
    print("\n=== Training Complete ===")


if __name__ == '__main__':
    main()
