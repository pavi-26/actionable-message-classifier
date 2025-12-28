import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
import joblib
from config import MODELS_DIR, RANDOM_STATE

class MLModels:
    """Machine Learning models for classification"""
    
    def __init__(self):
        """
        Initialize ML models
        """
        self.models = {
            'logistic_regression': LogisticRegression(
                random_state=RANDOM_STATE, 
                max_iter=1000,
                C=1.0,
                solver='liblinear'
            ),
            'random_forest': RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
                n_jobs=-1
            ),
            'svm': SVC(
                random_state=RANDOM_STATE,
                probability=True,
                kernel='linear',
                C=1.0
            ),
            'naive_bayes': MultinomialNB(
                alpha=1.0
            ),
            'xgboost': XGBClassifier(
                random_state=RANDOM_STATE,
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                use_label_encoder=False,
                eval_metric='logloss'
            )
        }
        self.trained_models = {}
    
    def train(self, X_train, y_train):
        """
        Train all models
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        print("Training ML models...")
        
        for name, model in self.models.items():
            print(f"  - Training {name}...")
            try:
                # Convert sparse matrix to dense if needed for certain models
                if name in ['xgboost'] and hasattr(X_train, 'toarray'):
                    X_train_dense = X_train.toarray()
                    model.fit(X_train_dense, y_train)
                else:
                    model.fit(X_train, y_train)
                
                self.trained_models[name] = model
                print(f"    ✓ {name} trained successfully")
            except Exception as e:
                print(f"    ✗ Error training {name}: {str(e)}")
    
    def predict(self, X, model_name='all'):
        """
        Make predictions
        
        Args:
            X: Features to predict
            model_name (str): Model name or 'all' for all models
            
        Returns:
            dict or array: Predictions
        """
        if model_name == 'all':
            predictions = {}
            for name, model in self.trained_models.items():
                if hasattr(X, 'toarray') and name in ['xgboost']:
                    X_dense = X.toarray()
                    predictions[name] = model.predict(X_dense)
                else:
                    predictions[name] = model.predict(X)
            return predictions
        else:
            model = self.trained_models.get(model_name)
            if model:
                if hasattr(X, 'toarray') and model_name in ['xgboost']:
                    X_dense = X.toarray()
                    return model.predict(X_dense)
                else:
                    return model.predict(X)
            else:
                raise ValueError(f"Model {model_name} not found")
    
    def predict_proba(self, X, model_name='all'):
        """
        Get prediction probabilities
        
        Args:
            X: Features to predict
            model_name (str): Model name or 'all' for all models
            
        Returns:
            dict or array: Prediction probabilities
        """
        if model_name == 'all':
            probabilities = {}
            for name, model in self.trained_models.items():
                if hasattr(model, 'predict_proba'):
                    if hasattr(X, 'toarray') and name in ['xgboost']:
                        X_dense = X.toarray()
                        probabilities[name] = model.predict_proba(X_dense)
                    else:
                        probabilities[name] = model.predict_proba(X)
            return probabilities
        else:
            model = self.trained_models.get(model_name)
            if model and hasattr(model, 'predict_proba'):
                if hasattr(X, 'toarray') and model_name in ['xgboost']:
                    X_dense = X.toarray()
                    return model.predict_proba(X_dense)
                else:
                    return model.predict_proba(X)
            else:
                return None
    
    def save_models(self):
        """Save trained models"""
        print("Saving ML models...")
        for name, model in self.trained_models.items():
            try:
                joblib.dump(model, MODELS_DIR / f'{name}_model.pkl')
                print(f"  ✓ {name} saved")
            except Exception as e:
                print(f"  ✗ Error saving {name}: {str(e)}")
    
    def load_models(self):
        """Load trained models"""
        self.trained_models = {}
        for name in self.models.keys():
            model_path = MODELS_DIR / f'{name}_model.pkl'
            if model_path.exists():
                try:
                    model = joblib.load(model_path)
                    self.trained_models[name] = model
                    print(f"  ✓ {name} loaded")
                except:
                    print(f"  ✗ Error loading {name}")