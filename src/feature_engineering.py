import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib
from config import MODELS_DIR, MAX_FEATURES

class FeatureExtractor:
    """Feature extraction for text data"""
    
    def __init__(self, max_features=MAX_FEATURES):
        """
        Initialize feature extractor
        
        Args:
            max_features (int): Maximum number of features to extract
        """
        self.max_features = max_features
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
    
    def fit_tfidf(self, texts):
        """
        Fit TF-IDF vectorizer
        
        Args:
            texts (list): List of text strings
            
        Returns:
            scipy.sparse.csr_matrix: TF-IDF features
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        return self.tfidf_vectorizer.fit_transform(texts)
    
    def fit_count_vectorizer(self, texts):
        """
        Fit CountVectorizer
        
        Args:
            texts (list): List of text strings
            
        Returns:
            scipy.sparse.csr_matrix: Count features
        """
        self.count_vectorizer = CountVectorizer(
            max_features=self.max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        return self.count_vectorizer.fit_transform(texts)
    
    def get_feature_names(self, vectorizer_type='tfidf'):
        """
        Get feature names from vectorizer
        
        Args:
            vectorizer_type (str): 'tfidf' or 'count'
            
        Returns:
            list: Feature names
        """
        if vectorizer_type == 'tfidf' and self.tfidf_vectorizer:
            return self.tfidf_vectorizer.get_feature_names_out()
        elif vectorizer_type == 'count' and self.count_vectorizer:
            return self.count_vectorizer.get_feature_names_out()
        else:
            return []
    
    def get_feature_importance(self, X, y, feature_names, top_n=20):
        """
        Get feature importance using RandomForest
        
        Args:
            X (scipy.sparse.csr_matrix): Feature matrix
            y (array-like): Labels
            feature_names (list): List of feature names
            top_n (int): Number of top features to return
            
        Returns:
            pd.DataFrame: DataFrame with feature importance
        """
        # Check if X is dense or sparse
        if hasattr(X, 'toarray'):
            X_dense = X.toarray()
        else:
            X_dense = X
        
        # Train RandomForest
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_dense, y)
        
        # Get feature importance
        importances = rf.feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def save_models(self):
        """Save trained vectorizers"""
        if self.tfidf_vectorizer:
            joblib.dump(self.tfidf_vectorizer, MODELS_DIR / 'tfidf_vectorizer.pkl')
        
        if self.count_vectorizer:
            joblib.dump(self.count_vectorizer, MODELS_DIR / 'count_vectorizer.pkl')
    
    def load_models(self):
        """Load saved vectorizers"""
        try:
            self.tfidf_vectorizer = joblib.load(MODELS_DIR / 'tfidf_vectorizer.pkl')
            return True
        except:
            return False