import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import sys

# Add src to path
sys.path.insert(0, 'src')
from utils import TextPreprocessor

# Import config
import config

def create_sample_data():
    """Create sample dataset"""
    data = {
        'message': [
            "My ticket hasn't been confirmed yet, please help.",
            "Thanks for your quick support!",
            "I was charged twice for my booking.",
            "Great service as always.",
            "When will my refund be processed?",
            "Appreciate your assistance!",
            "The product I received is damaged.",
            "Good job team!",
            "I need to update my contact information.",
            "Looking forward to your response.",
            "My account has been locked, please unlock.",
            "Nice update to the application!",
            "I haven't received my order confirmation.",
            "Keep up the good work!",
            "There's an error in my invoice.",
            "Happy with the service.",
            "Can you cancel my subscription?",
            "Thanks for the update.",
            "The website is not loading properly.",
            "Excellent customer service!"
        ],
        'label': [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    }
    
    df = pd.DataFrame(data)
    return df

def main():
    print("=" * 60)
    print("ACTIONABLE MESSAGE CLASSIFICATION - TRAINING")
    print("=" * 60)
    
    # Load or create data
    print("\n1. Loading dataset...")
    df = create_sample_data()
    print(f"Dataset created with {len(df)} samples")
    
    # Preprocess
    print("\n2. Preprocessing text data...")
    preprocessor = TextPreprocessor()
    X = preprocessor.preprocess_pipeline(df['message'].tolist())
    y = df['label'].values
    
    # Split data
    print("\n3. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Vectorize
    print("\n4. Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=config.MAX_FEATURES, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Train models
    print("\n5. Training models...")
    
    models = {
        'logistic_regression': LogisticRegression(random_state=config.RANDOM_STATE, max_iter=1000),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
        'svm': SVC(random_state=config.RANDOM_STATE, probability=True),
        'naive_bayes': MultinomialNB(),
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"  - Training {name}...")
        model.fit(X_train_vec, y_train)
        
        # Predict
        y_pred = model.predict(X_test_vec)
        
        # Evaluate
        results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0)
        }
        
        print(f"    Accuracy: {results[name]['accuracy']:.4f}")
        print(f"    F1-Score: {results[name]['f1_score']:.4f}")
        
        # Save model
        joblib.dump(model, config.MODELS_DIR / f"{name}_model.pkl")
        print(f"    ✓ Model saved")
    
    # Save vectorizer
    joblib.dump(vectorizer, config.MODELS_DIR / 'tfidf_vectorizer.pkl')
    print(f"\n✓ Vectorizer saved")
    
    # Create outputs directory
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    
    # Plot confusion matrix for best model
    print("\n6. Generating visualizations...")
    best_model_name = max(results.items(), key=lambda x: x[1]['f1_score'])[0]
    best_model = models[best_model_name]
    y_pred = best_model.predict(X_test_vec)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-Actionable', 'Actionable'],
                yticklabels=['Non-Actionable', 'Actionable'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / 'confusion_matrix.png', dpi=300)
    print(f"✓ Confusion matrix saved")
    
    # Feature importance for Random Forest
    if best_model_name == 'random_forest':
        feature_names = vectorizer.get_feature_names_out()
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[-20:][::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title("Top 20 Feature Importance")
        plt.barh(range(20), importances[indices][:20][::-1])
        plt.yticks(range(20), [feature_names[i] for i in indices[:20]][::-1])
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(config.OUTPUTS_DIR / 'feature_importance.png', dpi=300)
        print(f"✓ Feature importance plot saved")
    
    # Display results
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    
    print("\n📊 MODEL PERFORMANCE:")
    print("-" * 40)
    
    results_df = pd.DataFrame(results).T
    print(results_df.to_string())
    
    print(f"\n✅ Best Model: {best_model_name}")
    print(f"   F1-Score: {results[best_model_name]['f1_score']:.4f}")
    
    print("\n🚀 Next: Run the web app with:")
    print("   streamlit run app/streamlit_app.py")

if __name__ == "__main__":
    main()