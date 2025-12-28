import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Fix import paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Import custom modules
try:
    # Try to import from src
    sys.path.insert(0, os.path.join(parent_dir, 'src'))
    from utils import TextPreprocessor
    
    # Import config
    sys.path.insert(0, parent_dir)
    import config
    MODELS_DIR = config.MODELS_DIR
    
except ImportError as e:
    st.error(f"Import error: {e}")
    # Create default paths if config fails
    MODELS_DIR = os.path.join(parent_dir, 'models')
    
    # Create a simple TextPreprocessor class
    class SimpleTextPreprocessor:
        def __init__(self):
            self.stop_words = set(['a', 'an', 'the', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
        
        def clean_text(self, text):
            if not isinstance(text, str):
                return ""
            text = text.lower()
            # Simple cleaning
            for char in "!@#$%^&*()_+-=[]{}|;:,.<>?/`~":
                text = text.replace(char, ' ')
            return ' '.join(text.split())
        
        def preprocess_pipeline(self, texts):
            if isinstance(texts, str):
                texts = [texts]
            return [self.clean_text(text) for text in texts]
    
    TextPreprocessor = SimpleTextPreprocessor

# Set page config
st.set_page_config(
    page_title="Actionable Message Classifier",
    page_icon="📧",
    layout="wide"
)

# Ensure directories exist
os.makedirs(MODELS_DIR, exist_ok=True)

# Load models (cached for performance)
@st.cache_resource
def load_ml_models():
    """Load trained ML models"""
    models = {}
    model_files = {
        'logistic_regression': 'logistic_regression_model.pkl',
        'random_forest': 'random_forest_model.pkl',
        'svm': 'svm_model.pkl',
        'xgboost': 'xgboost_model.pkl',
        'naive_bayes': 'naive_bayes_model.pkl'
    }
    
    for name, file in model_files.items():
        model_path = os.path.join(MODELS_DIR, file)
        if os.path.exists(model_path):
            try:
                models[name] = joblib.load(model_path)
            except Exception as e:
                st.sidebar.warning(f"Could not load {name}: {str(e)}")
        else:
            st.sidebar.info(f"Model {name} not found")
    
    return models

@st.cache_resource
def load_vectorizers():
    """Load feature extraction models"""
    tfidf_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
    
    if os.path.exists(tfidf_path):
        try:
            tfidf = joblib.load(tfidf_path)
            return tfidf
        except Exception as e:
            st.error(f"Could not load TF-IDF: {e}")
            return None
    else:
        st.warning("TF-IDF vectorizer not found. Please train models first.")
        return None

def preprocess_text(text, preprocessor):
    """Preprocess single text"""
    if isinstance(text, str) and text.strip():
        result = preprocessor.preprocess_pipeline([text])
        return result[0] if result else ""
    return ""

def main():
    """Main application"""
    # Initialize session state for example message
    if 'example_message' not in st.session_state:
        st.session_state.example_message = ""
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    
    # Model selection
    available_models = ["Random Forest", "Logistic Regression", "SVM", "Naive Bayes", "XGBoost"]
    model_choice = st.sidebar.selectbox(
        "Choose Model",
        available_models,
        index=0
    )
    
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.5,
        max_value=0.95,
        value=0.7,
        step=0.05,
        help="Minimum confidence level for reliable predictions"
    )
    
    # Quick classification examples
    st.sidebar.subheader("🚀 Quick Examples")
    example_messages = [
        "I need help with my account verification",
        "Thank you for your excellent service!",
        "My payment failed but money was deducted",
        "Good morning team!"
    ]
    
    # Create buttons for examples
    for msg in example_messages:
        if st.sidebar.button(f"Test: {msg[:30]}..."):
            st.session_state.example_message = msg
            # Use JavaScript to scroll to the text area (workaround)
            st.sidebar.success("Click 'Classify' button below the text area")
    
    # Main content
    st.title("📧 Actionable Message Classifier")
    st.markdown("""
    This tool automatically classifies customer messages as **Actionable** (requires response) 
    or **Non-Actionable** (no response needed). Helps prioritize customer service efforts.
    """)
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["Single Message", "Batch Processing", "About"])
    
    with tab1:
        st.header("Classify Single Message")
        
        # Message input - use session state for example
        message = st.text_area(
            "Enter your message:",
            height=100,
            placeholder="Type or paste your customer message here...",
            value=st.session_state.example_message,
            key="message_input"
        )
        
        if st.button("Classify", type="primary", key="classify_single") and message:
            with st.spinner("Processing..."):
                # Initialize preprocessor
                preprocessor = TextPreprocessor()
                
                # Load models
                ml_models = load_ml_models()
                vectorizer = load_vectorizers()
                
                if vectorizer and ml_models:
                    # Convert model choice to model key
                    model_name = model_choice.lower().replace(" ", "_")
                    
                    if model_name in ml_models:
                        # Preprocess text
                        processed_msg = preprocess_text(message, preprocessor)
                        
                        # Transform text
                        features = vectorizer.transform([processed_msg])
                        
                        # Get model
                        model = ml_models[model_name]
                        
                        # Check if model has predict_proba
                        if hasattr(model, 'predict_proba'):
                            prediction = model.predict(features)[0]
                            probabilities = model.predict_proba(features)[0]
                            confidence = probabilities[prediction]
                        else:
                            prediction = model.predict(features)[0]
                            confidence = 0.8  # Default confidence
                        
                        # Display results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📊 Classification Result")
                            if prediction == 1:
                                st.error(f"🚨 **ACTIONABLE**")
                                st.metric("Confidence", f"{confidence:.2%}")
                                if confidence < confidence_threshold:
                                    st.warning("⚠️ Low confidence prediction")
                            else:
                                st.success(f"✅ **NON-ACTIONABLE**")
                                st.metric("Confidence", f"{confidence:.2%}")
                        
                        with col2:
                            # Show probability distribution
                            if hasattr(model, 'predict_proba'):
                                proba_dict = {
                                    "Non-Actionable": probabilities[0],
                                    "Actionable": probabilities[1]
                                }
                                st.subheader("📈 Probability Distribution")
                                st.bar_chart(proba_dict)
                            else:
                                st.info("Probability scores not available for this model")
                        
                        # Show keywords
                        st.subheader("🔍 Key Indicators")
                        keywords = [word for word in processed_msg.split()[:10] if len(word) > 2]
                        if keywords:
                            st.write("Main terms identified:", ", ".join(keywords))
                        else:
                            st.write("No significant keywords identified")
                        
                    else:
                        st.error(f"Model '{model_choice}' not available. Please train this model first.")
                else:
                    st.error("Models not available. Please train models first.")
                    st.info("Run `python main.py` to train models before using this app.")
    
    with tab2:
        st.header("Batch Processing")
        
        uploaded_file = st.file_uploader(
            "Upload CSV file with messages",
            type=['csv'],
            help="File should have a 'message' column"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write(f"✅ Loaded {len(df)} messages")
                
                # Show preview
                with st.expander("Preview Data", expanded=True):
                    st.dataframe(df.head())
                
                # Check if required column exists
                if 'message' not in df.columns:
                    st.error("CSV file must have a 'message' column")
                    st.stop()
                
                if st.button("Process Batch", type="primary", key="process_batch"):
                    with st.spinner("Classifying messages..."):
                        # Initialize preprocessor
                        preprocessor = TextPreprocessor()
                        
                        # Load models
                        ml_models = load_ml_models()
                        vectorizer = load_vectorizers()
                        
                        if vectorizer and 'random_forest' in ml_models:
                            # Process all messages
                            processed_messages = []
                            for msg in df['message'].astype(str).tolist():
                                processed_messages.append(preprocess_text(msg, preprocessor))
                            
                            # Transform
                            features = vectorizer.transform(processed_messages)
                            
                            # Get model
                            model = ml_models['random_forest']
                            
                            # Predict
                            predictions = model.predict(features)
                            
                            # Get probabilities if available
                            if hasattr(model, 'predict_proba'):
                                probabilities = model.predict_proba(features).max(axis=1)
                            else:
                                probabilities = np.ones(len(predictions)) * 0.8
                            
                            # Add results to dataframe
                            df['prediction'] = predictions
                            df['confidence'] = probabilities
                            df['classification'] = df['prediction'].map(
                                {0: 'Non-Actionable', 1: 'Actionable'}
                            )
                            
                            # Display results
                            st.subheader("📊 Results Summary")
                            col1, col2, col3 = st.columns(3)
                            
                            actionable_count = df['prediction'].sum()
                            non_actionable_count = len(df) - actionable_count
                            
                            with col1:
                                st.metric("Total Messages", len(df))
                            with col2:
                                st.metric("Actionable Messages", actionable_count)
                            with col3:
                                st.metric("Non-Actionable Messages", non_actionable_count)
                            
                            # Show actionable messages
                            actionable_df = df[df['prediction'] == 1]
                            if not actionable_df.empty:
                                with st.expander(f"📋 Actionable Messages ({len(actionable_df)})", expanded=True):
                                    for idx, row in actionable_df.head(10).iterrows():
                                        st.write(f"**{row['message'][:100]}...** (Confidence: {row['confidence']:.2%})")
                            
                            # Show distribution
                            st.subheader("📈 Distribution")
                            distribution_df = pd.DataFrame({
                                'Category': ['Actionable', 'Non-Actionable'],
                                'Count': [actionable_count, non_actionable_count]
                            })
                            st.bar_chart(distribution_df.set_index('Category')['Count'])
                            
                            # Download results
                            st.subheader("💾 Download Results")
                            csv = df.to_csv(index=False)
                            st.download_button(
                                label="Download Classified Messages as CSV",
                                data=csv,
                                file_name="classified_messages.csv",
                                mime="text/csv",
                                key="download_results"
                            )
                            
                            # Show detailed results
                            with st.expander("View All Results"):
                                st.dataframe(df[['message', 'classification', 'confidence']])
                        
                        else:
                            st.error("Models not available. Please train models first.")
            
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    with tab3:
        st.header("About This Project")
        st.markdown("""
        ### 📋 Project Overview
        This NLP classification model identifies whether customer messages require a response.
        
        ### 🤖 Models Available
        1. **Random Forest** - Ensemble tree-based model
        2. **Logistic Regression** - Linear classification model
        3. **SVM** - Support Vector Machine
        4. **Naive Bayes** - Probabilistic classifier
        5. **XGBoost** - Gradient boosting model
        
        ### 🔧 Features Used
        - TF-IDF vectorization
        - Text preprocessing (cleaning, lemmatization)
        - Feature importance ranking
        
        ### 📊 Evaluation Metrics
        - Accuracy, Precision, Recall, F1-Score
        - Confusion Matrix
        - ROC-AUC Score
        
        ### 🏢 Business Applications
        - Customer support ticketing
        - Social media monitoring
        - Email sorting and prioritization
        - CRM systems
        - Helpdesk automation
        
        ### 🚀 How to Use
        1. Train models first by running `python main.py`
        2. Start this app with `streamlit run app/streamlit_app.py`
        3. Choose a model and classify messages
        
        ### 📂 Project Structure
        ```
        MDTE24-NLP-Project/
        ├── data/           # Dataset files
        ├── src/            # Source code
        ├── models/         # Trained models
        ├── outputs/        # Results
        └── app/            # This Streamlit app
        ```
        """)
    
    # Footer
    st.markdown("---")
    st.caption("Actionable Message Classification Project | NLP & Machine Learning")

if __name__ == "__main__":
    # Check if models exist
    models_exist = False
    if os.path.exists(MODELS_DIR):
        model_files = os.listdir(MODELS_DIR)
        models_exist = any(file.endswith('.pkl') for file in model_files)
    
    if not models_exist:
        st.warning("⚠️ No trained models found. Please run `python main.py` to train models first.")
    
    main()