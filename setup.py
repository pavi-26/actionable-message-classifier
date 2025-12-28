# setup.py
import os
import sys
import subprocess
from pathlib import Path

def setup_project():
    """Setup project structure and install requirements"""
    print("Setting up Actionable Message Classification Project...")
    
    # Create directories
    directories = ['data', 'models', 'outputs', 'app']
    for dir_name in directories:
        os.makedirs(dir_name, exist_ok=True)
        print(f"✓ Created {dir_name}/ directory")
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("⚠️ Warning: Python 3.8 or higher recommended")
    
    # Create minimal requirements.txt
    requirements = """numpy==1.23.5
pandas==1.5.3
scikit-learn==1.2.2
nltk==3.8.1
matplotlib==3.7.2
seaborn==0.12.2
streamlit==1.27.0
joblib==1.3.1
scipy==1.11.1"""
    
    with open('requirements.txt', 'w') as f:
        f.write(requirements)
    
    print("✓ Created requirements.txt")
    
    # Instructions
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Download NLTK data: python -c \"import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')\"")
    print("3. Add your dataset to data/dataset.csv")
    print("4. Run: python main.py (to train models)")
    print("5. Run: streamlit run app/streamlit_app.py (to use the app)")
    print("\nFor a quick test without training:")
    print("python simple_test.py")

if __name__ == "__main__":
    setup_project()