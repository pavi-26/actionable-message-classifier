import os
from pathlib import Path

# Get current directory
BASE_DIR = Path(__file__).parent.absolute()

# Define paths
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Create directories
for dir_path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Dataset paths
DATASET_PATH = DATA_DIR / "dataset.csv"

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2

# NLP parameters
MAX_FEATURES = 1000