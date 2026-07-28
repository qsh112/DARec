"""Local pretrained model paths for MMID preprocessing."""
from pathlib import Path

PREPROCESS_DIR = Path(__file__).resolve().parent
MODELS_DIR = PREPROCESS_DIR / "models"

GOOGLENET_WEIGHTS = MODELS_DIR / "googlenet-1378be20.pth"
BERT_DIR = MODELS_DIR / "bert-base-uncased"
TORCH_HOME = MODELS_DIR / "torch"

GOOGLENET_URL = "https://download.pytorch.org/models/googlenet-1378be20.pth"
