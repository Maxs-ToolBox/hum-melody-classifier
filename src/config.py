"""All experiment settings in one place. Override the data location with the DATA_ROOT environment variable."""
import os
from pathlib import Path

# Data
DATA_URL = "https://github.com/thekmannn/MLEndHW_Sample/raw/main/MLEndHWII_Sample_800.zip"
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))
DATA_DIR = DATA_ROOT / "MLEndHWII_Sample_800"
ZIP_PATH = DATA_ROOT / "MLEndHWII_Sample_800.zip"

# Feature cache (bump CACHE_VERSION to force re-extraction)
CACHE_FEATURES = DATA_ROOT / "cache_features.npz"
CACHE_META = DATA_ROOT / "cache_meta.csv"
CACHE_VERSION_FILE = DATA_ROOT / "cache_version.txt"
CACHE_VERSION = "v1"
REBUILD_CACHE = os.environ.get("REBUILD_CACHE", "0") == "1"

# Segmentation and features
SEG_LEN = 10.0      # seconds per segment
HOP_RATIO = 0.5     # 50% overlap between segments
N_MFCC = 26
N_MELS = 96

# Model and tuning
RANDOM_STATE = 42
PCA_GRID = [0.98, 0.99]   # fraction of variance kept
C_GRID = [1, 2, 3, 4]
SVM_GAMMA = "scale"
CV_SPLITS = 3

# Outputs
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "outputs"))
MODEL_PATH = OUTPUT_DIR / "fused_svm.joblib"
LABELS_PATH = OUTPUT_DIR / "label_encoder.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
