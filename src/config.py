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

# Melody features (pitch contour + key-invariant chroma), computed once per recording and cached
MELODY_SR = 16000          # resample to 16 kHz for pYIN and chroma
MELODY_HOP = 320           # 20 ms frames (50 fps)
PITCH_FMIN = 65.0          # Hz: low hums ...
PITCH_FMAX = 4000.0        # ... up to high whistles
CACHE_FRAMES = DATA_ROOT / "cache_frames_v1.joblib"

# Model and tuning
RANDOM_STATE = 42
PCA_GRID = [0.98, 0.99]   # fraction of variance kept
C_GRID = [1, 2, 3, 4]
SVM_GAMMA = "scale"
CV_SPLITS = 3

# Outputs
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "outputs"))
MODEL_PATH = OUTPUT_DIR / "melody_svm.joblib"
LABELS_PATH = OUTPUT_DIR / "label_encoder.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
EXPERIMENTS_PATH = OUTPUT_DIR / "experiments.json"
