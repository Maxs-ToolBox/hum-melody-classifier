"""Download the dataset, extract features with caching, and build speaker-disjoint splits."""
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config as C
from features import extract_features


def get_label(filename):
    """Song label is the last underscore-separated token, e.g. S12_hum_1_Happy.wav -> Happy."""
    return filename.split("_")[-1].replace(".wav", "")


def ensure_dataset():
    """Download and unzip the dataset if it is not already present."""
    C.DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if C.DATA_DIR.exists() and any(C.DATA_DIR.rglob("*.wav")):
        print(f"[data] Using existing dataset at {C.DATA_DIR}")
        return C.DATA_DIR

    if not C.ZIP_PATH.exists():
        print(f"[data] Downloading {C.DATA_URL} ...")
        urllib.request.urlretrieve(C.DATA_URL, C.ZIP_PATH)
    print(f"[data] Extracting {C.ZIP_PATH} ...")
    with zipfile.ZipFile(C.ZIP_PATH) as zf:
        zf.extractall(C.DATA_ROOT)
    C.ZIP_PATH.unlink(missing_ok=True)

    candidates = [p for p in C.DATA_ROOT.iterdir() if p.is_dir() and "MLEndHWII" in p.name]
    if not candidates:
        raise FileNotFoundError("No extracted dataset directory found after unzip.")
    return candidates[0]


def _cache_is_valid():
    return (C.CACHE_FEATURES.exists() and C.CACHE_META.exists() and C.CACHE_VERSION_FILE.exists()
            and C.CACHE_VERSION_FILE.read_text().strip() == C.CACHE_VERSION and not C.REBUILD_CACHE)


def load_dataset():
    """Feature matrix X and a metadata frame (filename, start_sec, end_sec, label, speaker), one row per segment."""
    if _cache_is_valid():
        print(f"[data] Loading cached features from {C.DATA_ROOT}")
        return np.load(C.CACHE_FEATURES)["X"], pd.read_csv(C.CACHE_META)

    data_dir = ensure_dataset()
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".wav"))
    print(f"[data] Extracting features from {len(files)} recordings")
    all_feats, rows = [], []
    for f in tqdm(files, desc="Extracting segments"):
        feats, meta = extract_features(os.path.join(data_dir, f))
        if len(feats):
            all_feats.append(feats)
            rows.extend([*m, get_label(f)] for m in meta)

    X = np.vstack(all_feats)
    df = pd.DataFrame(rows, columns=["filename", "start_sec", "end_sec", "label"])
    df["speaker"] = df["filename"].str.extract(r"(S\d+)", expand=False)

    np.savez(C.CACHE_FEATURES, X=X)
    df.to_csv(C.CACHE_META, index=False)
    C.CACHE_VERSION_FILE.write_text(C.CACHE_VERSION)
    print(f"[data] {len(df)} segments cached to {C.DATA_ROOT}")
    return X, df


def split_speakers(df):
    """70/15/15 split by speaker, so no voice appears in more than one of train, validation and test."""
    speakers = df["speaker"].unique()
    train_spk, temp_spk = train_test_split(speakers, test_size=0.30, random_state=C.RANDOM_STATE)
    val_spk, test_spk = train_test_split(temp_spk, test_size=0.50, random_state=C.RANDOM_STATE)
    idx = lambda spk: df.index[df["speaker"].isin(spk)].to_numpy()
    tr, va, te = idx(train_spk), idx(val_spk), idx(test_spk)
    print(f"[data] {len(speakers)} speakers -> segments train {len(tr)}, val {len(va)}, test {len(te)}")
    return tr, va, te
