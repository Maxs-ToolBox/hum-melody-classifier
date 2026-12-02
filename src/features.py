"""Segment a recording into overlapping windows and build a fused MFCC + spectral + chroma vector per window."""
import os

import librosa
import numpy as np

from config import HOP_RATIO, N_MELS, N_MFCC, SEG_LEN


def _summarise(mat):
    """Per-row statistics that turn a variable-length feature matrix into a fixed-length vector."""
    p25, p50, p75 = (np.percentile(mat, q, axis=1) for q in (25, 50, 75))
    return np.concatenate([
        mat.mean(axis=1), mat.std(axis=1), np.median(mat, axis=1),
        p75 - p25,  # IQR
        mat.min(axis=1), mat.max(axis=1),
        p25, p50, p75,
    ])


def _spec_stats(x):
    return np.array([x.mean(), x.std(), *np.percentile(x, [25, 50, 75])])


def segment_features(seg, sr):
    """751-dimensional feature vector for one audio segment."""
    # MFCCs, normalised within the segment, plus first and second deltas
    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=N_MFCC)
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-6)
    mfcc_stats = np.concatenate([
        _summarise(mfcc),
        _summarise(librosa.feature.delta(mfcc, order=1)),
        _summarise(librosa.feature.delta(mfcc, order=2)),
    ])

    # Spectral shape descriptors from the mel spectrogram
    mel = librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=N_MELS, fmax=sr / 2)
    spectral_stats = np.concatenate([
        _spec_stats(librosa.feature.spectral_centroid(S=mel, sr=sr)),
        _spec_stats(librosa.feature.spectral_bandwidth(S=mel, sr=sr)),
        _spec_stats(librosa.feature.spectral_flatness(S=mel)),
        _spec_stats(librosa.feature.spectral_rolloff(S=mel, sr=sr, roll_percent=0.85)),
        _spec_stats(librosa.feature.spectral_rolloff(S=mel, sr=sr, roll_percent=0.95)),
    ])

    # Pitch-class energy
    chroma = librosa.feature.chroma_cqt(y=seg, sr=sr)
    chroma_stats = np.concatenate([chroma.mean(axis=1), chroma.std(axis=1)])

    return np.concatenate([mfcc_stats, spectral_stats, chroma_stats])


def extract_features(path, seg_len=SEG_LEN, hop_ratio=HOP_RATIO):
    """Return (features, metadata) for every full-length window in one recording."""
    y, sr = librosa.load(path, sr=None)
    win = int(seg_len * sr)
    hop = int(seg_len * (1 - hop_ratio) * sr)

    feats, metas = [], []
    for start in range(0, len(y) - win, hop):
        end = start + win
        feats.append(segment_features(y[start:end], sr))
        metas.append([os.path.basename(path), start / sr, end / sr])
    return np.array(feats), metas
