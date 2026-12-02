"""Key- and octave-invariant melody features: pYIN pitch contours, rotated chroma and 2D-FFT chroma.

Frame-level pitch and chroma are extracted once per recording (in parallel) and cached; segment features are then
sliced from them using the same 10 s windows as the baseline, so rows line up with the cached baseline features.
"""
import os

import joblib
import librosa
import numpy as np
from tqdm import tqdm

import config as C

SR, HOP = C.MELODY_SR, C.MELODY_HOP
FMIN, FMAX = C.PITCH_FMIN, C.PITCH_FMAX
CACHE_FRAMES = C.CACHE_FRAMES


# --------------------------------------------------------------------------- frame-level extraction (cached)

def _frames_for_file(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    f0, voiced, vprob = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=1024, hop_length=HOP)
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C2"), n_octaves=6)
    return os.path.basename(path), {"f0": f0.astype(np.float32), "voiced": voiced, "vprob": vprob.astype(np.float32),
                                    "chroma": chroma.astype(np.float32)}


def load_frames(filenames):
    """Dict filename -> frame-level pitch/chroma arrays, computed in parallel and cached."""
    if CACHE_FRAMES.exists() and not C.REBUILD_CACHE:
        frames = joblib.load(CACHE_FRAMES)
        if set(filenames) <= set(frames):
            print(f"[melody] Loaded cached pitch/chroma frames for {len(frames)} recordings")
            return frames
    paths = [os.path.join(C.DATA_DIR, f) for f in filenames]
    print(f"[melody] Running pYIN + chroma on {len(paths)} recordings (parallel)")
    out = joblib.Parallel(n_jobs=-1)(joblib.delayed(_frames_for_file)(p) for p in tqdm(paths, desc="pYIN"))
    frames = dict(out)
    joblib.dump(frames, CACHE_FRAMES)
    return frames


# --------------------------------------------------------------------------- pitch helpers

def relative_semitones(f0, voiced):
    """Voiced frames as semitones relative to their median (key/octave invariant); NaN where unvoiced."""
    midi = np.full(len(f0), np.nan, dtype=np.float64)
    ok = voiced & np.isfinite(f0)
    if ok.sum() < 5:
        return midi
    midi[ok] = librosa.hz_to_midi(f0[ok])
    midi -= np.nanmedian(midi)
    # fold octave errors back into range, then clip
    midi = np.where(midi > 12, midi - 12, midi)
    midi = np.where(midi < -12, midi + 12, midi)
    return np.clip(midi, -12, 12)


def _notes(rel, min_len=5):
    """Crude note segmentation: median-smooth, round to semitones, keep runs of >= min_len frames (100 ms)."""
    v = rel[np.isfinite(rel)]
    if len(v) < min_len:
        return np.array([])
    from scipy.signal import medfilt
    q = np.round(medfilt(v, 9))
    change = np.flatnonzero(np.diff(q)) + 1
    runs = np.split(q, change)
    return np.array([r[0] for r in runs if len(r) >= min_len])


def contour_features(rel):
    """Fixed-length, key/octave-invariant description of one segment's contour."""
    v = rel[np.isfinite(rel)]
    voiced_frac = len(v) / max(len(rel), 1)
    if len(v) < 10:
        return np.zeros(25 + 12 + 25 + 13 + 32 + 6)

    # 1) distribution of pitch relative to median (25 bins, -12..12)
    rel_hist = np.histogram(v, bins=np.arange(-12.5, 13.5, 1))[0] / len(v)
    # 2) relative pitch-class profile (12 bins, folded mod 12)
    pc_hist = np.histogram(np.mod(np.round(v), 12), bins=np.arange(-0.5, 12.5, 1))[0] / len(v)
    # 3) note-to-note interval histogram (25 bins, -12..12) and 4) interval-direction bigrams/stats
    notes = _notes(rel)
    iv = np.diff(notes) if len(notes) > 1 else np.array([0.0])
    iv_hist = np.histogram(np.clip(iv, -12, 12), bins=np.arange(-12.5, 13.5, 1))[0] / max(len(iv), 1)
    d = np.sign(iv).astype(int)
    big = np.zeros(9)
    for a, b in zip(d[:-1], d[1:]):
        big[(a + 1) * 3 + (b + 1)] += 1
    big /= max(big.sum(), 1)
    iv_stats = np.array([np.mean(np.abs(iv)), np.std(iv), np.mean(iv > 0), len(notes) / (len(rel) / (SR / HOP))])
    # 5) the contour itself, resampled to 32 points (order of notes = melody)
    filled = _interp_nan(rel)
    shape = np.interp(np.linspace(0, len(filled) - 1, 32), np.arange(len(filled)), filled)
    # 6) global stats
    glob = np.array([voiced_frac, np.std(v), np.percentile(v, 95) - np.percentile(v, 5),
                     np.mean(np.abs(np.diff(v))), np.percentile(v, 10), np.percentile(v, 90)])
    return np.concatenate([rel_hist, pc_hist, iv_hist, big, iv_stats, shape, glob])


def _interp_nan(x):
    x = np.asarray(x, dtype=np.float64).copy()
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return x


# --------------------------------------------------------------------------- key-invariant chroma

def invariant_chroma_features(chroma):
    """Rotated chroma stats (24) + 2D-FFT magnitude of chroma patches (7 pitch x 11 time freqs = 77)."""
    # rotate so the strongest pitch class is bin 0
    shift = int(np.argmax(chroma.mean(axis=1)))
    rot = np.roll(chroma, -shift, axis=0)
    rot_stats = np.concatenate([rot.mean(axis=1), rot.std(axis=1)])

    # 2D-FFT: magnitude is invariant to circular shifts in pitch (key) and time
    ds = chroma[:, ::5]                       # 50 fps -> 10 fps
    ds = ds / (ds.max(axis=0, keepdims=True) + 1e-9)
    patch, step = 40, 10                      # 4 s patches, 1 s hop
    mags = [np.abs(np.fft.fft2(ds[:, s:s + patch]))[:7, :11]
            for s in range(0, max(ds.shape[1] - patch, 0) + 1, step) if ds[:, s:s + patch].shape[1] == patch]
    fft_feat = np.mean(mags, axis=0).ravel() if mags else np.zeros(77)
    fft_feat = np.log1p(fft_feat)
    return np.concatenate([rot_stats, fft_feat])


# --------------------------------------------------------------------------- segment-level matrices

def segment_matrices(meta, frames):
    """Contour and invariant-chroma feature matrices, one row per row of the baseline metadata."""
    fps = SR / HOP
    contour, chroma = [], []
    rel_cache = {}
    for fn, s, e in zip(meta["filename"], meta["start_sec"], meta["end_sec"]):
        fr = frames[fn]
        if fn not in rel_cache:
            rel_cache[fn] = relative_semitones(fr["f0"], fr["voiced"])
        a, b = int(round(s * fps)), int(round(e * fps))
        # re-centre on this segment's own median so each window is key-invariant on its own
        seg = rel_cache[fn][a:b]
        if np.isfinite(seg).sum() >= 5:
            seg = seg - np.nanmedian(seg)
        contour.append(contour_features(seg))
        chroma.append(invariant_chroma_features(fr["chroma"][:, a:b]))
    return np.nan_to_num(np.vstack(contour)), np.nan_to_num(np.vstack(chroma))


def recording_contours(frames, filenames, fps_out=10):
    """Whole-recording relative contours, voiced frames only, downsampled to fps_out (for DTW)."""
    step = int((SR / HOP) / fps_out)
    out = {}
    for fn in filenames:
        fr = frames[fn]
        rel = relative_semitones(fr["f0"], fr["voiced"])
        v = rel[np.isfinite(rel)]
        v = v[: len(v) // step * step].reshape(-1, step).mean(axis=1) if len(v) >= step else v
        out[fn] = v.astype(np.float64) if len(v) else np.zeros(1)
    return out
