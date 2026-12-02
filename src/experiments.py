"""Ablation study: compare feature sets and recording-level voting on the same speaker-disjoint split as train.py.

For every feature set: tune the same VarianceThreshold -> StandardScaler -> PCA -> RBF SVM pipeline with speaker-grouped
CV on train+val, then score the untouched test speakers per segment and per recording (vote across segments).
Also runs a DTW nearest-neighbour classifier on whole-recording pitch contours.

    python experiments.py          # writes outputs/experiments.json
"""
import json

import numba
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

import config as C
import melody
from data import load_dataset, split_speakers
from train import predict_proba, tune_svm

# Column layout of the cached 751-d baseline vector (see features.py)
MFCC = slice(0, 702)        # 26 MFCC x 3 (static, delta, delta2) x 9 stats
SPECTRAL = slice(702, 727)  # 5 descriptors x 5 stats
CHROMA = slice(727, 751)    # 12 mean + 12 std (key-dependent)


def vote_accuracy(filenames, proba, y_true):
    """Recording-level accuracy: soft vote (mean probability) and hard majority vote (ties broken by probability)."""
    df = pd.DataFrame({"fn": filenames, "y": y_true, "pred": proba.argmax(1)})
    soft, hard, ys = [], [], []
    for fn, idx in df.groupby("fn").indices.items():
        p = proba[idx]
        soft.append(p.mean(0).argmax())
        counts = np.bincount(p.argmax(1), minlength=p.shape[1]).astype(float)
        hard.append((counts + 1e-3 * p.mean(0)).argmax())
        ys.append(df["y"].iloc[idx[0]])
    return accuracy_score(ys, soft), accuracy_score(ys, hard), len(ys)


@numba.njit(cache=True)
def dtw(a, b):
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m] / (n + m)


def dtw_knn(contours, rec, tr_idx, va_idx, te_idx):
    """k-NN on whole-recording contours with DTW; k chosen on validation speakers, scored on test speakers."""
    seqs = [contours[f] for f in rec["filename"]]
    y = rec["y"].to_numpy()

    def dist(rows, cols):
        return np.array([[dtw(seqs[i], seqs[j]) for j in cols] for i in rows])

    def predict(Dm, k):
        nn = np.argsort(Dm, axis=1)[:, :k]
        labs = y[train][nn]
        w = 1.0 / (np.take_along_axis(Dm, nn, 1) + 1e-6)
        return np.array([np.bincount(l, weights=ww, minlength=y.max() + 1).argmax() for l, ww in zip(labs, w)])

    train = tr_idx
    Dv = dist(va_idx, train)
    ks = [1, 3, 5, 7, 9, 15]
    val_acc = {k: accuracy_score(y[va_idx], predict(Dv, k)) for k in ks}
    best_k = max(val_acc, key=val_acc.get)
    train = np.concatenate([tr_idx, va_idx])           # refit on train+val for the test score
    Dt = dist(te_idx, train)
    pred = predict(Dt, best_k)
    return {"val_acc_by_k": val_acc, "best_k": best_k, "test_rec_acc": accuracy_score(y[te_idx], pred),
            "n_test_recordings": int(len(te_idx))}


def main():
    np.random.seed(C.RANDOM_STATE)
    X, meta = load_dataset()
    tr, va, te = split_speakers(meta)
    trva = np.concatenate([tr, va])

    frames = melody.load_frames(sorted(meta["filename"].unique()))
    X_contour, X_ichroma = melody.segment_matrices(meta, frames)
    print(f"[exp] contour features {X_contour.shape[1]}-d, invariant chroma {X_ichroma.shape[1]}-d")

    le = LabelEncoder().fit(meta.loc[tr, "label"])
    y = le.transform(meta["label"])
    classes = np.unique(y[tr])
    cw = dict(zip(classes, compute_class_weight("balanced", classes=classes, y=y[tr])))
    groups = meta.loc[trva, "speaker"].values
    style = meta["filename"].str.split("_").str[1].to_numpy()   # hum / whistle

    feature_sets = {
        "baseline (MFCC+spectral+chroma)": X,
        "MFCC only": X[:, MFCC],
        "no MFCC (spectral+chroma)": np.hstack([X[:, SPECTRAL], X[:, CHROMA]]),
        "key-invariant chroma": X_ichroma,
        "pitch contour": X_contour,
        "contour + inv. chroma": np.hstack([X_contour, X_ichroma]),
        "contour + inv. chroma + spectral": np.hstack([X_contour, X_ichroma, X[:, SPECTRAL]]),
        "baseline + contour + inv. chroma": np.hstack([X, X_contour, X_ichroma]),
    }

    results = {}
    for name, F in feature_sets.items():
        s = tune_svm(F[trva], y[trva], groups, cw)
        proba = predict_proba(s.best_estimator_, F[te])
        pred = proba.argmax(1)
        soft, hard, n_rec = vote_accuracy(meta.loc[te, "filename"].values, proba, y[te])
        by_style = {st: accuracy_score(y[te][style[te] == st], pred[style[te] == st]) for st in ("hum", "whistle")}
        results[name] = {"dims": int(F.shape[1]), "cv_bal_acc": s.best_score_, "test_seg_acc": accuracy_score(y[te], pred),
                         "test_seg_bal_acc": balanced_accuracy_score(y[te], pred), "test_rec_soft_vote": soft,
                         "test_rec_hard_vote": hard, "seg_acc_hum": by_style["hum"],
                         "seg_acc_whistle": by_style["whistle"],
                         "best_params": {k: float(v) for k, v in s.best_params_.items()}}
        r = results[name]
        print(f"[exp] {name:36s} {F.shape[1]:4d}-d | CV {r['cv_bal_acc']:.3f} | test seg {r['test_seg_acc']:.3f} "
              f"| rec soft {soft:.3f} hard {hard:.3f} (n={n_rec}) | hum {by_style['hum']:.3f} whistle {by_style['whistle']:.3f}")

    # DTW k-NN on whole recordings (same speaker split, at recording level)
    rec = meta.drop_duplicates("filename").reset_index(drop=True)
    rec["y"] = le.transform(rec["label"])
    spk = lambda idx: set(meta.loc[idx, "speaker"])
    r_tr, r_va, r_te = (rec.index[rec["speaker"].isin(spk(i))].to_numpy() for i in (tr, va, te))
    contours = melody.recording_contours(frames, rec["filename"])
    results["DTW k-NN on contours (recording level)"] = d = dtw_knn(contours, rec, r_tr, r_va, r_te)
    print(f"[exp] DTW k-NN on contours: val acc by k {d['val_acc_by_k']}, best k={d['best_k']}, "
          f"test recording acc {d['test_rec_acc']:.3f} (n={d['n_test_recordings']})")

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = C.EXPERIMENTS_PATH
    out.write_text(json.dumps(results, indent=2, default=float))
    print(f"[exp] chance = {1 / len(classes):.3f}; results written to {out}")


if __name__ == "__main__":
    main()
