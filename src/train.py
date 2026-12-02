"""Train the melody classifier: key/octave-invariant pitch-contour + chroma features, RBF SVM, recording-level voting.

Tuned with speaker-grouped cross-validation on train+validation; the test speakers are only used for the final score.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

import config as C
import melody
from data import load_dataset, split_speakers


def tune_svm(X, y, groups, class_weights):
    """Grid-search PCA variance and SVM C with GroupKFold by speaker, scored on balanced accuracy."""
    pipeline = make_pipeline(
        VarianceThreshold(),
        StandardScaler(),
        PCA(random_state=C.RANDOM_STATE),
        SVC(kernel="rbf", gamma=C.SVM_GAMMA, class_weight=class_weights,
            random_state=C.RANDOM_STATE, probability=True),
    )
    search = GridSearchCV(
        pipeline,
        param_grid={"pca__n_components": C.PCA_GRID, "svc__C": C.C_GRID},
        cv=GroupKFold(n_splits=C.CV_SPLITS),
        scoring="balanced_accuracy",
        n_jobs=-1,
    )
    with np.errstate(all="ignore"):  # silences spurious matmul warnings from macOS Accelerate BLAS
        search.fit(X, y, groups=groups)
    return search


def predict_proba(model, X):
    with np.errstate(all="ignore"):
        return model.predict_proba(X)


def vote(filenames, proba):
    """Soft vote per recording: average the segment probabilities. Returns (recording filenames, predicted class)."""
    df = pd.DataFrame(proba).groupby(np.asarray(filenames), sort=True).mean()
    return df.index.to_numpy(), df.to_numpy().argmax(axis=1)


def melody_features(meta):
    """214-d per segment: 113 pitch-contour features + 101 key-invariant chroma features."""
    frames = melody.load_frames(sorted(meta["filename"].unique()))
    X_contour, X_chroma = melody.segment_matrices(meta, frames)
    return np.hstack([X_contour, X_chroma]), frames


def main():
    np.random.seed(C.RANDOM_STATE)
    _, meta = load_dataset()          # baseline features are only needed by experiments.py; meta defines the segments
    tr_idx, va_idx, te_idx = split_speakers(meta)
    X, _ = melody_features(meta)

    # Tune on train+validation (grouped by speaker); the test speakers stay untouched until the end
    trainval_idx = np.concatenate([tr_idx, va_idx])
    le = LabelEncoder().fit(meta.loc[tr_idx, "label"])
    y = le.transform(meta["label"])
    groups = meta.loc[trainval_idx, "speaker"].values
    classes = np.unique(y[tr_idx])
    class_weights = dict(zip(classes, compute_class_weight("balanced", classes=classes, y=y[tr_idx])))

    print(f"[train] Melody features {X.shape}; tuning with GroupKFold({C.CV_SPLITS})")
    search = tune_svm(X[trainval_idx], y[trainval_idx], groups, class_weights)
    model = search.best_estimator_
    print(f"[train] Best params {search.best_params_}, CV balanced accuracy {search.best_score_:.3f}")

    # Segment-level test score
    proba = predict_proba(model, X[te_idx])
    pred = proba.argmax(axis=1)
    seg_acc = accuracy_score(y[te_idx], pred)
    print(f"[train] Test accuracy per segment (unseen speakers): {seg_acc:.3f} (chance = {1 / len(classes):.3f})")

    # Recording-level test score: vote across each recording's segments
    rec_files, rec_pred = vote(meta.loc[te_idx, "filename"].values, proba)
    rec_true = le.transform(meta.drop_duplicates("filename").set_index("filename").loc[rec_files, "label"])
    rec_acc = accuracy_score(rec_true, rec_pred)
    print(f"[train] Test accuracy per recording (soft vote, {len(rec_files)} recordings): {rec_acc:.3f}")
    print(classification_report(rec_true, rec_pred, target_names=le.classes_, digits=3))
    report = classification_report(rec_true, rec_pred, target_names=le.classes_, output_dict=True)

    style = meta.loc[te_idx, "filename"].str.split("_").str[1].to_numpy()   # hum / whistle
    metrics = {
        "features": "pitch contour (113) + key-invariant chroma (101)",
        "test_seg_acc": float(seg_acc),
        "test_seg_bal_acc": float(balanced_accuracy_score(y[te_idx], pred)),
        "test_rec_acc": float(rec_acc),
        "test_rec_bal_acc": float(balanced_accuracy_score(rec_true, rec_pred)),
        "test_seg_acc_by_style": {s: float(accuracy_score(y[te_idx][style == s], pred[style == s]))
                                  for s in ("hum", "whistle")},
        "test_rec_recall_by_class": {c: float(report[c]["recall"]) for c in le.classes_},
        "cv_bal_acc": float(search.best_score_),
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
        "classes": list(le.classes_),
        "speakers": int(meta["speaker"].nunique()),
        "segments": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(te_idx))},
        "test_recordings": int(len(rec_files)),
        "n_features": int(X.shape[1]),
        "cv_n_splits": C.CV_SPLITS,
    }
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, C.MODEL_PATH)
    joblib.dump(le, C.LABELS_PATH)
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"[train] Saved model, label encoder and metrics to {C.OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
