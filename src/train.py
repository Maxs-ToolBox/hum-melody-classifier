"""Tune the fused-feature SVM with speaker-grouped cross-validation, evaluate on held-out speakers, save artefacts."""
import json

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

import config as C
from data import load_dataset, split_speakers


def main():
    np.random.seed(C.RANDOM_STATE)
    X, meta = load_dataset()
    tr_idx, va_idx, te_idx = split_speakers(meta)

    # Tune on train+validation (grouped by speaker); the test speakers stay untouched until the end
    trainval_idx = np.concatenate([tr_idx, va_idx])
    le = LabelEncoder().fit(meta.loc[tr_idx, "label"])
    y_train = le.transform(meta.loc[tr_idx, "label"])
    y_trainval = le.transform(meta.loc[trainval_idx, "label"])
    y_test = le.transform(meta.loc[te_idx, "label"])
    groups = meta.loc[trainval_idx, "speaker"].values

    classes = np.unique(y_train)
    class_weights = dict(zip(classes, compute_class_weight("balanced", classes=classes, y=y_train)))

    pipeline = make_pipeline(
        VarianceThreshold(),
        StandardScaler(),
        PCA(n_components=C.PCA_GRID[0], random_state=C.RANDOM_STATE),
        SVC(kernel="rbf", gamma=C.SVM_GAMMA, class_weight=class_weights,
            random_state=C.RANDOM_STATE, probability=True),
    )
    search = GridSearchCV(
        pipeline,
        param_grid={"pca__n_components": C.PCA_GRID, "svc__C": C.C_GRID},
        cv=GroupKFold(n_splits=C.CV_SPLITS),
        scoring="balanced_accuracy",
        n_jobs=-1,
        verbose=1,
    )
    print(f"[train] Feature matrix {X.shape}; tuning with GroupKFold({C.CV_SPLITS})")
    search.fit(X[trainval_idx], y_trainval, groups=groups)
    model = search.best_estimator_
    print(f"[train] Best params {search.best_params_}, CV balanced accuracy {search.best_score_:.3f}")

    pred = model.predict(X[te_idx])
    test_acc = accuracy_score(y_test, pred)
    print(f"[train] Test accuracy on unseen speakers: {test_acc:.3f} (chance = {1 / len(classes):.3f})")
    print(classification_report(y_test, pred, target_names=le.classes_))

    metrics = {
        "test_acc": float(test_acc),
        "test_bal_acc": float(balanced_accuracy_score(y_test, pred)),
        "cv_bal_acc": float(search.best_score_),
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
        "classes": list(le.classes_),
        "segments": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(te_idx))},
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
