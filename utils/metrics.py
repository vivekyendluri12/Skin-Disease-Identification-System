import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix, classification_report)

def compute_metrics(y_true, y_pred, y_prob=None):
    m = {
        "accuracy":        float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1":     float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class_f1":    f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        try:
            m["macro_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except Exception:
            m["macro_auc"] = None
    return m

def compute_ece(y_true, y_prob, n_bins=10):
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    accuracies  = (predictions == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins+1)
    ece, bins_data = 0.0, []
    n = len(confidences)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i+1])
        cnt  = mask.sum()
        if cnt > 0:
            bc = float(confidences[mask].mean())
            ba = float(accuracies[mask].mean())
            ece += (cnt / n) * abs(ba - bc)
            bins_data.append({"center": (bins[i]+bins[i+1])/2, "conf": bc, "acc": ba, "n": int(cnt)})
    brier = float(np.mean(np.sum((y_prob - np.eye(y_prob.shape[1])[y_true.astype(int)])**2, axis=1)))
    return {"ece": ece, "brier": brier, "bins": bins_data}
