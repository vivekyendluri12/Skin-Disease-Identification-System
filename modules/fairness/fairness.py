"""
Module 6 — Fairness Analysis
Since the Kaggle dataset has no Fitzpatrick labels, we proxy skin-tone
groups using image brightness (ITA-based estimation: A=bright, B=medium, C=dark).
"""
import numpy as np, cv2
from sklearn.metrics import accuracy_score, f1_score
from config import CLASS_NAMES

GROUPS = ["A","B","C"]

def estimate_group_from_brightness(img_bgr):
    """A=bright, B=medium, C=dark based on mean luminance."""
    lab  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L    = lab[:,:,0].mean()
    if   L > 160: return "A"
    elif L > 100: return "B"
    else:         return "C"

def compute_group_metrics(y_true, y_pred, groups):
    results = {}
    for g in GROUPS:
        m  = groups == g
        if m.sum() == 0: results[g]=None; continue
        yt,yp = y_true[m], y_pred[m]
        results[g] = {
            "n": int(m.sum()),
            "accuracy": float(accuracy_score(yt,yp)),
            "macro_f1": float(f1_score(yt,yp,average="macro",zero_division=0)),
            "per_class_f1": f1_score(yt,yp,average=None,
                                     labels=list(range(len(CLASS_NAMES))),
                                     zero_division=0).tolist(),
            "fnr_carcinoma": _fnr(yt,yp,1),
        }
    valid = [g for g in GROUPS if results.get(g)]
    f1s   = [results[g]["macro_f1"] for g in valid]
    accs  = [results[g]["accuracy"] for g in valid]
    results["disparities"] = {
        "f1_disparity":       float(max(f1s)-min(f1s)),
        "accuracy_disparity": float(max(accs)-min(accs)),
    }
    return results

def _fnr(yt,yp,cls):
    tp = ((yp==cls)&(yt==cls)).sum()
    fn = ((yp!=cls)&(yt==cls)).sum()
    return float(fn/(tp+fn+1e-8))

def fairness_report(gm):
    lines = ["="*55, "FAIRNESS REPORT", "="*55]
    for g in GROUPS:
        m = gm.get(g)
        if m is None: lines.append(f"\nGroup {g}: no data"); continue
        lines += [f"\nGroup {g}  (n={m['n']}):",
                  f"  Accuracy:         {m['accuracy']:.4f}",
                  f"  Macro F1:         {m['macro_f1']:.4f}",
                  f"  FNR (Carcinoma):  {m['fnr_carcinoma']:.4f}"]
    d = gm.get("disparities",{})
    lines += ["","─"*55,"DISPARITY SUMMARY:",
              f"  F1 Disparity:       {d.get('f1_disparity',0):.4f}  (target < 0.08)",
              f"  Accuracy Disparity: {d.get('accuracy_disparity',0):.4f}  (target < 0.06)",
              "="*55]
    return "\n".join(lines)
