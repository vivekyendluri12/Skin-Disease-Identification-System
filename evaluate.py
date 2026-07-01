"""
evaluate.py — Comprehensive evaluation suite for all trained models.
Generates metrics table, ROC curves, confusion matrices, calibration plots,
fairness report, and XAI heatmap grid.

Usage:
    python evaluate.py                    # evaluate all trained models
    python evaluate.py --model efficientnetb0
    python evaluate.py --model all
"""
import os, sys, argparse, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))

from config import (DATA_ROOT, MODELS_DIR, LOGS_DIR, FIGURES_DIR,
                    CLASS_NAMES, N_FOLDS, SEED)
from modules.data_pipeline           import build_loaders, scan_dataset
from modules.classification.models  import SkinClassifier, SUPPORTED
from modules.uncertainty.mc_dropout  import MCDropout, TemperatureScaling, collect_logits
from modules.explainability.xai      import GradCAMPP, heatmap_iou
from modules.features.morphology     import otsu_mask, extract, severity_score
from modules.fairness.fairness       import compute_group_metrics, fairness_report, estimate_group_from_brightness
from utils.utils                     import set_seed, get_device, save_json
from utils.metrics                   import compute_metrics, compute_ece
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

os.makedirs(LOGS_DIR,    exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_model(name, device, fold=0):
    m    = SkinClassifier(name, pretrained=False)
    ckpt = os.path.join(MODELS_DIR, name, f"fold{fold}", f"best_{name}.pt")
    ok   = os.path.exists(ckpt)
    if ok:
        m.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"  ✅ Loaded {ckpt}")
    else:
        print(f"  ⚠️  No checkpoint at {ckpt} — using random weights")
    return m.to(device).eval(), ok


def run_inference(model, loader, device):
    """Return y_true, y_pred, y_probs arrays over full loader."""
    all_true, all_pred, all_prob = [], [], []
    model.eval()
    with torch.no_grad():
        for imgs, lbs in loader:
            logits = model(imgs.to(device))
            probs  = F.softmax(logits, dim=1).cpu().numpy()
            preds  = probs.argmax(1)
            all_true.append(lbs.numpy())
            all_pred.append(preds)
            all_prob.append(probs)
    return (np.concatenate(all_true),
            np.concatenate(all_pred),
            np.vstack(all_prob))


def print_table(rows, headers):
    """Print a clean ASCII table."""
    col_w = [max(len(h), max(len(str(r[i])) for r in rows))
             for i, h in enumerate(headers)]
    sep  = "+-" + "-+-".join("-"*w for w in col_w) + "-+"
    head = "| " + " | ".join(h.ljust(col_w[i]) for i,h in enumerate(headers)) + " |"
    print(sep); print(head); print(sep)
    for r in rows:
        print("| " + " | ".join(str(r[i]).ljust(col_w[i]) for i in range(len(headers))) + " |")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Classification metrics
# ─────────────────────────────────────────────────────────────────────────────

def eval_classification(model, model_name, te_loader, device):
    print(f"\n  [Classification] {model_name}")
    y_true, y_pred, y_probs = run_inference(model, te_loader, device)
    metrics = compute_metrics(y_true, y_pred, y_probs)
    save_json(metrics, os.path.join(LOGS_DIR, f"{model_name}_metrics.json"))

    # Per-class report
    print(f"    Accuracy : {metrics['accuracy']:.4f}")
    print(f"    Macro F1 : {metrics['macro_f1']:.4f}")
    print(f"    Macro AUC: {metrics.get('macro_auc', 'N/A')}")
    print(f"    Per-class F1:")
    for cls, f1 in zip(CLASS_NAMES, metrics['per_class_f1']):
        print(f"      {cls:15s}: {f1:.4f}")

    return metrics, y_true, y_pred, y_probs


# ─────────────────────────────────────────────────────────────────────────────
# 2. ROC curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc(all_results, save_path):
    """Plot ROC curves for all models on one figure."""
    n_cls = len(CLASS_NAMES)
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_results)))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: per-model macro AUC line
    ax = axes[0]
    for (name, y_true, y_probs), color in zip(all_results, colors):
        y_bin = label_binarize(y_true, classes=list(range(n_cls)))
        fpr_all, tpr_all = [], []
        for i in range(n_cls):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
            fpr_all.append(fpr); tpr_all.append(tpr)
        # Macro average
        all_fpr = np.unique(np.concatenate(fpr_all))
        mean_tpr = np.mean([np.interp(all_fpr, fpr_all[i], tpr_all[i]) for i in range(n_cls)], axis=0)
        macro_auc = auc(all_fpr, mean_tpr)
        ax.plot(all_fpr, mean_tpr, color=color, lw=2,
                label=f"{name} (AUC={macro_auc:.3f})")
    ax.plot([0,1],[0,1],'k--', lw=1); ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("Macro-average ROC — All Models")
    ax.legend(loc="lower right", fontsize=9)

    # Right: per-class ROC for best model
    ax2 = axes[1]
    best = all_results[0]
    name, y_true, y_probs = best
    y_bin = label_binarize(y_true, classes=list(range(n_cls)))
    cls_colors = plt.cm.Set2(np.linspace(0, 1, n_cls))
    for i, (cls_name, color) in enumerate(zip(CLASS_NAMES, cls_colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        ax2.plot(fpr, tpr, color=color, lw=2,
                 label=f"{cls_name} (AUC={auc(fpr,tpr):.3f})")
    ax2.plot([0,1],[0,1],'k--', lw=1)
    ax2.set_xlabel("FPR"); ax2.set_ylabel("TPR")
    ax2.set_title(f"Per-class ROC — {name}")
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 ROC curves saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion(y_true, y_pred, model_name, save_path):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, data, title, fmt in [
        (axes[0], cm,      f"{model_name} — Counts",      "d"),
        (axes[1], cm_norm, f"{model_name} — Normalised",  ".2f"),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Confusion matrix saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Calibration
# ─────────────────────────────────────────────────────────────────────────────

def eval_calibration(model, model_name, va_loader, device):
    print(f"\n  [Calibration] {model_name}")
    val_logits, val_labels = collect_logits(model, va_loader, device)
    ts = TemperatureScaling()
    ts.fit(val_logits, val_labels)

    raw_probs = F.softmax(val_logits, dim=1).numpy()
    cal_probs  = ts.calibrate(val_logits)
    y_np       = val_labels.numpy()

    ece_raw = compute_ece(y_np, raw_probs)
    ece_cal = compute_ece(y_np, cal_probs)
    print(f"    ECE   before={ece_raw['ece']:.4f}  after={ece_cal['ece']:.4f}")
    print(f"    Brier before={ece_raw['brier']:.4f}  after={ece_cal['brier']:.4f}")
    print(f"    Temperature T={ts.T.item():.3f}")

    # Reliability diagram
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, ece_data, title in [
        (axes[0], ece_raw, f"Before Calibration (ECE={ece_raw['ece']:.4f})"),
        (axes[1], ece_cal, f"After Temp Scaling  (ECE={ece_cal['ece']:.4f})"),
    ]:
        bins = ece_data.get("bins", [])
        if bins:
            centers = [b["center"] for b in bins]
            accs    = [b["acc"]    for b in bins]
            confs   = [b["conf"]   for b in bins]
            ax.bar(centers, accs,  width=0.09, alpha=0.7, label="Accuracy",   color="#3498DB")
            ax.plot(centers, confs, "ro-", label="Confidence", markersize=5)
        ax.plot([0,1],[0,1],"k--", lw=1, label="Perfect")
        ax.set_xlim([0,1]); ax.set_ylim([0,1])
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_title(f"{model_name}\n{title}")
        ax.legend(fontsize=8)
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, f"{model_name}_calibration.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Calibration plot saved → {save_path}")

    result = {"ece_before": ece_raw['ece'], "ece_after": ece_cal['ece'],
              "brier_before": ece_raw['brier'], "brier_after": ece_cal['brier'],
              "temperature": ts.T.item()}
    save_json(result, os.path.join(LOGS_DIR, f"{model_name}_calibration.json"))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 5. MC Dropout uncertainty
# ─────────────────────────────────────────────────────────────────────────────

def eval_uncertainty(model, model_name, te_loader, device):
    print(f"\n  [Uncertainty] {model_name}")
    mc = MCDropout(model, device, T=50)
    all_vars, all_true = [], []
    for imgs, lbs in te_loader:
        _, v, _ = mc.predict_with_flag(imgs)
        all_vars.append(v); all_true.append(lbs.numpy())
    vars_  = np.vstack(all_vars)
    y_true = np.concatenate(all_true)
    max_var = vars_.max(1)

    print(f"    Mean max-variance : {max_var.mean():.5f}")
    print(f"    High uncertainty  : {(max_var > 0.02).mean():.2%}")
    print(f"    Median variance   : {np.median(max_var):.5f}")

    # Plot variance distribution per class
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(max_var, bins=40, color="#3498DB", edgecolor="white", alpha=0.8)
    ax.axvline(0.02, color="#E74C3C", lw=2, linestyle="--", label="High unc. threshold")
    ax.set_xlabel("Max predictive variance"); ax.set_ylabel("Count")
    ax.set_title(f"{model_name} — Uncertainty Distribution")
    ax.legend()

    ax2 = axes[1]
    cls_vars = [max_var[y_true == i] for i in range(len(CLASS_NAMES))]
    ax2.boxplot(cls_vars, labels=CLASS_NAMES, patch_artist=True,
                boxprops=dict(facecolor="#AED6F1"))
    ax2.set_ylabel("Max predictive variance")
    ax2.set_title(f"{model_name} — Uncertainty by Class")
    ax2.tick_params(axis='x', rotation=30)

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, f"{model_name}_uncertainty.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Uncertainty plots saved → {save_path}")

    result = {"mean_variance": float(max_var.mean()),
              "high_unc_rate": float((max_var > 0.02).mean()),
              "median_variance": float(np.median(max_var))}
    save_json(result, os.path.join(LOGS_DIR, f"{model_name}_uncertainty.json"))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 6. Fairness
# ─────────────────────────────────────────────────────────────────────────────

def eval_fairness(model_name, y_true, y_pred, te_samples, device):
    print(f"\n  [Fairness] {model_name}")
    import cv2 as ocv
    groups = []
    for path, _ in te_samples:
        img = ocv.imread(path)
        groups.append(estimate_group_from_brightness(img) if img is not None else "B")
    groups_np = np.array(groups)
    gm        = compute_group_metrics(y_true, y_pred, groups_np)
    report    = fairness_report(gm)
    print(report)
    save_json(gm, os.path.join(LOGS_DIR, f"{model_name}_fairness.json"))
    with open(os.path.join(LOGS_DIR, f"{model_name}_fairness.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # Bar chart: F1 by group and class
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    group_names = sorted(gm.keys())
    x = np.arange(len(CLASS_NAMES)); width = 0.25
    colors = {"A":"#3498DB","B":"#27AE60","C":"#E74C3C"}
    ax = axes[0]
    for j, grp in enumerate(group_names):
        f1s = [gm[grp].get("per_class_f1", [0]*len(CLASS_NAMES))[i] for i in range(len(CLASS_NAMES))]
        ax.bar(x + j*width, f1s, width, label=f"Group {grp}", color=colors.get(grp,"gray"), alpha=0.8)
    ax.set_xticks(x + width); ax.set_xticklabels(CLASS_NAMES, rotation=30)
    ax.set_ylabel("F1 Score"); ax.set_title(f"{model_name} — Per-Class F1 by Skin Tone Group")
    ax.legend(); ax.set_ylim([0,1])

    ax2 = axes[1]
    acc_vals = [gm[g].get("accuracy", 0) for g in group_names]
    f1_vals  = [gm[g].get("macro_f1", 0) for g in group_names]
    x2 = np.arange(len(group_names))
    ax2.bar(x2-0.2, acc_vals, 0.35, label="Accuracy", color="#3498DB", alpha=0.8)
    ax2.bar(x2+0.2, f1_vals,  0.35, label="Macro F1", color="#27AE60", alpha=0.8)
    ax2.set_xticks(x2); ax2.set_xticklabels([f"Group {g}" for g in group_names])
    ax2.set_ylabel("Score"); ax2.set_title(f"{model_name} — Overall Fairness Metrics")
    ax2.legend(); ax2.set_ylim([0,1])

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, f"{model_name}_fairness.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Fairness plots saved → {save_path}")
    return gm


# ─────────────────────────────────────────────────────────────────────────────
# 7. GradCAM XAI grid
# ─────────────────────────────────────────────────────────────────────────────

def eval_xai(model, model_name, te_samples, device, n=6):
    print(f"\n  [XAI] {model_name} — generating {n} heatmaps")
    import cv2 as ocv
    from albumentations import Compose, Resize, Normalize
    from albumentations.pytorch import ToTensorV2
    tfm = Compose([Resize(224,224), Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]), ToTensorV2()])

    gcam    = GradCAMPP(model)
    samples = te_samples[:n]
    fig, axes = plt.subplots(n, 3, figsize=(12, 4*n))
    if n == 1: axes = axes[None]

    for i, (path, label) in enumerate(samples):
        img_pil = Image.open(path).convert("RGB")
        img_np  = np.array(img_pil.resize((224,224)))
        aug     = tfm(image=np.array(img_pil))
        t       = aug["image"].unsqueeze(0).to(device)

        try:
            hm = gcam(t)
        except Exception:
            hm = np.zeros((224,224), dtype=np.float32)

        # Heatmap overlay
        hm_thresh = np.where(hm > 0.2, hm, 0.0)
        hm_norm   = hm_thresh / (hm_thresh.max() + 1e-8)
        import matplotlib.cm as mcm
        hm_col    = (mcm.jet(hm_norm)[:,:,:3]*255).astype(np.uint8)
        mask3     = hm_norm[:,:,np.newaxis]
        overlay   = (mask3*0.55*hm_col + (1-mask3*0.55)*img_np).astype(np.uint8)

        # Segmentation mask
        mask = otsu_mask(img_np)
        seg  = img_np.copy()
        teal = np.array([0,200,160],dtype=np.uint8)
        seg[mask==1] = (seg[mask==1]*0.78 + teal*0.22).astype(np.uint8)
        cnts,_ = ocv.findContours(mask.astype(np.uint8), ocv.RETR_EXTERNAL, ocv.CHAIN_APPROX_SIMPLE)
        ocv.drawContours(seg, cnts, -1, (0,220,170), 2)

        true_lbl  = CLASS_NAMES[label]
        with torch.no_grad():
            logits = model(t)
            pred   = CLASS_NAMES[logits.argmax(1).item()]

        axes[i,0].imshow(img_np);   axes[i,0].set_title(f"True: {true_lbl}"); axes[i,0].axis("off")
        axes[i,1].imshow(seg);      axes[i,1].set_title("Lesion Mask");        axes[i,1].axis("off")
        axes[i,2].imshow(overlay);  axes[i,2].set_title(f"Grad-CAM++ | Pred: {pred}"); axes[i,2].axis("off")

    plt.suptitle(f"{model_name} — XAI Heatmap Grid", fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, f"{model_name}_xai_grid.png")
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    gcam.remove()
    print(f"  📊 XAI grid saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Final comparison table
# ─────────────────────────────────────────────────────────────────────────────

def print_final_table(all_metrics):
    print("\n" + "="*80)
    print("  FINAL MODEL COMPARISON TABLE")
    print("="*80)
    headers = ["Model", "Accuracy", "Macro F1", "Macro AUC", "ECE↓", "Brier↓", "Unc Rate"]
    rows = []
    for name, m in all_metrics.items():
        cls = m.get("classification", {})
        cal = m.get("calibration",    {})
        unc = m.get("uncertainty",    {})
        rows.append([
            name,
            f"{cls.get('accuracy',0):.4f}",
            f"{cls.get('macro_f1',0):.4f}",
            f"{cls.get('macro_auc',0) or 0:.4f}",
            f"{cal.get('ece_after', cal.get('ece_before',0)):.4f}",
            f"{cal.get('brier_after', cal.get('brier_before',0)):.4f}",
            f"{unc.get('high_unc_rate',0):.2%}",
        ])
    print_table(rows, headers)

    # Per-class F1 table
    print("\n  PER-CLASS F1 SCORES")
    print("="*80)
    cls_headers = ["Model"] + CLASS_NAMES
    cls_rows = []
    for name, m in all_metrics.items():
        per_cls = m.get("classification",{}).get("per_class_f1",[0]*len(CLASS_NAMES))
        cls_rows.append([name] + [f"{f:.4f}" for f in per_cls])
    print_table(cls_rows, cls_headers)

    # Save combined JSON
    save_json(all_metrics, os.path.join(LOGS_DIR, "all_models_metrics.json"))
    print(f"\n  💾 All metrics saved → {LOGS_DIR}/all_models_metrics.json")
    print(f"  📁 All figures saved → {FIGURES_DIR}/")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(name, device, fold=0, all_samples=None):
    print(f"\n{'='*60}")
    print(f"  EVALUATING: {name.upper()}")
    print(f"{'='*60}")

    model, ok = load_model(name, device, fold)
    if not ok:
        print(f"  ⚠️  Skipping — no trained checkpoint found.")
        return None

    set_seed(SEED)
    _, va, te, _, te_idx = build_loaders(DATA_ROOT, fold=fold)
    te_samples = [all_samples[i] for i in te_idx] if all_samples else []

    results = {}

    # 1. Classification
    metrics, y_true, y_pred, y_probs = eval_classification(model, name, te, device)
    results["classification"] = metrics

    # 2. Confusion matrix
    plot_confusion(y_true, y_pred, name,
                   os.path.join(FIGURES_DIR, f"{name}_confusion.png"))

    # 3. Calibration
    cal = eval_calibration(model, name, va, device)
    results["calibration"] = cal

    # 4. Uncertainty
    unc = eval_uncertainty(model, name, te, device)
    results["uncertainty"] = unc

    # 5. Fairness
    if te_samples:
        gm = eval_fairness(name, y_true, y_pred, te_samples, device)
        results["fairness"] = gm

    # 6. XAI heatmaps
    if te_samples:
        eval_xai(model, name, te_samples, device, n=6)

    return results, y_true, y_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all",
                        help="Model name or 'all' to evaluate all trained models")
    parser.add_argument("--fold",  type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    set_seed(SEED)

    # Determine which models to evaluate
    if args.model == "all":
        models_to_eval = [
            n for n in SUPPORTED
            if os.path.exists(os.path.join(MODELS_DIR, n, f"fold{args.fold}", f"best_{n}.pt"))
        ]
        if not models_to_eval:
            print("❌ No trained models found. Train at least one model first.")
            print("   Run: python train.py --model efficientnetb0")
            return
    else:
        models_to_eval = [args.model]

    print(f"\n🔬 Evaluating: {models_to_eval}")
    all_samples = scan_dataset(DATA_ROOT)

    all_metrics  = {}
    roc_data     = []

    for name in models_to_eval:
        result = evaluate_model(name, device, args.fold, all_samples)
        if result is None:
            continue
        metrics, y_true, y_probs = result
        all_metrics[name] = metrics
        roc_data.append((name, y_true, y_probs))

    # Combined ROC curves for all models
    if roc_data:
        plot_roc(roc_data, os.path.join(FIGURES_DIR, "all_models_roc.png"))

    # Final comparison table
    if all_metrics:
        print_final_table(all_metrics)

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()