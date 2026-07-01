import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

def plot_roc_curves(y_true, y_prob, class_names, save_path=None):
    n = y_prob.shape[1]
    y_bin = label_binarize(y_true, classes=list(range(n)))
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.3f})", lw=1.8)
    ax.plot([0,1],[0,1],"k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Multi-Class ROC Curves"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

def plot_confusion_matrix(cm, class_names, normalize=True, save_path=None):
    if normalize:
        cm_p = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8); fmt = ".2f"
    else:
        cm_p = cm; fmt = "d"
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_p, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

def plot_reliability_diagram(bins_data, title="", save_path=None):
    centers = [b["center"] for b in bins_data]
    accs    = [b["acc"]    for b in bins_data]
    confs   = [b["conf"]   for b in bins_data]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0,1],[0,1],"k--", label="Perfect", lw=1.5)
    ax.bar(centers, accs, width=0.08, alpha=0.6, color="steelblue", label="Accuracy")
    ax.plot(centers, confs, "ro-", ms=5, label="Confidence")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram {title}"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

def overlay_heatmap(image_rgb, heatmap, alpha=0.4):
    import matplotlib.cm as cm
    hm_rgb = (cm.jet(heatmap)[:,:,:3] * 255).astype(np.uint8)
    return (alpha * hm_rgb + (1-alpha) * image_rgb).astype(np.uint8)
