"""
train.py — Master training script
Trains all 4 classifiers with 5-fold CV, then trains the referral model.

Usage:
    python train.py                        # train all 4 models
    python train.py --model efficientnetb0 # train one model
    python train.py --model all --folds 5
"""
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))

from config import (DATA_ROOT, MODELS_DIR, LOGS_DIR, FIGURES_DIR,
                    CLASS_NAMES, N_CLASSES, N_FOLDS, SEED)
from modules.data_pipeline          import build_loaders, scan_dataset, get_labels
from modules.classification.models  import SkinClassifier, Trainer, class_weights, SUPPORTED
from modules.referral.referral      import (ReferralMLP, ReferralTrainer,
                                             build_features, severity_labels)
from modules.uncertainty.mc_dropout  import MCDropout
from modules.features.morphology    import otsu_mask, extract, severity_score
from utils.utils                    import set_seed, get_device, save_json
from utils.visualization            import (plot_roc_curves, plot_confusion_matrix)
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix as sk_cm
import json


def train_classifier(model_name, device, fold=0):
    print(f"\n{'='*60}")
    print(f" Training: {model_name.upper()}  |  Fold {fold+1}/{N_FOLDS}")
    print(f"{'='*60}")
    set_seed(SEED)

    tr, va, te, all_s, te_idx = build_loaders(DATA_ROOT, fold=fold)
    all_labels = get_labels(all_s)
    cw         = class_weights(all_labels).to(device)

    model   = SkinClassifier(model_name, pretrained=True)
    save_sub = os.path.join(MODELS_DIR, model_name, f"fold{fold}")
    os.makedirs(save_sub, exist_ok=True)

    trainer = Trainer(model, device, cw=cw, save_dir=save_sub)
    history = trainer.fit(tr, va)
    save_json(history, os.path.join(LOGS_DIR, f"{model_name}_fold{fold}_history.json"))

    # Reload best and evaluate
    ckpt = os.path.join(save_sub, f"best_{model_name}.pt")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))

    metrics, y_true, y_pred, y_probs = trainer.evaluate(te)
    print(f"\n  Test | Acc={metrics['accuracy']:.4f} | F1={metrics['macro_f1']:.4f}"
          + (f" | AUC={metrics['macro_auc']:.4f}" if metrics.get("macro_auc") else ""))
    save_json(metrics, os.path.join(LOGS_DIR, f"{model_name}_fold{fold}_test.json"))

    # Plots
    plot_roc_curves(y_true, y_probs, CLASS_NAMES,
                    save_path=os.path.join(FIGURES_DIR, f"{model_name}_roc.png"))
    cm = np.array(sk_cm(y_true, y_pred))
    plot_confusion_matrix(cm, CLASS_NAMES,
                          save_path=os.path.join(FIGURES_DIR, f"{model_name}_cm.png"))
    return metrics, y_true, y_pred, y_probs


def train_all_folds(model_name, device):
    fold_results = []
    for fold in range(N_FOLDS):
        m, _, _, _ = train_classifier(model_name, device, fold)
        fold_results.append(m)

    agg = {}
    for key in ["accuracy", "macro_f1", "macro_auc"]:
        vals = [r[key] for r in fold_results if r.get(key) is not None]
        if vals:
            agg[key+"_mean"] = float(np.mean(vals))
            agg[key+"_std"]  = float(np.std(vals))

    print(f"\n  {model_name} 5-fold summary:")
    for k,v in agg.items(): print(f"    {k}: {v:.4f}")
    save_json(agg, os.path.join(LOGS_DIR, f"{model_name}_cv_summary.json"))
    return agg


def train_referral_model(classifier_name, device):
    print(f"\n{'='*60}\n Training Referral Model\n{'='*60}")
    set_seed(SEED)

    tr, va, te, all_s, te_idx = build_loaders(DATA_ROOT, fold=0)

    ckpt = os.path.join(MODELS_DIR, classifier_name, "fold0", f"best_{classifier_name}.pt")
    clf  = SkinClassifier(classifier_name, pretrained=False)
    if os.path.exists(ckpt):
        clf.load_state_dict(torch.load(ckpt, map_location=device))
    clf.to(device).eval()
    mc = MCDropout(clf, device, T=20)  # fewer passes for speed during training

    def collect(loader):
        all_probs, all_var, all_pred, all_morph, all_lbs = [], [], [], [], []
        for imgs, lbs in loader:
            mean, var, _ = mc.predict_with_flag(imgs)
            # Otsu masks from un-normalized images (approximate)
            imgs_np = imgs.permute(0,2,3,1).numpy()
            for img_n in imgs_np:
                img_u8 = ((img_n * [0.229,0.224,0.225] + [0.485,0.456,0.406])*255).astype(np.uint8)
                mask   = otsu_mask(img_u8)
                f      = extract(mask)
                all_morph.append(f.to_vector())
            all_probs.append(mean); all_var.append(var)
            all_pred.append(mean.argmax(1)); all_lbs.append(lbs.numpy())
        probs = np.vstack(all_probs); var_a = np.vstack(all_var)
        pred  = np.concatenate(all_pred); morph = np.vstack(all_morph)
        lbs   = np.concatenate(all_lbs)
        msev  = np.array([severity_score(type('F',(),
                    {'asymmetry_index':m[1],'border_irregularity':m[2],
                     'diameter_estimate':m[3],'solidity':m[4],'to_vector':lambda s:m})())
                          for m in morph])
        X = build_features(probs, morph, var_a, pred)
        y = severity_labels(pred, var_a, msev)
        return X, y

    print("  Collecting train features...")
    X_tr, y_tr = collect(tr)
    print("  Collecting val features...")
    X_va, y_va = collect(va)

    ref_model = ReferralMLP()
    ref_tr    = ReferralTrainer(ref_model, device)
    ref_tr.fit(X_tr, y_tr, X_va, y_va, epochs=100, patience=15)

    print("  Referral model trained.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="efficientnetb0",
                        choices=list(SUPPORTED)+["all"])
    parser.add_argument("--folds", type=int, default=1,
                        help="1 = train fold 0 only (fast); 5 = full CV")
    parser.add_argument("--skip_referral", action="store_true")
    args = parser.parse_args()

    device = get_device()
    set_seed(SEED)

    models_to_run = list(SUPPORTED) if args.model=="all" else [args.model]

    all_results = {}
    for mn in models_to_run:
        if args.folds == 1:
            m, *_ = train_classifier(mn, device, fold=0)
            all_results[mn] = m
        else:
            all_results[mn] = train_all_folds(mn, device)

    # Comparison table
    print("\n\n" + "="*70)
    print(f"{'Model':<20} {'Accuracy':>12} {'Macro F1':>12} {'Macro AUC':>12}")
    print("-"*60)
    for mn, r in all_results.items():
        acc = f"{r.get('accuracy_mean', r.get('accuracy',0)):.4f}"
        f1  = f"{r.get('macro_f1_mean',  r.get('macro_f1', 0)):.4f}"
        auc = f"{r.get('macro_auc_mean', r.get('macro_auc') or 0):.4f}"
        print(f"{mn:<20} {acc:>12} {f1:>12} {auc:>12}")
    print("="*70)
    save_json(all_results, os.path.join(LOGS_DIR, "all_models_summary.json"))

    if not args.skip_referral:
        best_model = models_to_run[0]
        train_referral_model(best_model, device)

    print("\nAll done! Run: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
