"""
Module 3 — Multi-Model Classification
MobileNetV2, EfficientNetB0, ResNet50, DenseNet121 with focal loss.
"""

import os, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
import timm
from tqdm import tqdm
from config import (N_CLASSES, CLASS_NAMES, MODELS_DIR,
                    PHASE1_LR, PHASE1_EPOCHS, PHASE2_LR, PHASE2_EPOCHS,
                    EARLY_STOP_PAT, WEIGHT_DECAY, FOCAL_GAMMA, BATCH_SIZE)

SUPPORTED = {
    "mobilenetv2":   "mobilenetv2_100",
    "efficientnetb0":"efficientnet_b0",
    "resnet50":      "resnet50",
    "densenet121":   "densenet121",
}

# ── Classification Head ───────────────────────────────────────────────────────

class ClassHead(nn.Module):
    def __init__(self, in_f, n=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_f, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.4),
            nn.Linear(512, 256),  nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(256, n),
        )
    def forward(self, x): return self.net(x)

# ── Main Model ────────────────────────────────────────────────────────────────

class SkinClassifier(nn.Module):
    def __init__(self, name="efficientnetb0", pretrained=True):
        super().__init__()
        assert name in SUPPORTED, f"Choose from {list(SUPPORTED)}"
        self.name     = name
        self.backbone = timm.create_model(SUPPORTED[name], pretrained=pretrained,
                                          num_classes=0, global_pool="avg")
        self.head     = ClassHead(self.backbone.num_features)

    def forward(self, x):
        return self.head(self.backbone(x))

    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = False

    def unfreeze_top(self, n=50):
        params = list(self.backbone.parameters())
        for p in params[-n:]: p.requires_grad = True

    def enable_dropout(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout): m.train()

# ── Focal Loss ────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=FOCAL_GAMMA):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        lp  = F.log_softmax(logits, dim=1)
        p   = lp.exp()
        w   = (1 - p) ** self.gamma
        los = -(w * lp)
        if self.alpha is not None:
            a = self.alpha.to(logits.device).unsqueeze(0).expand_as(los)
            los = a * los
        los = los.gather(1, targets.unsqueeze(1)).squeeze(1)
        return los.mean()

def class_weights(labels, n=N_CLASSES):
    c = np.bincount(labels, minlength=n).astype(float)
    w = 1.0 / (c + 1e-8)
    return torch.FloatTensor(w / w.sum() * n)

# ── Trainer ───────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, model, device, cw=None, save_dir=MODELS_DIR):
        self.model     = model.to(device)
        self.device    = device
        self.save_dir  = save_dir
        self.criterion = FocalLoss(alpha=cw)
        self.scaler    = GradScaler()
        self.best_f1   = 0.0
        self.history   = {"train_loss":[], "val_loss":[], "val_acc":[], "val_f1":[]}

    def _epoch(self, loader, opt=None, sched=None):
        train = opt is not None
        self.model.train(train)
        tot_loss, preds_all, labels_all = 0.0, [], []

        for imgs, labels in loader:
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            if train:
                with autocast():
                    out  = self.model(imgs)
                    loss = self.criterion(out, labels)
                opt.zero_grad(); self.scaler.scale(loss).backward()
                self.scaler.step(opt); self.scaler.update()
                if sched: sched.step()
            else:
                with torch.no_grad():
                    out  = self.model(imgs)
                    loss = self.criterion(out, labels)
            tot_loss   += loss.item()
            preds_all.append(out.argmax(1).cpu().numpy())
            labels_all.append(labels.cpu().numpy())

        return (tot_loss/len(loader),
                np.concatenate(preds_all), np.concatenate(labels_all))

    def _phase(self, tr, va, opt, sched, epochs, patience):
        from sklearn.metrics import f1_score, accuracy_score
        no_imp = 0
        for ep in range(1, epochs+1):
            tl, _, _       = self._epoch(tr, opt, sched)
            vl, vp, vl_gt  = self._epoch(va)
            vacc = accuracy_score(vl_gt, vp)
            vf1  = f1_score(vl_gt, vp, average="macro", zero_division=0)
            self.history["train_loss"].append(tl)
            self.history["val_loss"].append(vl)
            self.history["val_acc"].append(vacc)
            self.history["val_f1"].append(vf1)
            print(f"    Ep {ep:3d}/{epochs} | loss {tl:.4f}/{vl:.4f} | acc {vacc:.4f} | f1 {vf1:.4f}")
            if vf1 > self.best_f1:
                self.best_f1 = vf1
                torch.save(self.model.state_dict(),
                           os.path.join(self.save_dir, f"best_{self.model.name}.pt"))
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    print(f"    Early stop at epoch {ep}")
                    break

    def fit(self, tr_loader, va_loader):
        cos = lambda opt, ep: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=ep)

        print("  [Phase 1] Head-only")
        self.model.freeze_backbone()
        o1 = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                lr=PHASE1_LR, weight_decay=WEIGHT_DECAY)
        self._phase(tr_loader, va_loader, o1, cos(o1, PHASE1_EPOCHS),
                    PHASE1_EPOCHS, patience=999)

        print("  [Phase 2] Fine-tune")
        self.model.unfreeze_top(50)
        o2 = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                lr=PHASE2_LR, weight_decay=WEIGHT_DECAY)
        self._phase(tr_loader, va_loader, o2, cos(o2, PHASE2_EPOCHS),
                    PHASE2_EPOCHS, patience=EARLY_STOP_PAT)
        return self.history

    @torch.no_grad()
    def evaluate(self, loader):
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
        self.model.eval()
        preds, labels, probs = [], [], []
        for imgs, lbs in loader:
            out = self.model(imgs.to(self.device))
            p   = F.softmax(out, dim=1)
            preds.append(out.argmax(1).cpu().numpy())
            labels.append(lbs.numpy())
            probs.append(p.cpu().numpy())
        y_pred  = np.concatenate(preds)
        y_true  = np.concatenate(labels)
        y_probs = np.concatenate(probs)
        m = {
            "accuracy":  float(accuracy_score(y_true, y_pred)),
            "macro_f1":  float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "per_class_f1": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        }
        try:
            m["macro_auc"] = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
        except Exception: m["macro_auc"] = None
        return m, y_true, y_pred, y_probs
