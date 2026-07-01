"""
Module 7 — Risk-Based Clinical Referral
MLP combining classifier probabilities, morphology, and MC uncertainty.
"""
import os, numpy as np
import torch, torch.nn as nn
from dataclasses import dataclass
from config import N_CLASSES, CLASS_NAMES, CLASS_SEVERITY, REFERRAL_TIERS, MODELS_DIR

@dataclass
class ReferralDecision:
    risk_score:       float
    urgency:          str
    specialist:       str
    action:           str
    high_uncertainty: bool
    disclaimer: str = (
        "MEDICAL DISCLAIMER: This output is for research and decision-support "
        "purposes only. It does not constitute a medical diagnosis and must be "
        "reviewed by a licensed dermatologist before any clinical decision is made."
    )
    def to_dict(self):
        return {"risk_score": round(self.risk_score,4), "urgency": self.urgency,
                "specialist": self.specialist, "action": self.action,
                "high_uncertainty": self.high_uncertainty, "disclaimer": self.disclaimer}

def risk_to_decision(score, high_unc=False):
    for thr, urg, spec, act in REFERRAL_TIERS:
        if score <= thr:
            return ReferralDecision(score, urg, spec, act, high_unc)
    return ReferralDecision(score, "Critical / Urgent",
                            "Oncology / Surgical Dermatology",
                            "Immediate referral within 48-72 hours; biopsy evaluation",
                            high_unc)

# 6D probs + 6D morph + 1D max_variance + 1D pred_class_norm = 14D
INPUT_DIM = N_CLASSES + 6 + 1 + 1

class ReferralMLP(nn.Module):
    def __init__(self, in_dim=INPUT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(64, 32),     nn.ReLU(True),
            nn.Linear(32, 1),      nn.Sigmoid(),
        )
    def forward(self, x): return self.net(x).squeeze(-1)

def build_features(probs, morph, var, pred_cls):
    var_s = var.max(axis=1, keepdims=True) if var.ndim==2 else var.reshape(-1,1)
    pn    = (pred_cls / (N_CLASSES-1)).reshape(-1,1)
    return np.hstack([probs, morph, var_s, pn]).astype(np.float32)

def severity_labels(pred_cls, var, morph_sev, thr=0.02):
    sev_map = {i: (1 if CLASS_SEVERITY[CLASS_NAMES[i]]=="high" else
                   0.5 if CLASS_SEVERITY[CLASS_NAMES[i]]=="medium" else 0)
               for i in range(N_CLASSES)}
    cs  = np.array([sev_map[c] for c in pred_cls])
    hv  = var.max(axis=1)>thr if var.ndim==2 else var>thr
    return ((cs>0.5) | hv | (morph_sev>0.5)).astype(np.float32)

class ReferralTrainer:
    def __init__(self, model, device, save_dir=MODELS_DIR):
        self.model = model.to(device); self.device = device; self.save_dir = save_dir
        self.opt   = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.crit  = nn.BCELoss()

    def fit(self, X_tr, y_tr, X_va, y_va, epochs=100, bs=64, patience=15):
        from torch.utils.data import TensorDataset, DataLoader
        tr_dl = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr)),
                           batch_size=bs, shuffle=True)
        va_dl = DataLoader(TensorDataset(torch.FloatTensor(X_va), torch.FloatTensor(y_va)),
                           batch_size=bs)
        best, ni = 1e9, 0
        for ep in range(1, epochs+1):
            self.model.train()
            for xb,yb in tr_dl:
                xb,yb = xb.to(self.device), yb.to(self.device)
                l = self.crit(self.model(xb), yb)
                self.opt.zero_grad(); l.backward(); self.opt.step()
            self.model.eval(); vl=0
            with torch.no_grad():
                for xb,yb in va_dl:
                    vl += self.crit(self.model(xb.to(self.device)),yb.to(self.device)).item()
            vl /= len(va_dl)
            if vl < best:
                best=vl; ni=0
                torch.save(self.model.state_dict(),
                           os.path.join(self.save_dir,"best_referral.pt"))
            else:
                ni+=1
                if ni>=patience: print(f"  Referral early stop ep{ep}"); break
            if ep%10==0: print(f"  [Referral] Ep{ep} val_loss={vl:.4f}")

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        return self.model(torch.FloatTensor(X).to(self.device)).cpu().numpy()

def make_decision(model, probs, morph_vec, var, pred_cls, device, thr=0.02):
    X  = build_features(probs[None], morph_vec[None], var[None], np.array([pred_cls]))
    rs = float(model(torch.FloatTensor(X).to(device)).item())
    mv = float(var.max()) if var.ndim>0 else float(var)
    return risk_to_decision(rs, mv>thr)
