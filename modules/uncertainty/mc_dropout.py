"""
Module 4 — Monte Carlo Dropout + Temperature Scaling
"""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from config import MC_PASSES, UNCERTAINTY_THRESHOLD

class MCDropout:
    def __init__(self, model, device, T=MC_PASSES, threshold=UNCERTAINTY_THRESHOLD):
        self.model = model; self.device = device
        self.T = T; self.threshold = threshold

    def _activate_dropout(self):
        for m in self.model.modules():
            if isinstance(m, nn.Dropout): m.train()

    @torch.no_grad()
    def predict(self, x):
        self.model.eval(); self._activate_dropout()
        x = x.to(self.device)
        all_p = []
        for _ in range(self.T):
            all_p.append(F.softmax(self.model(x), dim=1).cpu().numpy())
        stacked = np.stack(all_p, 0)          # (T, B, C)
        mean    = stacked.mean(0)              # (B, C)
        var     = stacked.var(0)               # (B, C)
        return mean, var

    def predict_with_flag(self, x):
        mean, var = self.predict(x)
        flag = var.max(axis=1) > self.threshold
        return mean, var, flag


class TemperatureScaling(nn.Module):
    def __init__(self):
        super().__init__()
        self.T = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.T.clamp(min=1e-6)

    def fit(self, logits, labels, lr=0.01, max_iter=50):
        self.train()
        crit = nn.CrossEntropyLoss()
        opt  = torch.optim.LBFGS([self.T], lr=lr, max_iter=max_iter)
        def closure():
            opt.zero_grad()
            loss = crit(self.forward(logits), labels)
            loss.backward(); return loss
        opt.step(closure)
        self.eval()
        print(f"  [TemperatureScaling] T = {self.T.item():.4f}")
        return self.T.item()

    @torch.no_grad()
    def calibrate(self, logits):
        self.eval()
        return F.softmax(self.forward(logits), dim=1).cpu().numpy()


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []
    for imgs, lbs in loader:
        logits_all.append(model(imgs.to(device)).cpu())
        labels_all.append(lbs)
    return torch.cat(logits_all), torch.cat(labels_all)
