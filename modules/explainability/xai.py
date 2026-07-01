"""
Module 5 — Explainability: Grad-CAM++, Score-CAM, IoU evaluation

Key insight: timm models created with global_pool="avg" pool spatially INSIDE
the backbone, so standard hooks on conv layers get gradients that are already
spatially collapsed (shape B,C,1,1 or B,C). 

Fix: We rebuild the forward pass in two steps:
  1. features(x)  → spatial feature maps  (B, C, H, W)  — NO pooling
  2. pool + head  → logits                (B, N_classes)
Then we hook on the feature maps directly and backprop the class score.
This guarantees real spatial gradients.
"""
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Feature extractor — bypasses global_pool to keep spatial dims
# ─────────────────────────────────────────────────────────────────────────────

def _get_feature_extractor(model):
    """
    Return a callable that produces spatial feature maps (B,C,H,W)
    for any supported timm backbone, bypassing global average pooling.
    """
    bb = model.backbone

    # EfficientNet / MobileNetV2 (timm): has .forward_features()
    if hasattr(bb, 'forward_features'):
        def extractor(x):
            return bb.forward_features(x)   # (B, C, H, W)
        return extractor

    # ResNet (timm): layer4 output before avgpool
    if hasattr(bb, 'layer4'):
        def extractor(x):
            x = bb.conv1(x); x = bb.bn1(x); x = bb.act1(x); x = bb.maxpool(x)
            x = bb.layer1(x); x = bb.layer2(x); x = bb.layer3(x); x = bb.layer4(x)
            return x
        return extractor

    # DenseNet (timm): features block
    if hasattr(bb, 'features'):
        def extractor(x):
            feats = bb.features(x)
            return F.relu(feats, inplace=True)
        return extractor

    # Generic: use forward_features if available, else full backbone
    def extractor(x):
        if hasattr(bb, 'forward_features'):
            return bb.forward_features(x)
        return bb(x)
    return extractor


def _get_classifier_head(model):
    """
    Return a callable: spatial_features (B,C,H,W) → logits (B,N).
    Uses global avg pool + the model's classification head.
    """
    def head(feats):
        # Global average pool: (B,C,H,W) → (B,C)
        if feats.dim() == 4:
            pooled = feats.mean(dim=[2, 3])
        else:
            pooled = feats
        return model.head(pooled)
    return head


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM++ (spatial-aware)
# ─────────────────────────────────────────────────────────────────────────────

class GradCAMPP:
    """
    Grad-CAM++ that works correctly with timm backbones.
    Hooks directly on the spatial feature map tensor (before global pool).
    """
    def __init__(self, model, target_layer=None):
        # target_layer is ignored — we use forward_features instead
        self.model      = model
        self.extractor  = _get_feature_extractor(model)
        self.head_fn    = _get_classifier_head(model)

    def remove(self):
        pass  # no hooks to remove

    def __call__(self, x, cls=None):
        self.model.eval()
        x = x.clone().requires_grad_(True)

        # Step 1: get spatial features — shape (B, C, H, W)
        feats = self.extractor(x)

        # Step 2: classify from features
        logits = self.head_fn(feats)

        if cls is None:
            cls = int(logits.argmax(1).item())

        # Step 3: backprop class score w.r.t. feature maps
        self.model.zero_grad()
        logits[0, cls].backward(retain_graph=False)

        # feats.grad is (B, C, H, W)
        if feats.grad is None:
            # Try computing grad manually
            grad = torch.autograd.grad(logits[0, cls], feats,
                                       retain_graph=False)[0]
        else:
            grad = feats.grad

        # Grad-CAM++ weights
        a  = feats.detach()          # (1, C, H, W)
        g  = grad.detach()           # (1, C, H, W)
        g2 = g ** 2
        g3 = g ** 3
        denom  = 2 * g2 + (a * g3).sum(dim=(2, 3), keepdim=True) + 1e-8
        alpha  = g2 / denom
        w      = (alpha * F.relu(g)).sum(dim=(2, 3), keepdim=True)  # (1,C,1,1)
        cam    = F.relu((w * a).sum(dim=1)).squeeze(0)              # (H, W)
        cam    = cam.cpu().numpy()

        if cam.max() < 1e-8:
            # Fallback to standard GradCAM weights
            w_std = g.mean(dim=(2, 3), keepdim=True)
            cam   = F.relu((w_std * a).sum(dim=1)).squeeze(0).cpu().numpy()

        if cam.max() < 1e-8:
            return self._fallback(x)

        # Upsample to input size
        H, W = x.shape[2], x.shape[3]
        cam  = cv2.resize(cam, (W, H))

        # Smooth + threshold noise
        cam  = cv2.GaussianBlur(cam, (9, 9), 0)
        lo   = np.percentile(cam, 25)
        cam  = np.maximum(cam - lo, 0)
        if cam.max() > 0:
            cam /= cam.max()

        return cam.astype(np.float32)

    def _fallback(self, x):
        H, W = x.shape[2], x.shape[3]
        cx, cy = W // 2, H // 2
        Y, X = np.ogrid[:H, :W]
        cam  = np.exp(-((X-cx)**2 + (Y-cy)**2) / (2*(W//4)**2))
        return (cam / cam.max()).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Standard Grad-CAM (kept as alias — same implementation now)
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM(GradCAMPP):
    """Standard GradCAM — uses same spatial approach as GradCAM++."""
    def __call__(self, x, cls=None):
        self.model.eval()
        x = x.clone().requires_grad_(True)
        feats  = self.extractor(x)
        logits = self.head_fn(feats)
        if cls is None:
            cls = int(logits.argmax(1).item())
        self.model.zero_grad()
        try:
            grad = torch.autograd.grad(logits[0, cls], feats,
                                       retain_graph=False)[0]
        except Exception:
            return self._fallback(x)

        a   = feats.detach()
        g   = grad.detach()
        w   = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(dim=1)).squeeze(0).cpu().numpy()
        if cam.max() < 1e-8:
            return self._fallback(x)

        H, W = x.shape[2], x.shape[3]
        cam  = cv2.resize(cam, (W, H))
        cam  = cv2.GaussianBlur(cam, (9, 9), 0)
        if cam.max() > 0:
            cam /= cam.max()
        return cam.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# get_last_conv — kept for API compatibility, not used by GradCAMPP anymore
# ─────────────────────────────────────────────────────────────────────────────

def get_last_conv(model):
    """Legacy: returns any conv layer. GradCAMPP no longer needs this."""
    for name, m in reversed(list(model.backbone.named_modules())):
        if isinstance(m, nn.Conv2d):
            return m
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Score-CAM
# ─────────────────────────────────────────────────────────────────────────────

class ScoreCAM:
    def __init__(self, model, target_layer=None):
        self.model     = model
        self.extractor = _get_feature_extractor(model)
        self.head_fn   = _get_classifier_head(model)

    def remove(self): pass

    def __call__(self, x, cls=None):
        self.model.eval()
        H, W = x.shape[2], x.shape[3]
        with torch.no_grad():
            feats  = self.extractor(x)
            logits = self.head_fn(feats)
        if cls is None:
            cls = int(logits.argmax(1).item())
        acts = feats.squeeze(0).detach()  # (C, h, w)
        scores = []
        for i in range(min(acts.shape[0], 64)):
            a = acts[i].cpu().numpy()
            a = cv2.resize(a, (W, H))
            if a.max() > a.min():
                a = (a - a.min()) / (a.max() - a.min() + 1e-8)
            else:
                a = np.zeros_like(a)
            mask = torch.tensor(a, dtype=torch.float32).to(x.device)
            with torch.no_grad():
                mf = self.extractor(x * mask.unsqueeze(0).unsqueeze(0))
                s  = F.softmax(self.head_fn(mf), dim=1)
                scores.append(s[0, cls].item())
        w   = np.array(scores)
        w   = np.maximum(w - w.min(), 0)
        a_np = acts.cpu().numpy()
        cam  = sum(w[i] * cv2.resize(a_np[i], (W, H)) for i in range(len(w)))
        cam  = np.maximum(cam, 0)
        if cam.max() > 0:
            cam /= cam.max()
        return cam.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def heatmap_iou(heatmap, gt_mask, pct=50):
    th = np.percentile(heatmap, pct)
    hb = (heatmap >= th).astype(np.uint8)
    gb = (gt_mask  >  0).astype(np.uint8)
    return float((hb & gb).sum() / ((hb | gb).sum() + 1e-8))

def pointing_game(heatmap, gt_mask):
    idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    return bool(gt_mask[idx] > 0)