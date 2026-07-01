"""
Module 2 — Morphological Feature Extraction (ABCD rule)
Works on any binary mask even without a dedicated segmentation model.
"""
import numpy as np, cv2
from dataclasses import dataclass

@dataclass
class ABCDFeatures:
    area_ratio:          float
    asymmetry_index:     float
    border_irregularity: float
    diameter_estimate:   float
    solidity:            float
    eccentricity:        float

    def to_vector(self):
        return np.array([self.area_ratio, self.asymmetry_index,
                         self.border_irregularity, self.diameter_estimate,
                         self.solidity, self.eccentricity], dtype=np.float32)

def extract(mask):
    mask_u8 = (mask > 0).astype(np.uint8)
    H, W    = mask_u8.shape
    _, lbs, stats, cents = cv2.connectedComponentsWithStats(mask_u8, 8)
    if stats.shape[0] < 2:
        return ABCDFeatures(0,0,1,0,0,0)
    fg      = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    lesion  = (lbs == fg).astype(np.uint8)
    A       = int(lesion.sum())
    area_r  = A / (H*W)
    cnts, _ = cv2.findContours(lesion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return ABCDFeatures(area_r,0,1,0,0,0)
    cnt = max(cnts, key=cv2.contourArea)
    P   = cv2.arcLength(cnt, True)
    bi  = (P**2) / (4*np.pi*A + 1e-8)
    diam= 2*np.sqrt(A/np.pi)
    cx,cy = int(cents[fg][0]), int(cents[fg][1])
    def asym(a,b): return 1 - min(a,b)/(max(a,b)+1e-8)
    ai = (asym(lesion[:cy,:].sum(), lesion[cy:,:].sum()) +
          asym(lesion[:,:cx].sum(), lesion[:,cx:].sum())) / 2
    hull = cv2.convexHull(cnt)
    sol  = A / (cv2.contourArea(hull) + 1e-8)
    ecc  = 0.0
    if len(cnt) >= 5:
        _, (MA,ma), _ = cv2.fitEllipse(cnt)
        ecc = np.sqrt(1-(min(MA,ma)/(max(MA,ma)+1e-8))**2)
    return ABCDFeatures(float(area_r), float(ai), float(bi),
                        float(diam), float(min(sol,1.0)), float(ecc))

def otsu_mask(img_np):
    """
    Improved skin lesion mask using multi-step approach:
    1. Convert to LAB and use A+B channels (capture redness/pigmentation)
    2. Otsu on grayscale, pick whichever version keeps the central region
    3. Morphological cleanup to remove noise and fill holes
    4. Keep only the largest connected component
    """
    H, W = img_np.shape[:2]
    cx, cy = W // 2, H // 2

    # ── Step 1: Try LAB colour space (better for skin lesions) ──────────────
    lab  = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Combine A and B channels — lesions often differ in colour from skin
    ab   = np.abs(lab[:,:,1] - 128) + np.abs(lab[:,:,2] - 128)
    ab_u8 = cv2.normalize(ab, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ── Step 2: Also try grayscale Otsu (both inv and non-inv) ──────────────
    gray  = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    _, m_inv  = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, m_norm = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY     + cv2.THRESH_OTSU)
    _, m_ab   = cv2.threshold(ab_u8, 0, 1, cv2.THRESH_BINARY    + cv2.THRESH_OTSU)

    # Pick the mask whose central region has the most foreground pixels
    # (lesion should be roughly centred in a dermoscopy image)
    roi = (slice(cy//2, cy+cy//2), slice(cx//2, cx+cx//2))
    scores = {
        'inv':  m_inv[roi].sum(),
        'norm': m_norm[roi].sum(),
        'ab':   m_ab[roi].sum(),
    }
    best_key = max(scores, key=scores.get)
    m = {'inv': m_inv, 'norm': m_norm, 'ab': m_ab}[best_key]

    # ── Step 3: Morphological cleanup ────────────────────────────────────────
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  k_open)

    # ── Step 4: Keep only the largest connected component ────────────────────
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n_labels < 2:
        return m
    # Ignore background (label 0), find largest foreground component
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = (labels == largest).astype(np.uint8)

    # ── Step 5: Safety check — reject if mask covers >85% or <3% of image ───
    coverage = m.sum() / (H * W)
    if coverage > 0.85 or coverage < 0.03:
        # Fallback: simple centre-weighted threshold
        center_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.ellipse(center_mask, (cx, cy), (W//3, H//3), 0, 0, 360, 1, -1)
        m = center_mask

    return m

def severity_score(f):
    s = (f.asymmetry_index*0.25 +
         min((f.border_irregularity-1)/5,1)*0.25 +
         min(f.diameter_estimate/200,1)*0.25 +
         (1-f.solidity)*0.25)
    return float(np.clip(s,0,1))