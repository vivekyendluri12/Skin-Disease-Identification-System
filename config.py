"""
config.py - Central configuration for the Skin Disease Detection System.
Edit DATA_ROOT to match your extracted dataset path.
"""
import os

# ── PATHS ────────────────────────────────────────────────────────────────────
# Root folder containing Acne/, Carcinoma/, Eczema/, Keratosis/, Milia/, Rosacea/
DATA_ROOT = r"C:\Users\tatan\OneDrive\Desktop\skin_v2\Skin_Conditions"

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR      = os.path.join(BASE_DIR, "models")
EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")
LOGS_DIR        = os.path.join(EXPERIMENTS_DIR, "logs")
FIGURES_DIR     = os.path.join(EXPERIMENTS_DIR, "figures")
ABLATIONS_DIR   = os.path.join(EXPERIMENTS_DIR, "ablations")

for _d in [MODELS_DIR, LOGS_DIR, FIGURES_DIR, ABLATIONS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── CLASSES ──────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Acne", "Carcinoma", "Eczema", "Keratosis", "Milia", "Rosacea"]
N_CLASSES   = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

CLASS_SEVERITY = {
    "Acne":      "low",
    "Carcinoma": "high",
    "Eczema":    "medium",
    "Keratosis": "medium",
    "Milia":     "low",
    "Rosacea":   "low",
}

# ── IMAGE SETTINGS ───────────────────────────────────────────────────────────
IMG_SIZE      = 224
SEG_SIZE      = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── DATA SPLITS ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
N_FOLDS     = 5
SEED        = 42

# ── TRAINING HYPERPARAMS ─────────────────────────────────────────────────────
BATCH_SIZE     = 32
NUM_WORKERS    = 0       # use 0 on Windows to avoid DataLoader multiprocessing issues
PIN_MEMORY     = False   # set True only if using GPU on Linux

PHASE1_LR      = 1e-3
PHASE1_EPOCHS  = 10
PHASE2_LR      = 1e-5
PHASE2_EPOCHS  = 50
EARLY_STOP_PAT = 15
WEIGHT_DECAY   = 1e-4
FOCAL_GAMMA    = 2.0

# ── UNCERTAINTY ───────────────────────────────────────────────────────────────
MC_PASSES             = 50
UNCERTAINTY_THRESHOLD = 0.02

# ── REFERRAL TIERS ────────────────────────────────────────────────────────────
REFERRAL_TIERS = [
    (0.30, "Low Risk",          "None required",
     "Annual routine screening; continue self-monitoring"),
    (0.60, "Moderate Risk",     "General Dermatologist",
     "Appointment within 4-6 weeks; photograph and monitor"),
    (0.80, "High Risk",         "Senior Dermatologist",
     "Appointment within 1-2 weeks; consider dermoscopy"),
    (1.01, "Critical / Urgent", "Oncology / Surgical Dermatology",
     "Immediate referral within 48-72 hours; biopsy evaluation"),
]
