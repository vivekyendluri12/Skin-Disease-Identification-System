# Skin Disease Detection System
**Explainable · Uncertainty-Aware · Clinically-Guided AI**

6 classes: Acne | Carcinoma | Eczema | Keratosis | Milia | Rosacea

---

## Quick Start

### 1. Install dependencies
```
pip install -r requirements.txt
```

### 2. Check your dataset path
Open `config.py` and confirm `DATA_ROOT` points to your folder:
```
DATA_ROOT = r"C:\Users\tatan\OneDrive\Desktop\skin_v2"
```
The folder should contain: `Acne/`, `Carcinoma/`, `Eczema/`, `Keratosis/`, `Milia/`, `Rosacea/`

### 3. Train
```
# Fast (fold 0 only, ~1-2 hours on GPU):
python train.py --model efficientnetb0

# Train all 4 models, full 5-fold CV:
python train.py --model all --folds 5
```

### 4. Evaluate (generates all figures)
```
python evaluate.py --model efficientnetb0
```

### 5. Run the app
```
streamlit run app/streamlit_app.py
```

### 6. Run tests
```
pytest tests/test_all.py -v
```

---

## Project Structure
```
skin_v2/
├── config.py                    ← All paths & hyperparameters (edit DATA_ROOT here)
├── train.py                     ← Master training script
├── evaluate.py                  ← Full evaluation + figures
├── requirements.txt
├── modules/
│   ├── data_pipeline.py         ← Dataset, augmentation, weighted sampling, 5-fold CV
│   ├── classification/
│   │   └── models.py            ← MobileNetV2, EfficientNetB0, ResNet50, DenseNet121
│   ├── features/
│   │   └── morphology.py        ← ABCD features from Otsu mask
│   ├── uncertainty/
│   │   └── mc_dropout.py        ← MC Dropout + Temperature Scaling
│   ├── explainability/
│   │   └── xai.py               ← Grad-CAM++, Score-CAM, IoU evaluation
│   ├── fairness/
│   │   └── fairness.py          ← Brightness-proxy fairness groups
│   └── referral/
│       └── referral.py          ← MLP risk scorer + clinical triage logic
├── app/
│   └── streamlit_app.py         ← Production deployment UI
├── utils/
│   ├── utils.py                 ← Seed, device, JSON helpers
│   ├── metrics.py               ← ECE, Brier, classification metrics
│   └── visualization.py         ← ROC curves, confusion matrix, heatmaps
├── tests/
│   └── test_all.py              ← Pytest unit tests for all modules
├── models/                      ← Saved checkpoints (created automatically)
└── experiments/                 ← Logs, figures, ablations (created automatically)
```

---

## Windows Tips
- Set `NUM_WORKERS = 0` in `config.py` if DataLoader errors occur (already set)
- If CUDA out of memory: reduce `BATCH_SIZE` from 32 to 16
- If download hangs: re-run `python train.py` — checkpointing saves progress

---

## Target Metrics
| Metric | Target |
|--------|--------|
| Macro AUC-ROC | > 0.92 |
| Macro F1 | > 0.82 |
| ECE (after calibration) | < 0.05 |
| F1 Disparity across groups | < 0.08 |
| App inference latency | < 3 s |

---

> **Medical Disclaimer**: All outputs are for research purposes only and must not
> be used as a substitute for professional medical diagnosis.

