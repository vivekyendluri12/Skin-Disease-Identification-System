"""
Module 8 — Streamlit Deployment App
Run: streamlit run app/streamlit_app.py
"""
import os, sys, time, numpy as np, torch, cv2
import streamlit as st
import plotly.graph_objects as go
import matplotlib.cm as cmap
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from config import (CLASS_NAMES, CLASS_SEVERITY, N_CLASSES,
                    MODELS_DIR, IMAGENET_MEAN, IMAGENET_STD, UNCERTAINTY_THRESHOLD)
from modules.classification.models  import SkinClassifier, SUPPORTED
from modules.uncertainty.mc_dropout  import MCDropout
from modules.explainability.xai     import GradCAMPP, GradCAM, get_last_conv
from modules.features.morphology    import otsu_mask, extract
from modules.referral.referral      import ReferralMLP, make_decision, risk_to_decision
from utils.utils                    import get_device

DEVICE = get_device()

CLASS_DESC = {
    "Acne":      "Acne Vulgaris — inflammatory skin condition causing pimples",
    "Carcinoma": "Skin Carcinoma — malignant skin lesion requiring urgent evaluation",
    "Eczema":    "Eczema / Atopic Dermatitis — chronic inflammatory skin condition",
    "Keratosis": "Keratosis — thickened skin growth, may require monitoring",
    "Milia":     "Milia — small benign keratin cysts under the skin",
    "Rosacea":   "Rosacea — chronic skin condition causing redness and visible vessels",
}

RISK_COLORS = {"high": "#E74C3C", "medium": "#F39C12", "low": "#27AE60"}

SEVERITY_MAP = {
    "Acne":      ("Mild",     "#27AE60", "Topical treatment recommended"),
    "Carcinoma": ("Severe",   "#E74C3C", "Large affected area detected. Seek dermatologist consultation promptly"),
    "Eczema":    ("Moderate", "#F39C12", "Manage triggers and moisturise daily"),
    "Keratosis": ("Moderate", "#E67E22", "Monitor for changes; dermatologist review recommended"),
    "Milia":     ("Mild",     "#27AE60", "Benign condition; cosmetic treatment available"),
    "Rosacea":   ("Mild",     "#3498DB", "Manage triggers; topical treatment available"),
}

CLINICAL_DETAILS = {
    "Acne":      {"urgency":"ROUTINE",   "color":"#27AE60", "icon":"✅",
                  "label":"Schedule at your convenience",
                  "refer":"General Dermatologist",
                  "treatments":["Topical retinoids","Benzoyl peroxide","Oral antibiotics if severe","Diet modifications"]},
    "Carcinoma": {"urgency":"IMMEDIATE", "color":"#E74C3C", "icon":"🚨",
                  "label":"Seek medical attention TODAY",
                  "refer":"Oncologist / Emergency Dermatology",
                  "treatments":["Emergency biopsy","Full-body imaging","Systemic oncology treatment"]},
    "Eczema":    {"urgency":"MODERATE",  "color":"#F39C12", "icon":"⚠️",
                  "label":"Book within 2–3 weeks",
                  "refer":"Dermatologist / Allergist",
                  "treatments":["Topical corticosteroids","Emollients","Antihistamines","Allergen patch testing"]},
    "Keratosis": {"urgency":"MONITOR",   "color":"#E67E22", "icon":"🔍",
                  "label":"Book within 3–4 weeks",
                  "refer":"Senior Dermatologist",
                  "treatments":["Cryotherapy","Topical fluorouracil","Laser resurfacing","6-month skin checks"]},
    "Milia":     {"urgency":"ROUTINE",   "color":"#27AE60", "icon":"✅",
                  "label":"Schedule at your convenience",
                  "refer":"General Dermatologist (optional)",
                  "treatments":["Manual extraction","Topical retinol","Gentle cleansing","Often self-resolving"]},
    "Rosacea":   {"urgency":"ROUTINE",   "color":"#3498DB", "icon":"ℹ️",
                  "label":"Schedule at your convenience",
                  "refer":"Dermatologist",
                  "treatments":["Topical metronidazole","Oral doxycycline","Laser therapy","SPF 50+"]},
}

# ── Model caching ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading classifier...")
def load_classifier(name="efficientnetb0"):
    m    = SkinClassifier(name, pretrained=False)
    ckpt = os.path.join(MODELS_DIR, name, "fold0", f"best_{name}.pt")
    ok   = False
    if os.path.exists(ckpt):
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        ok = True
    return m.to(DEVICE).eval(), ok

@st.cache_resource(show_spinner="Loading referral model...")
def load_referral():
    m    = ReferralMLP()
    ckpt = os.path.join(MODELS_DIR, "best_referral.pt")
    if os.path.exists(ckpt):
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return m.to(DEVICE).eval()

def available_models():
    return [n for n in SUPPORTED
            if os.path.exists(os.path.join(MODELS_DIR, n, "fold0", f"best_{n}.pt"))]

# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess(img_pil, size=224):
    img = np.array(img_pil.convert("RGB").resize((size,size))).astype(np.float32)/255.
    img = (img - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    return torch.tensor(img.transpose(2,0,1)).unsqueeze(0).float()

# ── GradCAM ────────────────────────────────────────────────────────────────────

def run_gradcam(model, x, cls):
    """GradCAM++ using forward_features — bypasses global_pool for real spatial grads."""
    try:
        gcam = GradCAMPP(model)
        hm   = gcam(x.to(DEVICE), cls)
        gcam.remove()
        if hm is not None and float(hm.max()) > 0.05:
            return hm
    except Exception:
        pass
    # Fallback to standard GradCAM
    try:
        gcam2 = GradCAM(model)
        hm    = gcam2(x.to(DEVICE), cls)
        gcam2.remove()
        if hm is not None:
            return hm
    except Exception:
        pass
    return np.zeros((224,224), dtype=np.float32)

# ── UI components ──────────────────────────────────────────────────────────────

def uncertainty_badge(var):
    if var < 0.01:   c, l = "#27AE60", "Low"
    elif var < 0.02: c, l = "#F39C12", "Moderate"
    else:            c, l = "#E74C3C", "High"
    st.markdown(
        f'<span style="background:{c};color:white;padding:5px 14px;'
        f'border-radius:12px;font-weight:bold;font-size:14px;">'
        f'Uncertainty: {l} ({var:.4f})</span>', unsafe_allow_html=True)

def risk_gauge(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"valueformat":".2f", "font":{"size":52, "color":"#F0F6FC"}},
        gauge={
            "axis":{"range":[0,1], "tickwidth":1, "tickcolor":"#666"},
            "bar":{"color":"#2C3E50", "thickness":0.25},
            "bgcolor":"#0D1117",
            "borderwidth":0,
            "steps":[
                {"range":[0,.30],"color":"#27AE60"},
                {"range":[.30,.60],"color":"#F39C12"},
                {"range":[.60,.80],"color":"#E67E22"},
                {"range":[.80,1.0],"color":"#E74C3C"}
            ],
            "threshold":{
                "line":{"color":"white","width":3},
                "thickness":0.8,
                "value": score
            }
        },
        title={"text":"Clinical Risk Score", "font":{"size":14, "color":"#8B949E"}}
    ))
    fig.update_layout(
        height=260,
        margin=dict(t=55, b=0, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color":"#F0F6FC"}
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

def prob_chart(probs, title="Classification Probabilities"):
    labels = CLASS_NAMES
    colors = [RISK_COLORS[CLASS_SEVERITY[c]] for c in CLASS_NAMES]
    fig = go.Figure(go.Bar(
        x=probs, y=labels, orientation="h",
        marker_color=colors,
        text=[f"{p:.1%}" for p in probs], textposition="outside"))
    fig.update_layout(title=title, xaxis_range=[0,1.2], height=300,
                      margin=dict(t=40,b=20,l=100,r=80))
    st.plotly_chart(fig, use_container_width=True)

def top3_predictions(probs):
    """Show Top-3 predictions with medal icons and progress bars."""
    top3 = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:3]
    medals = ["🥇","🥈","🥉"]
    for rank, (idx, prob) in enumerate(top3):
        name = CLASS_NAMES[idx]
        col  = RISK_COLORS[CLASS_SEVERITY[name]]
        pct  = prob * 100
        st.markdown(f"""
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
            <span style="font-size:0.9em;color:#DDD;">{medals[rank]} {name}</span>
            <span style="font-size:0.9em;font-weight:700;color:{col};">{prob:.1%}</span>
          </div>
          <div style="background:#333;border-radius:4px;height:8px;">
            <div style="width:{pct:.1f}%;background:{col};border-radius:4px;height:8px;"></div>
          </div>
        </div>""", unsafe_allow_html=True)

def severity_grade(pred_name, confidence):
    """Severity badge matching reference screenshot style."""
    sev_label, sev_col, sev_note = SEVERITY_MAP.get(pred_name, ("Unknown","#888",""))
    st.markdown(f"""
    <div style="margin-top:10px;">
      <div style="font-size:0.8em;font-weight:700;color:#888;letter-spacing:0.08em;
                  text-transform:uppercase;margin-bottom:6px;">🏷️ Severity Grade</div>
      <span style="background:{sev_col}22;color:{sev_col};border:1px solid {sev_col}55;
                   padding:8px 16px;border-radius:8px;font-weight:700;font-size:0.95em;">
        {sev_label} | LAR: {confidence:.1%}
      </span>
      <p style="color:#999;font-size:0.85em;margin-top:8px;">{sev_note}</p>
    </div>""", unsafe_allow_html=True)

def referral_card(decision, pred_name):
    """Enhanced referral card — dark-theme safe using st.* widgets."""
    tier_colors = {
        "Low Risk":          "#27AE60",
        "Moderate Risk":     "#F39C12",
        "High Risk":         "#E67E22",
        "Critical / Urgent": "#E74C3C",
    }
    br      = tier_colors.get(decision.urgency, "#888")
    d       = CLINICAL_DETAILS.get(pred_name, {})
    urg_ico = d.get("icon", "🏥")
    urg_lbl = d.get("label", decision.action)
    refer   = d.get("refer", decision.specialist)
    treats  = d.get("treatments", [])

    # Urgency header — rgba background avoids 8-digit hex browser issues
    import re as _re
    def _hex_to_rgba(h, a):
        h = h.lstrip("#")
        r,g,b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
        return f"rgba({r},{g},{b},{a})"
    bg_rgba = _hex_to_rgba(br, 0.12)
    st.markdown(
        "<div style='border-left:5px solid " + br + ";padding:10px 14px;"
        "border-radius:6px;background:" + bg_rgba + ";margin-bottom:10px;'>"
        "<span style='font-size:1.1em;font-weight:700;color:" + br + ";'>"
        + urg_ico + " " + decision.urgency + "</span><br>"
        "<span style='font-size:0.87em;color:#aaa;'>" + urg_lbl + "</span>"
        "</div>",
        unsafe_allow_html=True
    )

    if decision.high_uncertainty:
        st.warning("⚠️ High uncertainty — expert review strongly recommended.")

    # Refer to — plain st.markdown, no background tricks
    st.markdown(
        "<p style='margin:4px 0;font-size:0.92em;color:#ccc;'>"
        "<b style='color:#eee;'>👨‍⚕️ Refer to:</b> " + refer + "</p>",
        unsafe_allow_html=True
    )

    # Treatment pills — dark-theme colours
    if treats:
        st.markdown("<p style='margin:8px 0 4px;font-size:0.85em;color:#aaa;'><b>💉 Treatment options:</b></p>",
                    unsafe_allow_html=True)
        pill_style = (
            "background:#1c3a5e;color:#7ec8e3;border:1px solid #2a5080;"
            "border-radius:5px;padding:4px 10px;font-size:0.82em;"
            "margin:2px;display:inline-block;"
        )
        pills_html = " ".join(
            "<span style='" + pill_style + "'>" + t + "</span>"
            for t in treats
        )
        st.markdown("<div style='margin-top:2px;'>" + pills_html + "</div>",
                    unsafe_allow_html=True)

    # Disclaimer
    st.markdown(
        "<p style='font-size:0.74em;color:#666;margin-top:12px;"
        "border-top:1px solid #333;padding-top:8px;'>"
        + decision.disclaimer + "</p>",
        unsafe_allow_html=True
    )

def ensemble_comparison(per_model, pred_name):
    """Show per-model predictions and agreement."""
    st.markdown("**🤝 Model Agreement**")
    cols = st.columns(len(per_model))
    for i, (nm, probs) in enumerate(per_model.items()):
        pm    = CLASS_NAMES[int(np.argmax(probs))]
        agree = pm == pred_name
        col_a = "#27AE60" if agree else "#E74C3C"
        cols[i].markdown(f"""
        <div style="text-align:center;border:2px solid {col_a};border-radius:8px;padding:8px;">
          <div style="font-size:0.75em;color:#888;">{nm}</div>
          <div style="font-size:1.3em;">{"✅" if agree else "❌"}</div>
          <div style="font-size:0.8em;color:{col_a};font-weight:700;">{pm}</div>
          <div style="font-size:0.75em;color:#aaa;">{float(probs[np.argmax(probs)]):.1%}</div>
        </div>""", unsafe_allow_html=True)

# ── Main app ───────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="Skin Disease Dx", page_icon="🔬", layout="wide")
    st.title("🔬 Skin Disease Identification System")
    st.markdown("*Explainable · Uncertainty-Aware · Ensemble-Powered · Clinically-Guided AI*")

    avail = available_models()

    with st.sidebar:
        st.header("⚙️ Settings")

        # Ensemble toggle
        use_ensemble = False
        if len(avail) > 1:
            use_ensemble = st.toggle("🏆 Ensemble Mode (all trained models)",
                                     value=True,
                                     help="Averages predictions from all trained models")
            if use_ensemble:
                st.success(f"Using {len(avail)} models: {', '.join(avail)}")

        model_choice = st.selectbox("Classifier Model", list(SUPPORTED.keys()),
                                    disabled=use_ensemble)
        alpha = st.slider("Grad-CAM Opacity", 0.1, 0.9, 0.45, 0.05)
        st.markdown("---")
        st.markdown("**Uncertainty Legend**")
        st.markdown("🟢 Low < 0.01 | 🟡 Moderate 0.01–0.02 | 🔴 High > 0.02")
        st.markdown("---")
        st.markdown("**Trained Models**")
        for n in SUPPORTED:
            ck = "✅" if n in avail else "⬜"
            st.markdown(f"{ck} {n}")
        st.markdown("---")
        st.markdown("**Classes**")
        for c in CLASS_NAMES:
            sev = CLASS_SEVERITY[c]
            dot = "🔴" if sev=="high" else "🟡" if sev=="medium" else "🟢"
            st.markdown(f"{dot} {c}")

    uploaded = st.file_uploader(
        "Upload a skin image (JPG/PNG)", type=["jpg","jpeg","png"])

    if uploaded is None:
        st.info("Upload an image to begin analysis.")
        st.markdown("""
        ### How it works
        1. **Pre-processing** — Image resized and normalised
        2. **Segmentation** — Otsu thresholding isolates lesion region
        3. **ABCD Features** — Morphological features extracted from mask
        4. **Classification** — Deep CNN predicts disease class
        5. **Uncertainty** — Monte Carlo Dropout quantifies confidence
        6. **Explainability** — Grad-CAM++ highlights decision regions
        7. **Referral** — Risk score drives clinical triage recommendation
        """)
        return

    # ── Analyze button ─────────────────────────────────────────────────────
    if not st.button("🔍 Analyze Image", type="primary", use_container_width=True):
        st.image(Image.open(uploaded), width=300, caption="Uploaded image — click Analyze to run")
        return

    timings = {}

    # ── Load models ────────────────────────────────────────────────────────
    active_model = model_choice if not use_ensemble else (avail[0] if avail else model_choice)
    clf, _   = load_classifier(active_model)
    ref_model = load_referral()
    mc        = MCDropout(clf, DEVICE, T=30)

    img_pil = Image.open(uploaded).convert("RGB")
    img_224 = np.array(img_pil.resize((224,224)))
    x       = preprocess(img_pil)

    # ── Segmentation ────────────────────────────────────────────────────────
    t0    = time.time()
    mask  = otsu_mask(img_224)
    feat  = extract(mask)
    timings["seg_ms"] = int((time.time()-t0)*1000)

    # Better overlay: teal tint + contour
    overlay_img = img_224.copy()
    teal = np.array([0, 200, 160], dtype=np.uint8)
    overlay_img[mask==1] = (overlay_img[mask==1]*0.78 + teal*0.22).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay_img, cnts, -1, (0,220,170), 2)

    # ── Classification ─────────────────────────────────────────────────────
    t1 = time.time()
    per_model = {}
    if use_ensemble and len(avail) > 1:
        all_probs = []
        for nm in avail:
            try:
                mod, ok = load_classifier(nm)
                if not ok: continue
                with torch.no_grad():
                    pr = F.softmax(mod(x.to(DEVICE)), dim=1).cpu().numpy()[0]
                all_probs.append(pr)
                per_model[nm] = pr
            except Exception:
                pass
        mean_p = np.mean(all_probs, axis=0) if all_probs else \
                 F.softmax(clf(x.to(DEVICE)), dim=1).detach().cpu().numpy()[0]
    else:
        # Use MC Dropout for single model
        mean_p_mc, var, flags = mc.predict_with_flag(x)
        mean_p = mean_p_mc[0]
        per_model = {active_model: mean_p}
    timings["cls_ms"] = int((time.time()-t1)*1000)

    # MC Dropout uncertainty (always on primary model)
    try:
        _, var, _ = mc.predict_with_flag(x)
        var_a = var[0]
    except Exception:
        var_a = np.zeros(N_CLASSES, dtype=np.float32)

    pred_cls  = int(np.argmax(mean_p))
    pred_name = CLASS_NAMES[pred_cls]
    confidence = float(mean_p[pred_cls])

    # ── Grad-CAM++ ─────────────────────────────────────────────────────────
    t2 = time.time()
    hm = run_gradcam(clf, x, pred_cls)
    timings["xai_ms"] = int((time.time()-t2)*1000)

    # ── Referral ───────────────────────────────────────────────────────────
    t3 = time.time()
    try:
        decision = make_decision(ref_model, mean_p, feat.to_vector(), var_a, pred_cls, DEVICE)
    except Exception:
        decision = risk_to_decision(float(confidence), bool(float(var_a.max()) > UNCERTAINTY_THRESHOLD))
    timings["ref_ms"]   = int((time.time()-t3)*1000)
    timings["total_ms"] = sum(timings.values())

    # ── Heatmap overlay ────────────────────────────────────────────────────
    # Jet colormap overlay — only apply color where activation is significant
    # Threshold low activations so background stays clean
    hm_thresh = np.where(hm > 0.2, hm, 0.0)           # ignore noise below 20%
    hm_norm   = hm_thresh / (hm_thresh.max() + 1e-8)  # renormalise
    hm_colored = (cmap.jet(hm_norm)[:,:,:3] * 255).astype(np.uint8)
    mask_3    = hm_norm[:,:,np.newaxis]
    # Where heatmap is strong: show color overlay; where weak: show original
    hm_over   = (mask_3 * alpha * hm_colored + (1 - mask_3 * alpha) * img_224).astype(np.uint8)

    # ══════════════════════════════════════════════════════════════════════
    # LAYOUT — original 3-column image panel + 2-column results
    # ══════════════════════════════════════════════════════════════════════
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Original Image")
        st.image(img_224, use_column_width=True)
    with c2:
        st.subheader("Lesion Mask Overlay")
        st.image(overlay_img, use_column_width=True)
    with c3:
        st.subheader("Grad-CAM++ Heatmap")
        st.image(hm_over, use_column_width=True)

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        sev_color = RISK_COLORS[CLASS_SEVERITY[pred_name]]
        mode_tag  = " (Ensemble)" if use_ensemble and len(per_model)>1 else ""
        st.markdown(
            f"### Prediction: <span style='color:{sev_color};font-weight:bold;'>"
            f"{pred_name}</span><span style='font-size:0.6em;color:#888;'>{mode_tag}</span>",
            unsafe_allow_html=True)
        st.caption(CLASS_DESC.get(pred_name, ""))
        uncertainty_badge(float(var_a.max()))
        st.markdown("")

        # ── NEW: Top-3 predictions
        st.markdown("##### 📊 Top-3 Predictions:")
        top3_predictions(mean_p)
        st.markdown("")

        # Full probability chart (collapsible)
        with st.expander("📈 All class probabilities"):
            title = "Ensemble Probabilities" if use_ensemble else "Classification Probabilities"
            prob_chart(mean_p, title)

        # ── NEW: Ensemble model agreement
        if use_ensemble and len(per_model) > 1:
            st.markdown("---")
            ensemble_comparison(per_model, pred_name)

    with right:
        risk_gauge(decision.risk_score)

        # ── NEW: Severity grade
        severity_grade(pred_name, confidence)
        st.markdown("")

        # ── Enhanced referral card with clinical details
        referral_card(decision, pred_name)

    st.markdown("---")

    with st.expander("🔬 ABCD Morphological Features"):
        cols = st.columns(3)
        cols[0].metric("Area Ratio",          f"{feat.area_ratio:.4f}")
        cols[1].metric("Asymmetry Index",     f"{feat.asymmetry_index:.4f}")
        cols[2].metric("Border Irregularity", f"{feat.border_irregularity:.3f}")
        cols[0].metric("Diameter (px)",       f"{feat.diameter_estimate:.1f}")
        cols[1].metric("Solidity",            f"{feat.solidity:.4f}")
        cols[2].metric("Eccentricity",        f"{feat.eccentricity:.4f}")

    with st.expander("⏱️ Inference Latency"):
        tc = st.columns(5)
        tc[0].metric("Segmentation",   f"{timings['seg_ms']} ms")
        tc[1].metric("Classification", f"{timings['cls_ms']} ms")
        tc[2].metric("XAI",            f"{timings['xai_ms']} ms")
        tc[3].metric("Referral",       f"{timings['ref_ms']} ms")
        tc[4].metric("Total",          f"{timings['total_ms']} ms",
                     delta="✅ < 3s" if timings["total_ms"]<3000 else "⚠️ > 3s")

if __name__ == "__main__":
    main()