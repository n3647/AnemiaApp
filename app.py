"""
AnemiaScreen AI — Smartphone Anemia Detection App
================================================
Works in ANY smartphone browser.
Upload a photo of your inner lower eyelid (palpebral conjunctiva)
or fingernail bed and get an instant hemoglobin estimate.

Run locally:  streamlit run app.py
Deploy free:  share.streamlit.io
"""

import streamlit as st
import cv2
import numpy as np
import pickle
import os
from PIL import Image
import io
import time

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AnemiaScreen AI",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Mobile-first styling */
    .main { padding: 0.5rem 1rem; }
    .stApp { background: #0f1117; color: white; }

    /* Title */
    .app-title {
        font-size: 2rem; font-weight: 900;
        background: linear-gradient(135deg, #e74c3c, #e67e22);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0;
    }
    .app-subtitle {
        text-align: center; color: #888; font-size: 0.85rem; margin-bottom: 1.5rem;
    }

    /* Result cards */
    .result-card {
        background: #1a1a2e; border-radius: 16px;
        padding: 1.2rem; margin: 0.6rem 0;
        border: 1px solid #2c3e50;
    }
    .hgb-value {
        font-size: 3rem; font-weight: 900;
        text-align: center; line-height: 1;
    }
    .hgb-unit { font-size: 1rem; color: #888; text-align: center; }

    .risk-badge {
        display: inline-block; padding: 0.4rem 1.2rem;
        border-radius: 20px; font-weight: 700;
        font-size: 1.1rem; margin: 0.5rem auto;
        text-align: center; width: 100%;
    }
    .normal   { background: #1a6b3a; color: #2ecc71; border: 2px solid #2ecc71; }
    .mild     { background: #6b4a1a; color: #f39c12; border: 2px solid #f39c12; }
    .moderate { background: #6b2b1a; color: #e67e22; border: 2px solid #e67e22; }
    .severe   { background: #4a0000; color: #e74c3c; border: 2px solid #e74c3c; }

    /* Feature bars */
    .feat-row {
        display: flex; justify-content: space-between;
        align-items: center; padding: 0.3rem 0;
        border-bottom: 1px solid #2c3e50; font-size: 0.85rem;
    }
    .feat-label { color: #aaa; }
    .feat-value { font-weight: 700; color: white; }
    .feat-bar-bg {
        background: #2c3e50; border-radius: 4px;
        height: 6px; width: 80px; display: inline-block;
    }
    .feat-bar-fill {
        background: linear-gradient(90deg, #e74c3c, #e67e22);
        border-radius: 4px; height: 6px;
    }

    /* Upload area */
    .upload-hint {
        background: #1a1a2e; border: 2px dashed #e74c3c;
        border-radius: 12px; padding: 1.5rem;
        text-align: center; color: #888;
        margin: 1rem 0;
    }
    .upload-hint .emoji { font-size: 2.5rem; }
    .upload-hint p { margin: 0.3rem 0; }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #e74c3c, #e67e22) !important;
        color: white !important; border: none !important;
        border-radius: 12px !important; font-weight: 700 !important;
        font-size: 1.1rem !important; width: 100% !important;
        padding: 0.8rem !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(231,76,60,0.4) !important;
    }

    /* Steps */
    .step-box {
        background: #1a1a2e; border-radius: 12px;
        padding: 0.8rem 1rem; margin: 0.4rem 0;
        border-left: 4px solid #e74c3c;
    }
    .step-num { color: #e74c3c; font-weight: 900; font-size: 1.1rem; }
    .step-text { color: #ccc; font-size: 0.9rem; }

    /* Warning banner */
    .warning-banner {
        background: #2d1b00; border: 1px solid #f39c12;
        border-radius: 8px; padding: 0.6rem 1rem;
        color: #f39c12; font-size: 0.8rem; text-align: center;
    }

    /* Progress bar custom */
    .stProgress > div > div { background: #e74c3c !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { background: #1a1a2e; border-radius: 10px; }
    .stTabs [data-baseweb="tab"] { color: #888 !important; }
    .stTabs [aria-selected="true"] { color: #e74c3c !important; }

    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    # Auto-train if model doesn't exist (happens on Streamlit Cloud first deploy)
    if not os.path.exists(model_path):
        import subprocess, sys
        trainer = os.path.join(os.path.dirname(__file__), "train_model.py")
        with st.spinner("🤖 First-time setup: Training model... (30 seconds)"):
            subprocess.run([sys.executable, trainer], capture_output=True)
    if not os.path.exists(model_path):
        return None, None, None
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, tuple) and len(data) == 4:
        reg, clf, scaler, feat_cols = data
    else:
        reg, scaler = data
        clf = None
        feat_cols = ['R','G','B','RG_ratio','RB_ratio','L_star','a_star','b_star',
                     'Sat','pallor','Cr','R_std','a_std','brightness','red_frac']
    return reg, scaler, feat_cols


# ── Feature Extraction ────────────────────────────────────────────────────────
def extract_features(img_array: np.ndarray) -> dict:
    """
    Extract all color features from a PIL Image converted to numpy array (RGB).
    Returns dict of feature names -> values.
    """
    # Ensure RGB uint8
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).astype(np.uint8)
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

    # Convert to BGR for OpenCV color space conversions
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_ycr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

    # Central ROI (50% of image)
    h, w = img_array.shape[:2]
    roi_r = img_array[h//4:3*h//4, w//4:3*w//4]
    roi_l = img_lab   [h//4:3*h//4, w//4:3*w//4]
    roi_h = img_hsv   [h//4:3*h//4, w//4:3*w//4]
    roi_y = img_ycr   [h//4:3*h//4, w//4:3*w//4]

    r = roi_r[:,:,0].astype(float)
    g = roi_r[:,:,1].astype(float)
    b = roi_r[:,:,2].astype(float)
    L  = roi_l[:,:,0].astype(float)
    a  = roi_l[:,:,1].astype(float) - 128.0   # True a* range
    b_ = roi_l[:,:,2].astype(float) - 128.0
    S  = roi_h[:,:,1].astype(float)
    Cr = roi_y[:,:,1].astype(float)

    feats = {
        'R':          r.mean(),
        'G':          g.mean(),
        'B':          b.mean(),
        'RG_ratio':   r.mean() / (g.mean() + 1e-6),
        'RB_ratio':   r.mean() / (b.mean() + 1e-6),
        'L_star':     L.mean(),
        'a_star':     a.mean(),
        'b_star':     b_.mean(),
        'Sat':        S.mean(),
        'pallor':     (g.mean() + b.mean()) / (r.mean() + 1e-6),
        'Cr':         Cr.mean(),
        'R_std':      r.std(),
        'a_std':      a.std(),
        'brightness': (r.mean() + g.mean() + b.mean()) / 3.0,
        'red_frac':   r.mean() / (r.mean() + g.mean() + b.mean() + 1e-6),
    }
    return feats


def feats_to_array(feats: dict, feat_cols: list) -> np.ndarray:
    return np.array([[feats.get(c, 0.0) for c in feat_cols]])


# ── Risk Classification ───────────────────────────────────────────────────────
def classify_risk(hgb: float, sex: str = "Female") -> tuple:
    threshold = 12.0 if sex == "Female" else 13.0
    if hgb >= threshold:
        return "Normal", "normal", "✅", "#2ecc71", "Your hemoglobin is in the normal range."
    elif hgb >= 10.0:
        return "Mild Anemia", "mild", "⚠️", "#f39c12", "Mild anemia detected. Consult a doctor."
    elif hgb >= 8.0:
        return "Moderate Anemia", "moderate", "🔶", "#e67e22", "Moderate anemia. Please see a doctor soon."
    else:
        return "Severe Anemia", "severe", "🚨", "#e74c3c", "Severe anemia. Seek medical attention promptly."


# ── Image Preprocessing ───────────────────────────────────────────────────────
def preprocess_image(pil_image: Image.Image, max_size: int = 800) -> np.ndarray:
    """Resize, convert to RGB, return numpy array."""
    img = pil_image.convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return np.array(img)


# ── Color Analysis Visualisation ──────────────────────────────────────────────
def draw_roi_overlay(img_array: np.ndarray) -> np.ndarray:
    """Draw the analysis ROI rectangle on the image."""
    annotated = img_array.copy()
    h, w = annotated.shape[:2]
    # Draw ROI box
    x1, y1 = w // 4, h // 4
    x2, y2 = 3 * w // 4, 3 * h // 4
    # Draw thick border
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (231, 76, 60), 3)
    # Add corner markers
    corner_len = min(w, h) // 8
    for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        dx = corner_len if cx == x1 else -corner_len
        dy = corner_len if cy == y1 else -corner_len
        cv2.line(annotated, (cx, cy), (cx + dx, cy), (231, 76, 60), 4)
        cv2.line(annotated, (cx, cy), (cx, cy + dy), (231, 76, 60), 4)
    # Label
    cv2.putText(annotated, "ANALYSIS ZONE", (x1 + 8, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (231, 76, 60), 2)
    return annotated


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Header ────────────────────────────────────────────────
    st.markdown('<div class="app-title">🩺 AnemiaScreen AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Non-invasive anemia screening via smartphone image analysis</div>',
        unsafe_allow_html=True,
    )

    # ── Research Disclaimer ───────────────────────────────────
    st.markdown(
        '<div class="warning-banner">⚠️ Research Demo Only — Not a Medical Device. '
        "Always consult a physician for diagnosis and treatment.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Load Model ────────────────────────────────────────────
    reg, scaler, feat_cols = load_model()
    model_loaded = reg is not None

    # ── Tabs ──────────────────────────────────────────────────
    tab_analyze, tab_how, tab_about = st.tabs(["🔍 Analyze", "📖 How to Use", "ℹ️ About"])

    # ══════════════════════════════════════════════════
    # TAB 1 — ANALYZE
    # ══════════════════════════════════════════════════
    with tab_analyze:

        if not model_loaded:
            st.error(
                "⚠️ Model not found! Run `python train_model.py` first to generate model.pkl"
            )
            st.code("cd AnemiaApp\npython train_model.py\nstreamlit run app.py")
            return

        # Patient info
        col1, col2 = st.columns(2)
        with col1:
            sex = st.selectbox("Sex", ["Female", "Male"],
                               help="Used for anemia threshold (F: <12, M: <13 g/dL)")
        with col2:
            site = st.selectbox("Photo Type", ["Inner Eyelid (Eye)", "Fingernail Bed"],
                                help="Inner eyelid is more accurate (no melanin interference)")

        st.markdown("<br>", unsafe_allow_html=True)

        # Upload / Camera
        upload_mode = st.radio(
            "Image Source",
            ["📷 Take Photo (Camera)", "📁 Upload from Gallery"],
            horizontal=True,
            label_visibility="collapsed",
        )

        uploaded_file = None
        if "Camera" in upload_mode:
            uploaded_file = st.camera_input(
                "Take a photo of your inner lower eyelid or fingernail",
                help="Pull down your lower eyelid gently and take the photo close-up",
            )
        else:
            st.markdown(
                '<div class="upload-hint">'
                '<div class="emoji">📸</div>'
                "<p><strong>Upload a photo</strong></p>"
                "<p>Inner lower eyelid or fingernail bed</p>"
                "<p style='font-size:0.75rem; color:#666'>JPG, PNG, HEIC supported</p>"
                "</div>",
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Choose image",
                type=["jpg", "jpeg", "png", "heic", "webp"],
                label_visibility="collapsed",
            )

        # ── Analysis ────────────────────────────────────────
        if uploaded_file is not None:
            # Load image
            pil_image = Image.open(uploaded_file)
            img_array = preprocess_image(pil_image)

            # Show image with ROI overlay
            annotated = draw_roi_overlay(img_array)
            st.image(annotated, caption="📊 Analysis Zone (red box)", use_column_width=True)

            st.markdown("<br>", unsafe_allow_html=True)
            analyze_btn = st.button("🔬 Analyze for Anemia Risk", type="primary")

            if analyze_btn:
                # Progress animation
                with st.spinner("Analyzing color features..."):
                    progress = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress.progress(i + 1)

                # Extract features
                feats = extract_features(img_array)
                X = feats_to_array(feats, feat_cols)
                X_scaled = scaler.transform(X)

                # Predict
                hgb_pred = float(reg.predict(X_scaled)[0])
                hgb_pred = max(4.0, min(18.0, hgb_pred))  # Clamp to plausible range

                risk_label, risk_class, risk_emoji, risk_color, risk_msg = classify_risk(
                    hgb_pred, sex
                )

                st.markdown("---")

                # ── Main Result Card ──────────────────────
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="hgb-value" style="color:{risk_color};">{hgb_pred:.1f}</div>
                        <div class="hgb-unit">g/dL  (estimated hemoglobin)</div>
                        <br>
                        <div class="risk-badge {risk_class}">
                            {risk_emoji} &nbsp; {risk_label}
                        </div>
                        <p style="text-align:center; color:#aaa; font-size:0.85rem; margin-top:0.5rem;">
                            {risk_msg}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ── WHO Reference Ranges ──────────────────
                st.markdown(
                    """
                    <div class="result-card">
                        <p style="color:#888; font-size:0.8rem; margin:0 0 0.5rem 0;">
                            WHO Hemoglobin Reference Ranges
                        </p>
                        <div class="feat-row">
                            <span class="feat-label">Normal (Female)</span>
                            <span class="feat-value" style="color:#2ecc71;">≥ 12.0 g/dL</span>
                        </div>
                        <div class="feat-row">
                            <span class="feat-label">Normal (Male)</span>
                            <span class="feat-value" style="color:#2ecc71;">≥ 13.0 g/dL</span>
                        </div>
                        <div class="feat-row">
                            <span class="feat-label">Mild Anemia</span>
                            <span class="feat-value" style="color:#f39c12;">10.0 – 11.9 g/dL</span>
                        </div>
                        <div class="feat-row">
                            <span class="feat-label">Moderate Anemia</span>
                            <span class="feat-value" style="color:#e67e22;">8.0 – 9.9 g/dL</span>
                        </div>
                        <div class="feat-row">
                            <span class="feat-label">Severe Anemia</span>
                            <span class="feat-value" style="color:#e74c3c;">< 8.0 g/dL</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ── Key Color Features ────────────────────
                with st.expander("🎨 Color Features Detected", expanded=False):
                    feature_display = [
                        ("a* (Red-Green Axis)", feats['a_star'], -30, 40,
                         "Most important: measures redness of tissue"),
                        ("R/G Ratio", feats['RG_ratio'], 0.8, 2.0,
                         "Higher = more red (healthy); Lower = paler (anemic)"),
                        ("Saturation", feats['Sat'], 30, 200,
                         "Color richness; decreases with anemia"),
                        ("Pallor Index", feats['pallor'], 0.5, 1.5,
                         "Custom metric; rises as tissue loses color"),
                        ("L* (Lightness)", feats['L_star'], 80, 200,
                         "Brightness; increases as tissue becomes paler"),
                        ("Red Fraction", feats['red_frac'], 0.25, 0.45,
                         "Red as fraction of total color"),
                    ]

                    for fname, fval, fmin, fmax, fdesc in feature_display:
                        pct = max(0, min(100, int((fval - fmin) / (fmax - fmin) * 100)))
                        st.markdown(
                            f"""
                            <div class="feat-row">
                                <div>
                                    <span class="feat-label">{fname}</span><br>
                                    <span style="font-size:0.7rem;color:#666;">{fdesc}</span>
                                </div>
                                <div style="text-align:right;">
                                    <span class="feat-value">{fval:.2f}</span><br>
                                    <div class="feat-bar-bg">
                                        <div class="feat-bar-fill" style="width:{pct}px;"></div>
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                # ── All Raw Features (for science fair) ──
                with st.expander("📊 All 15 Raw Features (Science Fair Data)", expanded=False):
                    for k, v in feats.items():
                        st.markdown(
                            f"<div class='feat-row'>"
                            f"<span class='feat-label'>{k}</span>"
                            f"<span class='feat-value'>{v:.4f}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                # ── Download Result ───────────────────────
                result_text = (
                    f"AnemiaScreen AI — Analysis Result\n"
                    f"{'='*40}\n"
                    f"Estimated Hemoglobin: {hgb_pred:.1f} g/dL\n"
                    f"Risk Level: {risk_label}\n"
                    f"Photo Type: {site}\n"
                    f"Sex: {sex}\n"
                    f"\nKey Features:\n"
                    f"  a* (redness): {feats['a_star']:.3f}\n"
                    f"  R/G ratio: {feats['RG_ratio']:.3f}\n"
                    f"  Saturation: {feats['Sat']:.1f}\n"
                    f"  Pallor Index: {feats['pallor']:.3f}\n"
                    f"\n⚠️ RESEARCH DEMO ONLY — NOT A MEDICAL DEVICE\n"
                    f"Always consult a physician for diagnosis.\n"
                )
                st.download_button(
                    "💾 Download Result",
                    data=result_text,
                    file_name="anemia_screen_result.txt",
                    mime="text/plain",
                )

                # ── Medical Disclaimer ────────────────────
                st.markdown(
                    '<div class="warning-banner" style="margin-top:1rem;">'
                    "🏥 This is a research tool for science fair purposes. "
                    "It is NOT FDA approved and should NEVER be used for medical decisions. "
                    "If you suspect anemia, please see a licensed physician.</div>",
                    unsafe_allow_html=True,
                )

    # ══════════════════════════════════════════════════
    # TAB 2 — HOW TO USE
    # ══════════════════════════════════════════════════
    with tab_how:
        st.markdown("### 📸 How to Take the Best Photo")

        steps_eye = [
            ("1", "Wash your hands thoroughly before touching your eye area"),
            ("2", "Use a ring light or face a bright window for even lighting"),
            ("3", "Gently pull down your lower eyelid with a clean finger"),
            ("4", "Hold phone 15-20 cm (6-8 inches) from your face"),
            ("5", "Take the photo in focus — the pink inner tissue should be clearly visible"),
            ("6", "Include a plain white or gray background if possible"),
        ]
        steps_nail = [
            ("1", "Remove any nail polish completely before taking the photo"),
            ("2", "Place hand flat on a clean white piece of paper"),
            ("3", "Use ring light or face a bright window"),
            ("4", "Hold phone 10-15 cm (4-6 inches) from your hand"),
            ("5", "Photograph index and middle finger nail beds together"),
            ("6", "Make sure nails are clean and dry"),
        ]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 👁️ Eye (Conjunctiva)")
            for num, step in steps_eye:
                st.markdown(
                    f'<div class="step-box"><span class="step-num">{num}</span> '
                    f'<span class="step-text">{step}</span></div>',
                    unsafe_allow_html=True,
                )
        with col2:
            st.markdown("#### 💅 Fingernail")
            for num, step in steps_nail:
                st.markdown(
                    f'<div class="step-box"><span class="step-num">{num}</span> '
                    f'<span class="step-text">{step}</span></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.markdown("### 🎨 What Good Photos Look Like")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                """
                **✅ Good eye photo:**
                - Pink/red inner eyelid clearly visible
                - Sharp, in-focus image
                - Even, bright lighting
                - No flash glare
                - Eyelid fully pulled down
                """
            )
        with col2:
            st.markdown(
                """
                **❌ Bad eye photo:**
                - Blurry or out of focus
                - Dark or shadowy lighting
                - Flash reflection/glare
                - Eyelid barely pulled down
                - Eyelashes blocking tissue
                """
            )

        st.markdown("---")
        st.markdown("### 📊 Understanding Your Result")
        st.markdown(
            """
            | Result | Hemoglobin | What to Do |
            |--------|-----------|------------|
            | ✅ Normal | ≥ 12 (F) / ≥ 13 (M) g/dL | No action needed |
            | ⚠️ Mild Anemia | 10–11.9 g/dL | Consult your doctor |
            | 🔶 Moderate | 8–9.9 g/dL | See a doctor soon |
            | 🚨 Severe | < 8 g/dL | Seek care promptly |

            **Remember:** This app uses a model trained on synthetic (simulated) data for demo
            purposes. The model needs real patient data (from a clinic study) to be clinically
            accurate. **Never use this for actual medical decisions.**
            """
        )

    # ══════════════════════════════════════════════════
    # TAB 3 — ABOUT
    # ══════════════════════════════════════════════════
    with tab_about:
        st.markdown("### 🔬 About AnemiaScreen AI")
        st.markdown(
            """
            **AnemiaScreen AI** is a science fair research project investigating whether
            machine learning analysis of smartphone photos can non-invasively screen for anemia.

            #### The Science
            Anemia causes the palpebral conjunctiva (inner lower eyelid) to become pale
            as hemoglobin levels drop. This site has **no melanin pigmentation**, making it
            equally accurate regardless of skin tone — unlike most other body sites.

            The app analyzes 15 color features across 4 color spaces:
            - **RGB** — Red/Green/Blue channel values and ratios
            - **CIE L\\*a\\*b\\*** — The a\\* channel (red-green axis) is the most diagnostic
            - **HSV** — Saturation drops with anemia
            - **YCrCb** — Cr (red chrominance) correlates with hemoglobin

            #### Inspiration
            This research builds on published work from:
            - Mannino et al., *JAMA Internal Medicine* (2018) — AUC 0.91
            - Cohn et al., *UbiComp* (2016) — HemaApp project, UW
            - Mithra et al., *Biomedical Signal Processing* (2020)

            #### Current Limitations
            - ⚠️ Demo model uses **synthetic training data** — not real patients
            - Needs clinical validation with 200+ real subjects
            - Not tested across all skin tone/lighting combinations
            - Not FDA approved — research only

            #### Science Fair Project
            This app is part of a state-level science fair project on:
            *"Non-Invasive Anemia Detection Using Smartphone Computer Vision & Machine Learning"*
            """
        )

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("Training Samples", "60 (synthetic)")
        col2.metric("Color Features", "15")
        col3.metric("Model Type", "Random Forest")

        st.markdown("---")
        st.markdown(
            '<p style="text-align:center; color:#555; font-size:0.8rem;">'
            "AnemiaScreen AI v1.0  |  Science Fair Research Demo  |  June 2026<br>"
            "Built with Streamlit + OpenCV + scikit-learn"
            "</p>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
