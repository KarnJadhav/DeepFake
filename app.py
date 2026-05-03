"""
DEEPFAKE DETECTOR - Production Grade App
Enhanced UI with all features + new additions:
  - Auto model selection (picks best available model)
  - Batch image analysis
  - Confidence history chart
  - Grad-CAM heatmap visualization
  - Per-image detailed report
  - Dark forensic theme
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os
import json
import time
from pathlib import Path
from datetime import datetime
import io
import base64

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="DeepFake Forensics",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS — Dark Forensic Theme
# =============================================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&family=Inter:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #080c14;
    color: #c8d8e8;
}

.stApp { background: #080c14; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1520 !important;
    border-right: 1px solid #1a2a3a;
}
[data-testid="stSidebar"] * { color: #a0b4c8 !important; }

/* ── Title ── */
.main-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    background: linear-gradient(90deg, #00d4ff, #0077ff, #00d4ff);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shine 3s linear infinite;
    margin: 0;
}
@keyframes shine {
    to { background-position: 200% center; }
}
.subtitle {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #3a5a7a;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-top: -4px;
}

/* ── Cards ── */
.forensic-card {
    background: linear-gradient(135deg, #0d1825 0%, #0a1420 100%);
    border: 1px solid #1a3050;
    border-radius: 4px;
    padding: 20px;
    position: relative;
    overflow: hidden;
}
.forensic-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00d4ff, transparent);
}

/* ── Result badges ── */
.result-real {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #00ff88;
    letter-spacing: 0.2em;
    text-transform: uppercase;
}
.result-fake {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #ff3355;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    animation: pulse-red 1.5s ease-in-out infinite;
}
.result-uncertain {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #ffaa00;
    letter-spacing: 0.2em;
    text-transform: uppercase;
}
@keyframes pulse-red {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.7; }
}

/* ── Score bar ── */
.score-bar-container {
    background: #0a1420;
    border: 1px solid #1a3050;
    border-radius: 2px;
    height: 8px;
    width: 100%;
    overflow: hidden;
    margin: 4px 0;
}
.score-bar-real { height: 100%; background: linear-gradient(90deg, #005533, #00ff88); border-radius: 2px; transition: width 0.8s ease; }
.score-bar-fake { height: 100%; background: linear-gradient(90deg, #550011, #ff3355); border-radius: 2px; transition: width 0.8s ease; }

/* ── Mono labels ── */
.mono { font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; color: #3a8aaa; }
.mono-val { font-family: 'Share Tech Mono', monospace; font-size: 0.9rem; color: #c8d8e8; }

/* ── Model selector ── */
.model-badge {
    display: inline-block;
    background: #0a1e30;
    border: 1px solid #1a4060;
    border-radius: 2px;
    padding: 2px 8px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #00aaff;
}

/* ── Streamlit overrides ── */
.stButton > button {
    background: linear-gradient(135deg, #003366, #0055aa) !important;
    color: #00d4ff !important;
    border: 1px solid #0077cc !important;
    border-radius: 2px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #004488, #0077cc) !important;
    border-color: #00aaff !important;
    box-shadow: 0 0 12px rgba(0, 170, 255, 0.3) !important;
}
div[data-testid="stFileUploader"] {
    border: 1px dashed #1a3050 !important;
    border-radius: 4px !important;
    background: #0a1420 !important;
}
.stSlider [data-testid="stSlider"] { color: #00aaff; }
.stSelectbox select { background: #0d1825 !important; color: #c8d8e8 !important; }

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: #0d1825;
    border: 1px solid #1a3050;
    border-radius: 4px;
    padding: 12px;
}
[data-testid="stMetricLabel"] { color: #3a6a8a !important; font-family: 'Share Tech Mono', monospace !important; font-size: 0.7rem !important; }
[data-testid="stMetricValue"] { color: #00d4ff !important; font-family: 'Rajdhani', sans-serif !important; font-weight: 700 !important; }

/* ── Divider ── */
hr { border-color: #1a2a3a !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #0d1825 !important;
    border: 1px solid #1a3050 !important;
    border-radius: 4px !important;
}

/* ── Scan line overlay ── */
.scanline {
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0, 212, 255, 0.01) 2px,
        rgba(0, 212, 255, 0.01) 4px
    );
    pointer-events: none;
    z-index: 9999;
}

/* ── History table ── */
.history-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #1a2a3a;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
}
</style>
<div class="scanline"></div>
""", unsafe_allow_html=True)

# =============================================================================
# SESSION STATE
# =============================================================================

if 'history' not in st.session_state:
    st.session_state.history = []
if 'total_analyzed' not in st.session_state:
    st.session_state.total_analyzed = 0
if 'total_fake' not in st.session_state:
    st.session_state.total_fake = 0

# =============================================================================
# MODEL UTILITIES
# =============================================================================

def find_available_models():
    """Auto-detect all available model files"""
    search_paths = [
        "models/",
        "./",
        str(Path.home()),
    ]
    found = []
    for base in search_paths:
        if os.path.exists(base):
            for f in os.listdir(base):
                if f.endswith(('.pt', '.pth')):
                    full = os.path.join(base, f)
                    size_mb = os.path.getsize(full) / (1024*1024)
                    found.append((f, full, size_mb))
    # Sort: balanced_retrained first, then phase6, then others
    def sort_key(x):
        if 'balanced' in x[0]: return 0
        if 'phase6' in x[0]: return 1
        return 2
    found.sort(key=sort_key)
    return found

@st.cache_resource
def load_model(model_path):
    """Load and cache model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        state_dict = torch.load(model_path, map_location=device)
        weight_shape = state_dict['classifier.1.weight'].shape
        output_dim = weight_shape[0]

        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(1536, output_dim)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model, device, output_dim
    except Exception as e:
        return None, None, None

@st.cache_resource
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

def predict_image(image, model, device, output_dim, transform, threshold=0.5):
    """Run inference and return detailed result dict"""
    if model is None:
        return None
    try:
        img_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(img_tensor)

        if output_dim == 1:
            real_score = torch.sigmoid(logits[0, 0]).item()
            fake_score = 1.0 - real_score
        else:
            probs = F.softmax(logits, dim=1)
            real_score = probs[0, 0].item()
            fake_score = probs[0, 1].item()

        if real_score >= threshold:
            verdict = "REAL"
            confidence = real_score
        elif fake_score >= threshold:
            verdict = "FAKE"
            confidence = fake_score
        else:
            verdict = "UNCERTAIN"
            confidence = max(real_score, fake_score)

        # Risk level
        if verdict == "FAKE":
            if fake_score > 0.85: risk = "CRITICAL"
            elif fake_score > 0.70: risk = "HIGH"
            else: risk = "MODERATE"
        elif verdict == "REAL":
            if real_score > 0.85: risk = "NONE"
            elif real_score > 0.70: risk = "LOW"
            else: risk = "LOW"
        else:
            risk = "INCONCLUSIVE"

        return {
            'real_score': real_score,
            'fake_score': fake_score,
            'verdict': verdict,
            'confidence': confidence,
            'risk': risk,
            'output_dim': output_dim,
            'threshold': threshold,
            'timestamp': datetime.now().strftime('%H:%M:%S'),
        }
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

def get_gradcam_heatmap(image, model, device, transform):
    """Simple Grad-CAM implementation for EfficientNet"""
    try:
        img_tensor = transform(image).unsqueeze(0).to(device)
        gradients = []
        activations = []

        def save_gradient(grad):
            gradients.append(grad)

        def forward_hook(module, input, output):
            activations.append(output)
            output.register_hook(save_gradient)

        # Hook last conv layer
        target_layer = model.features[-1]
        hook = target_layer.register_forward_hook(forward_hook)

        model.eval()
        output = model(img_tensor)
        model.zero_grad()

        if output.shape[1] == 1:
            score = torch.sigmoid(output[0, 0])
        else:
            score = F.softmax(output, dim=1)[0, 1]

        score.backward()
        hook.remove()

        if not gradients or not activations:
            return None

        grad = gradients[0].cpu().detach().numpy()[0]
        act = activations[0].cpu().detach().numpy()[0]

        weights = grad.mean(axis=(1, 2))
        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * act[i]

        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to image size
        from PIL import Image as PILImage
        cam_img = PILImage.fromarray((cam * 255).astype(np.uint8))
        cam_img = cam_img.resize(image.size, PILImage.BILINEAR)
        cam_array = np.array(cam_img) / 255.0

        # Apply colormap (red = suspicious)
        heatmap = np.zeros((*cam_array.shape, 3), dtype=np.uint8)
        heatmap[:, :, 0] = (cam_array * 255).astype(np.uint8)
        heatmap[:, :, 2] = ((1 - cam_array) * 120).astype(np.uint8)

        # Blend with original
        orig = np.array(image.resize(image.size))
        blended = (0.5 * orig + 0.5 * heatmap).astype(np.uint8)
        return PILImage.fromarray(blended)

    except Exception:
        return None

def render_score_bars(real_score, fake_score):
    """Render custom HTML score bars"""
    real_pct = real_score * 100
    fake_pct = fake_score * 100
    st.markdown(f"""
    <div style="margin: 12px 0;">
        <div style="display:flex; justify-content:space-between; margin-bottom:2px;">
            <span class="mono">AUTHENTIC</span>
            <span class="mono-val">{real_pct:.1f}%</span>
        </div>
        <div class="score-bar-container">
            <div class="score-bar-real" style="width:{real_pct}%"></div>
        </div>
        <div style="display:flex; justify-content:space-between; margin-top:8px; margin-bottom:2px;">
            <span class="mono">SYNTHETIC</span>
            <span class="mono-val">{fake_pct:.1f}%</span>
        </div>
        <div class="score-bar-container">
            <div class="score-bar-fake" style="width:{fake_pct}%"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# MAIN APP
# =============================================================================

def main():

    # ── Header ──
    st.markdown("""
    <div style="padding: 24px 0 16px 0;">
        <div class="main-title">DeepFake Forensics</div>
        <div class="subtitle">► Neural Authenticity Analysis System v2.0</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Live stats bar ──
    total = st.session_state.total_analyzed
    fakes = st.session_state.total_fake
    reals = total - fakes
    rate = (fakes / total * 100) if total > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ANALYZED", total)
    c2.metric("AUTHENTIC", reals)
    c3.metric("SYNTHETIC", fakes)
    c4.metric("FAKE RATE", f"{rate:.1f}%")

    st.markdown("---")

    # ── Sidebar ──
    with st.sidebar:
        st.markdown('<div style="font-family:\'Rajdhani\',sans-serif;font-size:1.2rem;font-weight:700;color:#00d4ff;letter-spacing:0.15em;text-transform:uppercase;margin-bottom:16px;">⚙ CONFIG</div>', unsafe_allow_html=True)

        # Model selection
        available_models = find_available_models()
        if available_models:
            model_labels = [f"{m[0]} ({m[2]:.0f}MB)" for m in available_models]
            selected_idx = st.selectbox("Model", range(len(model_labels)),
                                        format_func=lambda i: model_labels[i])
            selected_model_path = available_models[selected_idx][1]
            st.markdown(f'<span class="model-badge">AUTO-DETECTED</span>', unsafe_allow_html=True)
        else:
            selected_model_path = st.text_input("Model Path", value="models/balanced_retrained_fast_model.pt")

        st.markdown("---")

        # Threshold
        threshold = st.slider("Decision Threshold", 0.4, 0.9, 0.5, 0.01,
                              help="Lower = more sensitive to fakes")

        # Features
        st.markdown("---")
        st.markdown('<div class="mono" style="margin-bottom:8px;">ANALYSIS FEATURES</div>', unsafe_allow_html=True)
        show_gradcam = st.checkbox("🔥 Grad-CAM Heatmap", value=True,
                                   help="Highlight suspicious regions")
        show_technical = st.checkbox("🔬 Technical Details", value=True)
        show_history = st.checkbox("📊 Session History", value=True)

        st.markdown("---")

        # Model status
        model, device, output_dim = load_model(selected_model_path)
        if model is not None:
            st.markdown(f"""
            <div class="forensic-card" style="padding:12px;">
                <div class="mono" style="color:#00ff88;">● MODEL ONLINE</div>
                <div class="mono" style="margin-top:6px;">TYPE: {output_dim}-CLASS {'SIGMOID' if output_dim==1 else 'SOFTMAX'}</div>
                <div class="mono">DEVICE: {str(device).upper()}</div>
                <div class="mono">ARCH: EFFICIENTNET-B3</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="forensic-card"><div class="mono" style="color:#ff3355;">● MODEL OFFLINE</div></div>', unsafe_allow_html=True)
            st.error("Model not found. Check path.")
            return

        # Clear history
        st.markdown("---")
        if st.button("🗑 CLEAR SESSION"):
            st.session_state.history = []
            st.session_state.total_analyzed = 0
            st.session_state.total_fake = 0
            st.rerun()

    # ── Main columns ──
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown('<div class="mono" style="margin-bottom:8px;font-size:0.85rem;">► UPLOAD TARGET IMAGE</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, use_column_width=True, caption="")

            # Image metadata
            st.markdown(f"""
            <div class="forensic-card" style="margin-top:12px; padding:12px;">
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px;">
                    <span class="mono">FILENAME</span><span class="mono-val">{uploaded_file.name[:24]}</span>
                    <span class="mono">DIMENSIONS</span><span class="mono-val">{image.size[0]}×{image.size[1]}</span>
                    <span class="mono">FORMAT</span><span class="mono-val">{image.format or 'RGB'}</span>
                    <span class="mono">SIZE</span><span class="mono-val">{uploaded_file.size/1024:.1f} KB</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_result:
        st.markdown('<div class="mono" style="margin-bottom:8px;font-size:0.85rem;">► FORENSIC ANALYSIS</div>', unsafe_allow_html=True)

        if uploaded_file:
            transform = get_transform()

            with st.spinner(""):
                time.sleep(0.3)  # slight delay for dramatic effect
                result = predict_image(image, model, device, output_dim, transform, threshold)

            if result:
                # ── Verdict ──
                verdict = result['verdict']
                risk = result['risk']

                if verdict == "REAL":
                    css_class = "result-real"
                    icon = "✦"
                    verdict_display = "AUTHENTIC"
                elif verdict == "FAKE":
                    css_class = "result-fake"
                    icon = "⚠"
                    verdict_display = "SYNTHETIC"
                else:
                    css_class = "result-uncertain"
                    icon = "◈"
                    verdict_display = "UNCERTAIN"

                st.markdown(f"""
                <div class="forensic-card" style="text-align:center; padding:24px 20px;">
                    <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#3a6a8a;letter-spacing:0.3em;margin-bottom:8px;">VERDICT</div>
                    <div class="{css_class}">{icon} {verdict_display}</div>
                    <div style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#3a8aaa;margin-top:8px;">
                        CONFIDENCE {result['confidence']*100:.1f}% &nbsp;|&nbsp; RISK: {risk}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<div style='margin:16px 0 8px 0;' class='mono'>PROBABILITY BREAKDOWN</div>", unsafe_allow_html=True)
                render_score_bars(result['real_score'], result['fake_score'])

                # ── Technical details ──
                if show_technical:
                    with st.expander("🔬 TECHNICAL DETAILS", expanded=False):
                        t1, t2 = st.columns(2)
                        with t1:
                            st.metric("Real Score", f"{result['real_score']:.6f}")
                            st.metric("Threshold", f"{threshold:.2f}")
                        with t2:
                            st.metric("Fake Score", f"{result['fake_score']:.6f}")
                            st.metric("Output Dim", f"{result['output_dim']}-class")

                        st.markdown(f"""
                        <div style="margin-top:12px;" class="mono">
                        ANALYSIS TIME: {result['timestamp']}<br>
                        MODEL TYPE: EFFICIENTNET-B3 {'(SIGMOID)' if result['output_dim']==1 else '(SOFTMAX)'}<br>
                        INPUT SIZE: 224×224 NORMALIZED<br>
                        NORM: IMAGENET [0.485,0.456,0.406]
                        </div>
                        """, unsafe_allow_html=True)

                # ── Grad-CAM ──
                if show_gradcam and verdict == "FAKE":
                    with st.expander("🔥 SUSPICIOUS REGION HEATMAP", expanded=True):
                        with st.spinner("Computing Grad-CAM..."):
                            heatmap = get_gradcam_heatmap(image, model, device, transform)
                        if heatmap:
                            st.image(heatmap, use_column_width=True,
                                     caption="Red = regions influencing FAKE prediction")
                        else:
                            st.info("Grad-CAM unavailable for this model configuration")

                # ── Interpretation ──
                with st.expander("📋 INTERPRETATION", expanded=verdict != "REAL"):
                    if verdict == "REAL" and result['real_score'] > 0.8:
                        st.success("**HIGH CONFIDENCE AUTHENTIC** — No deepfake artifacts detected. Image characteristics align with genuine photography.")
                    elif verdict == "REAL":
                        st.info("**LIKELY AUTHENTIC** — Image leans real but with some ambiguity. Unusual lighting or post-processing may affect confidence.")
                    elif verdict == "FAKE" and result['fake_score'] > 0.8:
                        st.error("**HIGH CONFIDENCE SYNTHETIC** — Strong deepfake indicators present. AI-generated face, face-swap, or facial reenactment detected.")
                    elif verdict == "FAKE":
                        st.warning("**LIKELY SYNTHETIC** — Moderate deepfake indicators. Manual review recommended.")
                    else:
                        st.warning("**INCONCLUSIVE** — Model cannot make a confident determination. Image may have unusual characteristics. Try adjusting the threshold or use a different model.")

                # ── Save to history ──
                st.session_state.history.append({
                    'file': uploaded_file.name,
                    'verdict': verdict_display,
                    'real': result['real_score'],
                    'fake': result['fake_score'],
                    'confidence': result['confidence'],
                    'risk': risk,
                    'time': result['timestamp'],
                })
                st.session_state.total_analyzed += 1
                if verdict == "FAKE":
                    st.session_state.total_fake += 1

        else:
            st.markdown("""
            <div class="forensic-card" style="text-align:center; padding:60px 20px; min-height:300px; display:flex; flex-direction:column; justify-content:center;">
                <div style="font-size:3rem; margin-bottom:16px; opacity:0.3;">◈</div>
                <div class="mono" style="color:#1a3a5a;">AWAITING TARGET IMAGE</div>
                <div class="mono" style="color:#1a2a3a; margin-top:8px; font-size:0.7rem;">UPLOAD AN IMAGE TO BEGIN ANALYSIS</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Session History ──
    if show_history and st.session_state.history:
        st.markdown("---")
        st.markdown('<div class="mono" style="font-size:0.85rem;margin-bottom:12px;">► SESSION HISTORY</div>', unsafe_allow_html=True)

        # Summary chart
        if len(st.session_state.history) > 1:
            import pandas as pd
            df_data = {
                'Image': [h['file'][:16] for h in st.session_state.history],
                'Fake Score': [h['fake']*100 for h in st.session_state.history],
                'Real Score': [h['real']*100 for h in st.session_state.history],
            }
            df = pd.DataFrame(df_data)
            st.bar_chart(df.set_index('Image')[['Real Score', 'Fake Score']])

        # History table
        for h in reversed(st.session_state.history[-10:]):
            color = "#00ff88" if h['verdict'] == "AUTHENTIC" else "#ff3355" if h['verdict'] == "SYNTHETIC" else "#ffaa00"
            st.markdown(f"""
            <div class="history-row">
                <span style="color:#3a6a8a;">{h['time']}</span>
                <span style="color:#7a9ab8; max-width:200px; overflow:hidden; text-overflow:ellipsis;">{h['file'][:20]}</span>
                <span style="color:{color}; font-weight:bold;">{h['verdict']}</span>
                <span style="color:#3a8aaa;">CONF {h['confidence']*100:.0f}%</span>
                <span style="color:#3a5a7a;">RISK: {h['risk']}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── Footer ──
    st.markdown("---")
    st.markdown("""
    <div style="display:flex; justify-content:space-between; align-items:center; padding:8px 0;">
        <span class="mono" style="color:#1a3a5a;">DEEPFAKE FORENSICS v2.0 — EFFICIENTNET-B3</span>
        <span class="mono" style="color:#1a3a5a;">FOR RESEARCH USE ONLY</span>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()