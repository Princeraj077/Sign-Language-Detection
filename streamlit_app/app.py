# ============================================
# app.py  —  Home Page
# Run: streamlit run app.py
# ============================================
import streamlit as st
import tensorflow as tf
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import CSS

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Sign Language Detector",
    page_icon   = "",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

st.markdown(CSS, unsafe_allow_html=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE       = r"C:\Users\princ\OneDrive\Documents\sign_language_detector"
MODEL_PATH = os.path.join(BASE, "models", "final_model.h5")
CLASS_JSON = os.path.join(BASE, "models", "class_indices.json")

# ─── Load Model (cached globally) ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    with open(CLASS_JSON, 'r') as f:
        class_map = json.load(f)
    return model, class_map

# ─── Title ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
  <h1> SIGN LANGUAGE DETECTOR</h1>
  <p>Real-time ASL + ISL hand gesture recognition using Deep Learning</p>
</div>
""", unsafe_allow_html=True)

# ─── Load model on startup ────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    try:
        model, class_map = load_model()
        st.success(f"Model loaded! — {len(class_map)} classes ready")
        model_ok = True
    except Exception as e:
        st.error(f"Could not load model: {e}")
        st.info("Check that `final_model.h5` and `class_indices.json` are in the models folder.")
        model_ok = False

st.markdown("---")

# ─── Stats Row ────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Accuracy",          "97.59%")
with c2:
    st.metric("Total Classes",     "39")
with c3:
    st.metric("Training Samples",  "98,400")
with c4:
    st.metric("Test Samples",      "123,000")
with c5:
    st.metric("Architecture",      "MobileNetV2")

st.markdown("---")

# ─── Navigation Cards ─────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div style="background:#1a1a2e;border:1px solid #00d4ff44;border-radius:14px;padding:24px;text-align:center;height:200px">
      <div style="font-size:2.5rem"></div>
      <div style="color:#00d4ff;font-size:1.1rem;font-weight:700;margin:12px 0 8px">Live Detection</div>
      <div style="color:#8892b0;font-size:0.85rem">Real-time webcam sign language detection with ASL/ISL language toggle</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="background:#1a1a2e;border:1px solid #a78bfa44;border-radius:14px;padding:24px;text-align:center;height:200px">
      <div style="font-size:2.5rem"></div>
      <div style="color:#a78bfa;font-size:1.1rem;font-weight:700;margin:12px 0 8px">Model Results</div>
      <div style="color:#8892b0;font-size:0.85rem">Training curves, confusion matrix, classification report and evaluation metrics</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style="background:#1a1a2e;border:1px solid #34d39944;border-radius:14px;padding:24px;text-align:center;height:200px">
      <div style="font-size:2.5rem"></div>
      <div style="color:#34d399;font-size:1.1rem;font-weight:700;margin:12px 0 8px">About</div>
      <div style="color:#8892b0;font-size:0.85rem">Project architecture, dataset info, model details and GitHub repository</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#4a5568;font-size:0.8rem">
  Use the sidebar to navigate between pages &nbsp;|&nbsp;
  github.com/Princeraj077/Sign-Language-Detection
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Sign Language Detector")
    st.markdown("---")
    st.markdown("**Navigate using the pages above**")
    st.markdown("""
-  Detection — Live webcam
-  Results — Model metrics
-  About — Project info
    """)
    st.markdown("---")
    st.markdown(f"**Model:** {'✅ Loaded' if model_ok else '❌ Not found'}")
    st.markdown("**Version:** 1.0.0")
    st.markdown("**Bennett University | 2026**")
