# ============================================
# pages/1_🤟_Detection.py  —  Live Detection
# ============================================
import streamlit as st
import tensorflow as tf
import json
import numpy as np
import cv2
import os
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessor import preprocess, decode_camera_input
from src.utils import (
    CSS, conf_color, conf_bar_html, pred_card_html,
    lang_badge_html, history_card_html, LANG_LABELS, LANG_COLORS
)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Detection | Sign Language",
    page_icon="🤟",
    layout="wide"
)
st.markdown(CSS, unsafe_allow_html=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE       = r"C:\Users\princ\OneDrive\Documents\sign_language_detector"
MODEL_PATH = os.path.join(BASE, "models", "final_model.h5")
CLASS_JSON = os.path.join(BASE, "models", "class_indices.json")
CONF_THRESH   = 0.75
SMOOTH_FRAMES = 5

# ─── Load Model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_JSON, 'r') as f:
        class_map = json.load(f)
    return model, class_map

try:
    model, class_map = load_model()
    model_loaded = True
except Exception as e:
    st.error(f"Model not found: {e}")
    model_loaded = False
    st.stop()

# ─── Session State ────────────────────────────────────────────────────────────
if "buffer"      not in st.session_state: st.session_state.buffer      = deque(maxlen=SMOOTH_FRAMES)
if "history"     not in st.session_state: st.session_state.history     = []
if "lang_mode"   not in st.session_state: st.session_state.lang_mode   = 0
if "frame_count" not in st.session_state: st.session_state.frame_count = 0
if "last_label"  not in st.session_state: st.session_state.last_label  = "---"
if "last_conf"   not in st.session_state: st.session_state.last_conf   = 0.0
if "last_top3"   not in st.session_state: st.session_state.last_top3   = []

# ─── Predict Function ─────────────────────────────────────────────────────────
def predict(frame):
    processed  = preprocess(frame)
    probs      = model.predict(processed, verbose=0)[0]
    st.session_state.buffer.append(probs)
    avg        = np.mean(list(st.session_state.buffer), axis=0)

    all_classes = [class_map[str(i)] for i in range(len(class_map))]
    filtered    = avg.copy()
    lang        = st.session_state.lang_mode

    if lang == 1:
        for i, c in enumerate(all_classes):
            if not (c.isalpha() or c in ['del','nothing','space']):
                filtered[i] = 0.0
    elif lang == 2:
        for i, c in enumerate(all_classes):
            if not (c.isdigit() or c.isalpha()):
                filtered[i] = 0.0

    top_idx    = int(np.argmax(filtered))
    confidence = float(filtered[top_idx])
    label      = class_map.get(str(top_idx), "?")

    top3_idx = np.argsort(filtered)[-3:][::-1]
    top3     = [(class_map.get(str(int(i)),"?"), float(filtered[i])) for i in top3_idx]

    if confidence < CONF_THRESH:
        label = "..."

    return label, confidence, top3

# ─── Title ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
  <h1>DETECTION</h1>
  <p>Place your hand in the camera frame and make a sign</p>
</div>
""", unsafe_allow_html=True)

# ─── Layout ───────────────────────────────────────────────────────────────────
col_cam, col_panel = st.columns([3, 1.4], gap="large")

# ─── CAMERA COLUMN ────────────────────────────────────────────────────────────
with col_cam:
    st.markdown('<div class="section-label">📷 Webcam Feed</div>', unsafe_allow_html=True)
    camera_frame = st.camera_input("", label_visibility="collapsed")

    if camera_frame:
        frame = decode_camera_input(camera_frame)
        label, conf, top3 = predict(frame)

        st.session_state.last_label  = label
        st.session_state.last_conf   = conf
        st.session_state.last_top3   = top3
        st.session_state.frame_count += 1

        # Add to history
        if (label != "..." and conf >= CONF_THRESH and (
            not st.session_state.history or
            st.session_state.history[-1]["label"] != label
        )):
            st.session_state.history.append({
                "label": label,
                "conf":  conf,
                "mode":  st.session_state.lang_mode
            })
            if len(st.session_state.history) > 12:
                st.session_state.history.pop(0)

# ─── PANEL COLUMN ─────────────────────────────────────────────────────────────
with col_panel:
    label = st.session_state.last_label
    conf  = st.session_state.last_conf
    top3  = st.session_state.last_top3

    # Prediction card
    st.markdown(pred_card_html(label, conf), unsafe_allow_html=True)
    if label not in ["---", "..."]:
        st.markdown(conf_bar_html(conf), unsafe_allow_html=True)

    # Language Toggle
    st.markdown("---")
    st.markdown('<div class="section-label">Language Mode</div>', unsafe_allow_html=True)
    st.markdown(lang_badge_html(st.session_state.lang_mode), unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    lc1, lc2, lc3 = st.columns(3)
    with lc1:
        if st.button("Both", use_container_width=True):
            st.session_state.lang_mode = 0
            st.session_state.buffer.clear()
            st.rerun()
    with lc2:
        if st.button("ASL", use_container_width=True):
            st.session_state.lang_mode = 1
            st.session_state.buffer.clear()
            st.rerun()
    with lc3:
        if st.button("ISL", use_container_width=True):
            st.session_state.lang_mode = 2
            st.session_state.buffer.clear()
            st.rerun()

    # Top 3 Predictions
    if top3:
        st.markdown("---")
        st.markdown('<div class="section-label">Top 3 Predictions</div>', unsafe_allow_html=True)
        medals = ["🥇","🥈","🥉"]
        for i, (lbl, c) in enumerate(top3):
            col  = conf_color(c)
            pct  = int(c * 100)
            st.markdown(f"""
            <div class="top3-row">
              <span style="color:#4a5568;width:22px;font-size:0.85rem">{medals[i]}</span>
              <span style="color:#ccd6f6;flex:1;font-size:1rem;font-weight:600;margin:0 8px">{lbl}</span>
              <span style="color:{col};font-size:0.82rem">{pct}%</span>
            </div>
            """, unsafe_allow_html=True)

    # Stats
    st.markdown("---")
    st.markdown('<div class="section-label">Stats</div>', unsafe_allow_html=True)
    for lbl, val, accent in [
        ("Frames Processed", str(st.session_state.frame_count), "#e6f1ff"),
        ("Model Accuracy",   "97.59%",  "#00d4ff"),
        ("Total Classes",    "39",      "#e6f1ff"),
    ]:
        st.markdown(f"""
        <div class="metric-row">
          <span class="lbl">{lbl}</span>
          <span class="val" style="color:{accent}">{val}</span>
        </div>
        """, unsafe_allow_html=True)

    # Reset
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.buffer.clear()
        st.session_state.history.clear()
        st.session_state.last_label  = "---"
        st.session_state.last_conf   = 0.0
        st.session_state.last_top3   = []
        st.session_state.frame_count = 0
        st.rerun()

# ─── History Row ──────────────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    st.markdown('<div class="section-label">📋 Prediction History</div>', unsafe_allow_html=True)
    items = list(reversed(st.session_state.history))[:8]
    cols  = st.columns(len(items))
    for i, (col, item) in enumerate(zip(cols, items)):
        with col:
            st.markdown(
                history_card_html(item["label"], item["conf"], item["mode"], i == 0),
                unsafe_allow_html=True
            )

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    new_thresh = st.slider("Confidence Threshold", 0.50, 0.99, CONF_THRESH, 0.01)
    CONF_THRESH = new_thresh

    new_smooth = st.slider("Smoothing Buffer (frames)", 1, 10, SMOOTH_FRAMES, 1)
    if new_smooth != st.session_state.buffer.maxlen:
        st.session_state.buffer = deque(maxlen=new_smooth)

    st.markdown("---")
    st.markdown("### 💡 How to Use")
    st.markdown("""
1. Allow camera access
2. Place hand clearly in frame
3. Make a sign gesture
4. See prediction on the right
5. Use language buttons to filter
    """)
    st.markdown("---")
    st.markdown("### 🎯 Signs Supported")
    st.markdown("""
**Letters:** A — Z  
**Digits:** 0 — 9 *(ISL)*  
**Special:** del, nothing, space  
    """)
