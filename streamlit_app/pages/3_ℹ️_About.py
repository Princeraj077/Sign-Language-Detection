# ============================================
# pages/3_ℹ️_About.py  —  About Page
# ============================================
import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import CSS

st.set_page_config(page_title="About | Sign Language", page_icon="ℹ️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("""
<div class="title-box">
  <h1>ℹ️ ABOUT THE PROJECT</h1>
  <p>Architecture, dataset, model details and repository</p>
</div>
""", unsafe_allow_html=True)

# ─── Overview ─────────────────────────────────────────────────────────────────
st.markdown("### 📖 Project Overview")
st.markdown("""
The **Sign Language Detector** is a real-time computer vision application that recognizes
hand gestures from both **American Sign Language (ASL)** and **Indian Sign Language (ISL)**.
The system uses deep learning with transfer learning on MobileNetV2, achieving **97.59% accuracy**
across 123,000 test samples and 39 sign classes.
""")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    **Dataset**
    - ASL: 29 classes, 3,000 imgs/class
    - ISL: 36 classes, 1,000 imgs/class
    - Merged: 39 classes, 123,000 total
    """)
with c2:
    st.markdown("""
    **Model**
    - Architecture: MobileNetV2
    - Input size: 224×224
    - Parameters: ~3.4M
    - Pretrained: ImageNet
    """)
with c3:
    st.markdown("""
    **Results**
    - Phase 1 accuracy: 82.10%
    - Phase 2 accuracy: 88.05%
    - Test accuracy: 97.59%
    - Best class: F (100%)
    """)

st.markdown("---")

# ─── Architecture ─────────────────────────────────────────────────────────────
st.markdown("### 🏗️ Model Architecture")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Base Model — MobileNetV2**")
    st.code("""
MobileNetV2 (ImageNet weights)
        ↓ frozen in Phase 1
GlobalAveragePooling2D
        ↓
BatchNormalization
        ↓
Dense(512, relu) → BatchNorm → Dropout(0.4)
        ↓
Dense(256, relu) → BatchNorm → Dropout(0.3)
        ↓
Dense(128, relu) → Dropout(0.2)
        ↓
Dense(39, softmax)  ← float32
    """, language="text")

with col2:
    st.markdown("**Training Strategy**")
    st.markdown("""
    **Phase 1 — Feature Extraction**
    - Base model frozen
    - Only head trained
    - LR: 0.001
    - Epochs: 20
    - Val Accuracy: **82.10%**

    **Phase 2 — Fine-Tuning**
    - Last 30 layers unfrozen
    - BatchNorm layers frozen
    - LR: 1e-5
    - Epochs: 20
    - Val Accuracy: **88.05%**
    """)

st.markdown("---")

# ─── App Architecture ─────────────────────────────────────────────────────────
st.markdown("### 💻 Web App Architecture")
st.code("""
streamlit_app/
├── app.py                    ← Home page (model loading)
├── requirements.txt
├── .streamlit/
│   └── config.toml           ← Dark theme settings
├── pages/
│   ├── 1_🤟_Detection.py    ← Live webcam detection
│   ├── 2_📊_Results.py      ← Training plots & metrics
│   └── 3_ℹ️_About.py        ← This page
└── src/
    ├── detector.py           ← Model prediction logic
    ├── preprocessor.py       ← Frame preprocessing
    └── utils.py              ← Shared UI helpers & CSS
""", language="text")

st.markdown("---")

# ─── Tech Stack ───────────────────────────────────────────────────────────────
st.markdown("### 🛠️ Technology Stack")
t1, t2, t3, t4 = st.columns(4)
with t1:
    st.markdown("""
    **Deep Learning**
    - TensorFlow 2.13.1
    - Keras
    - MobileNetV2
    - Mixed Precision
    """)
with t2:
    st.markdown("""
    **Web App**
    - Streamlit
    - Python 3.10
    - PIL / Pillow
    - NumPy
    """)
with t3:
    st.markdown("""
    **Computer Vision**
    - OpenCV
    - Camera Input
    - Frame processing
    - Image decoding
    """)
with t4:
    st.markdown("""
    **Training**
    - NVIDIA RTX 4050
    - CUDA / cuDNN
    - Kaggle datasets
    - Git / GitHub
    """)

st.markdown("---")

# ─── Links ────────────────────────────────────────────────────────────────────
st.markdown("### 🔗 Links")
st.markdown("""
- **GitHub Repository:** https://github.com/Princeraj077/Sign-Language-Detection
- **ASL Dataset:** Kaggle — ASL Alphabet by akash8992
- **ISL Dataset:** Kaggle — Indian Sign Language Dataset
- **TensorFlow:** https://tensorflow.org
- **Streamlit:** https://streamlit.io
""")

st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#4a5568;font-size:0.8rem;padding:16px">
  Built by Prince Raj &nbsp;|&nbsp; Bennett University 2026 &nbsp;|&nbsp;
  github.com/Princeraj077/Sign-Language-Detection
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📌 Quick Facts")
    st.markdown("""
- **Author:** Prince Raj
- **University:** Bennett University
- **Year:** 2026
- **Model:** MobileNetV2
- **Accuracy:** 97.59%
- **Classes:** 39
- **Framework:** Streamlit
    """)
