# ============================================
# pages/2_📊_Results.py  —  Model Results
# ============================================
import streamlit as st
import os
import sys
from PIL import Image


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import CSS

st.set_page_config(page_title="Results | Sign Language", page_icon="📊", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
PLOTS = r"C:\Users\princ\OneDrive\Documents\sign_language_detector\outputs\plots"

def show_plot(filename, caption=""):
    path = os.path.join(PLOTS, filename)
    if os.path.exists(path):
        img = Image.open(path)
        st.image(img, caption=caption, use_column_width=True)
    else:
        st.warning(f"Plot not found: {filename}")

# ─── Title ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
  <h1>📊 MODEL RESULTS</h1>
  <p>Training curves, evaluation metrics, confusion matrix and more</p>
</div>
""", unsafe_allow_html=True)

# ─── Accuracy Summary ─────────────────────────────────────────────────────────
st.markdown("### 🎯 Evaluation Summary")
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("Overall Accuracy",   "97.59%", "+5.95% from Phase 1")
with c2: st.metric("Macro F1-Score",     "97.62%")
with c3: st.metric("Correct Predictions","120,032", "out of 123,000")
with c4: st.metric("Best Class",         "F — 100%")

st.markdown("---")

# ─── Training Curves ──────────────────────────────────────────────────────────
st.markdown("### 📈 Training History")
t1, t2 = st.tabs(["Phase 1 — Frozen Base", "Phase 2 — Fine-Tuning"])

with t1:
    show_plot("phase1_results.png",
              "Phase 1: Training accuracy ~97%, validation accuracy 82.10%")
with t2:
    show_plot("phase2_results.png",
              "Phase 2: Fine-tuning last 30 layers — validation accuracy improved to 88.05%")

st.markdown("### 🔄 Phase Comparison")
show_plot("phase_comparison.png",
          "Validation accuracy and loss across Phase 1 and Phase 2")

st.markdown("---")

# ─── Evaluation Plots ─────────────────────────────────────────────────────────
st.markdown("### 📋 Classification Report")
c1, c2 = st.columns([1.2, 1])
with c1:
    show_plot("classification_report_table.png",
              "Per-class Precision, Recall, F1-Score with Macro and Weighted averages")
with c2:
    show_plot("evaluation_summary_table.png",
              "Overall evaluation summary — Accuracy: 97.59%, Macro F1: 97.62%")

st.markdown("---")

st.markdown("### 🗺️ Confusion Matrix")
show_plot("confusion_matrix.png",
          "39×39 confusion matrix — strong diagonal confirms high accuracy")

st.markdown("---")

st.markdown("### 📊 Per Class Accuracy")
show_plot("per_class_accuracy.png",
          "Green: >= 90% | Orange: >= 75% | Only 2 classes below 90% (X and 0)")

st.markdown("---")

c1, c2 = st.columns(2)
with c1:
    st.markdown("### ❌ Top Misclassified Classes")
    show_plot("top_misclassified.png",
              "X (440 errors), I (292), Y (230) — visually similar signs")
with c2:
    st.markdown("### 🔮 Sample Predictions")
    show_plot("sample_predictions.png",
              "Green = correct, Red = misclassified — 0 vs O confusion visible")

st.markdown("---")

# ─── Dataset Plots ────────────────────────────────────────────────────────────
st.markdown("### 🗂️ Dataset Analysis")
d1, d2 = st.tabs(["Distribution", "Sample Images"])

with d1:
    show_plot("dataset_distribution.png",
              "ASL (3,000/class) and ISL (1,000/class) class distributions")
    show_plot("merged_distribution.png",
              "Merged dataset — letters: 4,000 images, digits: 1,000, specials: 3,000")

with d2:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**ASL Samples**")
        show_plot("asl_samples.png", "ASL signs A-L")
    with col2:
        st.markdown("**ISL Samples**")
        show_plot("isl_samples.png", "ISL digits 0-9 and letters A-B")
    show_plot("augmented_samples.png",
              "Augmented training samples — rotation, zoom, brightness variation")

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Quick Stats")
    st.markdown("""
| Metric | Value |
|--------|-------|
| Accuracy | 97.59% |
| Macro F1 | 97.62% |
| Classes | 39 |
| Samples | 123,000 |
| Phase 1 | 82.10% |
| Phase 2 | 88.05% |
    """)
