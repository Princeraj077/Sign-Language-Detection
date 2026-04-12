# ============================================
# pages/1_🤟_Detection.py  —  Real-Time Detection
# All predictions drawn ON the video frame itself
# Panel updates via queue + st.empty() loop
# ============================================
import streamlit as st
import tensorflow as tf
import json
import numpy as np
import cv2
import os
import sys
import queue
import threading
from collections import deque
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import CSS, conf_color, LANG_LABELS

st.set_page_config(page_title="Detection | Sign Language", page_icon="", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

BASE       = r"C:\Users\princ\OneDrive\Documents\sign_language_detector"
MODEL_PATH = os.path.join(BASE, "models", "final_model.h5")
CLASS_JSON = os.path.join(BASE, "models", "class_indices.json")

IMG_SIZE      = (224, 224)
SMOOTH_FRAMES = 5
TOP_K         = 3

ROI_TOP    = 80
ROI_BOTTOM = 380
ROI_LEFT   = 200
ROI_RIGHT  = 500

# ─── Load Model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    with open(CLASS_JSON, 'r') as f:
        class_map = json.load(f)
    return model, class_map

try:
    model, class_map = load_model()
except Exception as e:
    st.error(f"Model not found: {e}")
    st.stop()

# ─── Shared prediction queue (thread safe) ────────────────────────────────────
pred_queue = queue.Queue(maxsize=1)

# ─── Session State ────────────────────────────────────────────────────────────
if "lang_mode"   not in st.session_state: st.session_state.lang_mode   = 0
if "conf_thresh" not in st.session_state: st.session_state.conf_thresh = 0.75

RTC_CONFIG = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

# ─── Video Processor ──────────────────────────────────────────────────────────
class SignLanguageProcessor(VideoProcessorBase):
    def __init__(self):
        self.model       = model
        self.class_map   = class_map
        self.buffer      = deque(maxlen=SMOOTH_FRAMES)
        self.label       = "..."
        self.confidence  = 0.0
        self.top3        = []
        self.frame_num   = 0
        self.lock        = threading.Lock()

    @property
    def lang_mode(self):
        return st.session_state.get("lang_mode", 0)

    @property
    def conf_thresh(self):
        return st.session_state.get("conf_thresh", 0.75)

    def _preprocess(self, roi):
        resized    = cv2.resize(roi, IMG_SIZE)
        rgb        = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        return np.expand_dims(normalized, axis=0)

    def _run_prediction(self, roi):
        probs = self.model.predict(self._preprocess(roi), verbose=0)[0]
        self.buffer.append(probs)
        avg   = np.mean(list(self.buffer), axis=0)

        all_classes = [self.class_map[str(i)] for i in range(len(self.class_map))]
        filtered    = avg.copy()
        if self.lang_mode == 1:
            for i, c in enumerate(all_classes):
                if not (c.isalpha() or c in ['del','nothing','space']):
                    filtered[i] = 0.0
        elif self.lang_mode == 2:
            for i, c in enumerate(all_classes):
                if not (c.isdigit() or c.isalpha()):
                    filtered[i] = 0.0

        top_idx    = int(np.argmax(filtered))
        confidence = float(filtered[top_idx])
        label      = self.class_map.get(str(top_idx), "?")
        top3_idx   = np.argsort(filtered)[-TOP_K:][::-1]
        top3       = [(self.class_map.get(str(int(i)),"?"), float(filtered[i])) for i in top3_idx]

        if confidence < self.conf_thresh:
            label = "..."
        return label, confidence, top3

    def _draw(self, frame):
        h, w    = frame.shape[:2]
        sx      = w / 640
        sy      = h / 480
        top     = int(ROI_TOP    * sy)
        bot     = int(ROI_BOTTOM * sy)
        left    = int(ROI_LEFT   * sx)
        right   = int(ROI_RIGHT  * sx)

        c       = self.confidence
        color   = (0,220,100) if c>=0.90 else (0,165,255) if c>=0.75 else (60,60,220)

        # ROI box
        cv2.rectangle(frame, (left,top), (right,bot), color, 2)
        L, T = 20, 3
        for pts in [
            ((left,top),(left+L,top)), ((left,top),(left,top+L)),
            ((right,top),(right-L,top)), ((right,top),(right,top+L)),
            ((left,bot),(left+L,bot)), ((left,bot),(left,bot-L)),
            ((right,bot),(right-L,bot)), ((right,bot),(right,bot-L)),
        ]:
            cv2.line(frame, pts[0], pts[1], color, T)

        cv2.putText(frame, "HAND ZONE", (left+6, top-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Big prediction label
        display = self.label if self.label != "..." else "Detecting..."
        cv2.putText(frame, display, (left, bot+50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.8, color, 3)

        # Confidence bar
        bw     = right - left
        fill   = int(bw * c)
        by     = bot + 60
        cv2.rectangle(frame, (left,by), (right,by+14), (30,30,30), -1)
        if fill > 0:
            cv2.rectangle(frame, (left,by), (left+fill,by+14), color, -1)
        cv2.rectangle(frame, (left,by), (right,by+14), (80,80,80), 1)
        cv2.putText(frame, f"{int(c*100)}%", (right+6,by+11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Top 3 predictions on right side of frame
        tx = right + 15
        cv2.putText(frame, "Top 3:", (tx, top+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)
        medals = ["1.", "2.", "3."]
        for i, (lbl, cf) in enumerate(self.top3[:3]):
            tc = (0,220,100) if cf>=0.90 else (0,165,255) if cf>=0.75 else (150,150,150)
            cv2.putText(frame, f"{medals[i]} {lbl} {int(cf*100)}%",
                        (tx, top+45+i*28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, tc, 1)

        # Frame counter and mode
        lang_t = ["ASL+ISL","ASL","ISL"][self.lang_mode]
        cv2.putText(frame, f"#{self.frame_num} | {lang_t}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)
        return frame

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        self.frame_num += 1

        h, w    = img.shape[:2]
        sx, sy  = w/640, h/480
        roi     = img[int(ROI_TOP*sy):int(ROI_BOTTOM*sy),
                      int(ROI_LEFT*sx):int(ROI_RIGHT*sx)]

        if roi.size > 0:
            with self.lock:
                lbl, conf, top3 = self._run_prediction(roi)
                self.label      = lbl
                self.confidence = conf
                self.top3       = top3

            # Push to queue for panel (non-blocking)
            try:
                pred_queue.put_nowait({
                    "label": lbl, "conf": conf, "top3": top3,
                    "frame": self.frame_num
                })
            except queue.Full:
                pass

