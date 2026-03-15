# ============================================
# app/src/detector.py
# Loads model and makes predictions
# ============================================
import json
import numpy as np
import tensorflow as tf
from collections import deque
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    MODEL_PATH, CLASS_JSON,
    IMG_SIZE, CONFIDENCE_THRESHOLD, SMOOTH_FRAMES, TOP_K
)


class Detector:
    def __init__(self):
        """Loads model and class indices on startup"""
        print("Loading model...")
        self.model          = tf.keras.models.load_model(MODEL_PATH)
        self.index_to_class = self._load_class_indices()
        self.num_classes    = len(self.index_to_class)

        # Smooth predictions over last N frames
        self.prediction_buffer = deque(maxlen=SMOOTH_FRAMES)

        print(f"Model loaded         : {MODEL_PATH}")
        print(f"Classes loaded       : {self.num_classes}")
        print("Detector ready!")

    def _load_class_indices(self):
        """Loads class index mapping from JSON"""
        with open(CLASS_JSON, 'r') as f:
            return json.load(f)

    def predict(self, preprocessed_frame):
        """
        Makes prediction on a single preprocessed frame
        Returns: label, confidence, top3 predictions
        """
        # Get raw predictions
        predictions = self.model.predict(preprocessed_frame, verbose=0)
        probs       = predictions[0]

        # Add to smoothing buffer
        self.prediction_buffer.append(probs)

        # Average predictions over buffer for stability
        avg_probs   = np.mean(list(self.prediction_buffer), axis=0)

        # Get top prediction
        top_idx        = int(np.argmax(avg_probs))
        confidence     = float(avg_probs[top_idx])
        label          = self.index_to_class.get(str(top_idx), "Unknown")

        # Get top K predictions
        top_k_indices  = np.argsort(avg_probs)[-TOP_K:][::-1]
        top_k_preds    = [
            (
                self.index_to_class.get(str(int(idx)), "Unknown"),
                float(avg_probs[idx])
            )
            for idx in top_k_indices
        ]

        # Only return label if confidence is above threshold
        if confidence < CONFIDENCE_THRESHOLD:
            label = "..."

        return label, confidence, top_k_preds

    def reset_buffer(self):
        """Clears the smoothing buffer"""
        self.prediction_buffer.clear()

    def get_model_info(self):
        """Returns model information"""
        return {
            "model_path"  : MODEL_PATH,
            "num_classes" : self.num_classes,
            "img_size"    : IMG_SIZE,
            "smooth_frames": SMOOTH_FRAMES
        }
