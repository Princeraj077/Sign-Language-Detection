# ============================================
# app/src/preprocessor.py
# Prepares camera frames for model prediction
# ============================================
import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    IMG_SIZE, IMG_WIDTH, IMG_HEIGHT,
    ROI_TOP, ROI_BOTTOM, ROI_LEFT, ROI_RIGHT
)


class Preprocessor:
    def __init__(self):
        print("Preprocessor ready!")

    def extract_roi(self, frame):
        """
        Extracts Region of Interest from frame
        Returns: cropped ROI region
        """
        roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
        return roi

    def preprocess(self, roi):
        """
        Full preprocessing pipeline for model input
        Steps: resize -> normalize -> add batch dim
        Returns: preprocessed array ready for model
        """
        # Resize to model input size
        resized = cv2.resize(roi, IMG_SIZE)

        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0

        # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
        batched = np.expand_dims(normalized, axis=0)

        return batched

    def preprocess_frame(self, frame):
        """
        Extracts ROI and preprocesses in one step
        Returns: (roi, preprocessed_array)
        """
        roi           = self.extract_roi(frame)
        preprocessed  = self.preprocess(roi)
        return roi, preprocessed

    def enhance_roi(self, roi):
        """
        Optional: enhance ROI for better visibility
        Returns: enhanced ROI for display
        """
        # Increase contrast
        lab      = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l, a, b  = cv2.split(lab)
        clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l        = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        return enhanced

    def get_roi_coords(self):
        """Returns ROI coordinates"""
        return ROI_TOP, ROI_BOTTOM, ROI_LEFT, ROI_RIGHT
