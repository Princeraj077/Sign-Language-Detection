# ============================================
# app/src/camera.py
# Handles webcam capture and frame reading
# ============================================
import cv2
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, FPS_TARGET
)


class Camera:
    def __init__(self):
        """Initializes webcam connection"""
        self.cap     = None
        self.is_open = False
        self._setup()

    def _setup(self):
        """Opens webcam and sets resolution"""
        print(f"Opening camera {CAMERA_INDEX}...")
        self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {CAMERA_INDEX}. "
                "Check if webcam is connected."
            )

        # Set resolution and FPS
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS,          FPS_TARGET)

        # Read actual values set by camera
        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))

        self.is_open = True
        print(f"Camera opened        : {actual_w}x{actual_h} @ {actual_fps}fps")

    def read(self):
        """
        Reads a single frame from webcam
        Returns: (success, frame)
        """
        if not self.is_open:
            return False, None

        ret, frame = self.cap.read()
        if not ret:
            print("Warning: Failed to read frame")
            return False, None

        return True, frame

    def flip(self, frame):
        """Flips frame horizontally (mirror effect)"""
        return cv2.flip(frame, 1)

    def release(self):
        """Releases webcam resource"""
        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.is_open = False
            print("Camera released")

    def get_dimensions(self):
        """Returns actual camera dimensions"""
        if self.cap:
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return w, h
        return FRAME_WIDTH, FRAME_HEIGHT

    def __del__(self):
        """Ensures camera is released on object deletion"""
        self.release()
