# ============================================
# app/src/utils.py
# Helper functions for the application
# ============================================
import cv2
import os
import time
import datetime
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import SCREENSHOT_PATH


class FPSCounter:
    """Tracks and calculates frames per second"""

    def __init__(self):
        self.start_time  = time.time()
        self.frame_count = 0
        self.fps         = 0

    def update(self):
        """Call once per frame to update FPS"""
        self.frame_count += 1
        elapsed = time.time() - self.start_time

        if elapsed >= 1.0:
            self.fps         = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time  = time.time()

        return self.fps

    def get_fps(self):
        return int(self.fps)


class PredictionLogger:
    """Logs predictions to a text file"""

    def __init__(self):
        self.log_path = os.path.join(SCREENSHOT_PATH, "predictions_log.txt")
        self.session  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._write_header()

    def _write_header(self):
        with open(self.log_path, 'a') as f:
            f.write(f"\n{'='*40}\n")
            f.write(f"Session: {self.session}\n")
            f.write(f"{'='*40}\n")

    def log(self, label, confidence):
        """Logs a prediction with timestamp"""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        with open(self.log_path, 'a') as f:
            f.write(f"[{timestamp}] {label} ({confidence*100:.1f}%)\n")


def save_screenshot(frame, label="unknown"):
    """
    Saves current frame as screenshot
    Returns: saved file path
    """
    os.makedirs(SCREENSHOT_PATH, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"screenshot_{label}_{timestamp}.jpg"
    filepath  = os.path.join(SCREENSHOT_PATH, filename)
    cv2.imwrite(filepath, frame)
    print(f"Screenshot saved: {filepath}")
    return filepath


def draw_text_with_background(
    frame, text, position,
    font=cv2.FONT_HERSHEY_SIMPLEX,
    font_scale=1.0, font_thickness=2,
    text_color=(255, 255, 255),
    bg_color=(0, 0, 0), padding=8
):
    """
    Draws text with a solid background rectangle
    for better readability over any background
    """
    x, y = position

    # Get text size
    (text_w, text_h), baseline = cv2.getTextSize(
        text, font, font_scale, font_thickness
    )

    # Draw background rectangle
    cv2.rectangle(
        frame,
        (x - padding, y - text_h - padding),
        (x + text_w + padding, y + baseline + padding),
        bg_color, -1
    )

    # Draw text on top
    cv2.putText(
        frame, text, (x, y),
        font, font_scale, text_color, font_thickness
    )

    return frame


def format_confidence(confidence):
    """Formats confidence as percentage string"""
    return f"{confidence * 100:.1f}%"


def get_confidence_color(confidence):
    """Returns color based on confidence level"""
    if confidence >= 0.90:
        return (0, 255, 0)     # green  - high confidence
    elif confidence >= 0.75:
        return (0, 165, 255)   # orange - medium confidence
    else:
        return (0, 0, 255)     # red    - low confidence
