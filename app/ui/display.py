# ============================================
# app/ui/display.py
# Draws all UI elements on the camera frame
# ============================================
import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    ROI_TOP, ROI_BOTTOM, ROI_LEFT, ROI_RIGHT,
    CONFIDENCE_THRESHOLD, TOP_K
)
from ui.styles import *
from src.utils import draw_text_with_background, format_confidence, get_confidence_color


class Display:
    def __init__(self):
        print("Display ready!")

    def draw_roi_box(self, frame, confidence):
        """Draws the ROI box with corner accents"""
        color = get_confidence_color(confidence)

        # Main ROI rectangle
        cv2.rectangle(
            frame,
            (ROI_LEFT, ROI_TOP),
            (ROI_RIGHT, ROI_BOTTOM),
            color, ROI_THICKNESS
        )

        # Draw corner accents for style
        self._draw_corners(frame, color)

        # ROI label
        cv2.putText(
            frame, "PLACE HAND HERE",
            (ROI_LEFT + 10, ROI_TOP - 10),
            FONT, SCALE_SMALL, color, THICK_NORMAL
        )

        return frame

    def _draw_corners(self, frame, color):
        """Draws corner accent lines inside ROI box"""
        L = ROI_CORNER_LEN
        T = ROI_THICKNESS + 1

        # Top-left
        cv2.line(frame, (ROI_LEFT,  ROI_TOP),    (ROI_LEFT + L, ROI_TOP),    color, T)
        cv2.line(frame, (ROI_LEFT,  ROI_TOP),    (ROI_LEFT,  ROI_TOP + L),   color, T)
        # Top-right
        cv2.line(frame, (ROI_RIGHT, ROI_TOP),    (ROI_RIGHT - L, ROI_TOP),   color, T)
        cv2.line(frame, (ROI_RIGHT, ROI_TOP),    (ROI_RIGHT, ROI_TOP + L),   color, T)
        # Bottom-left
        cv2.line(frame, (ROI_LEFT,  ROI_BOTTOM), (ROI_LEFT + L, ROI_BOTTOM), color, T)
        cv2.line(frame, (ROI_LEFT,  ROI_BOTTOM), (ROI_LEFT, ROI_BOTTOM - L), color, T)
        # Bottom-right
        cv2.line(frame, (ROI_RIGHT, ROI_BOTTOM), (ROI_RIGHT - L, ROI_BOTTOM),color, T)
        cv2.line(frame, (ROI_RIGHT, ROI_BOTTOM), (ROI_RIGHT, ROI_BOTTOM - L),color, T)

    def draw_prediction(self, frame, label, confidence):
        """Draws the main prediction text below ROI box"""
        color = get_confidence_color(confidence)

        # Draw prediction label - large text
        pred_text = label if label != "..." else "Detecting..."
        draw_text_with_background(
            frame, pred_text,
            (ROI_LEFT, ROI_BOTTOM + 55),
            font=FONT_BOLD,
            font_scale=SCALE_LARGE,
            font_thickness=THICK_BOLD,
            text_color=color,
            bg_color=PANEL_BG,
            padding=10
        )

        # Draw confidence bar
        self._draw_confidence_bar(frame, confidence)

        return frame

    def _draw_confidence_bar(self, frame, confidence):
        """Draws a horizontal confidence progress bar"""
        bar_x     = ROI_LEFT
        bar_y     = ROI_BOTTOM + 80
        bar_w     = ROI_RIGHT - ROI_LEFT
        bar_h     = 18
        fill_w    = int(bar_w * confidence)
        color     = get_confidence_color(confidence)

        # Background bar
        cv2.rectangle(frame,
                      (bar_x, bar_y),
                      (bar_x + bar_w, bar_y + bar_h),
                      DARK_GREY, -1)

        # Filled bar
        cv2.rectangle(frame,
                      (bar_x, bar_y),
                      (bar_x + fill_w, bar_y + bar_h),
                      color, -1)

        # Border
        cv2.rectangle(frame,
                      (bar_x, bar_y),
                      (bar_x + bar_w, bar_y + bar_h),
                      LIGHT_GREY, 1)

        # Confidence percentage text
        conf_text = format_confidence(confidence)
        cv2.putText(frame, conf_text,
                    (bar_x + bar_w + 10, bar_y + bar_h - 2),
                    FONT, SCALE_SMALL, color, THICK_NORMAL)

    def draw_top_k(self, frame, top_k_preds):
        """Draws top K predictions on right side"""
        x     = ROI_RIGHT + 20
        y     = ROI_TOP
        title = "Top Predictions:"

        cv2.putText(frame, title,
                    (x, y),
                    FONT, SCALE_SMALL, WHITE, THICK_NORMAL)

        for i, (label, conf) in enumerate(top_k_preds):
            color     = get_confidence_color(conf)
            rank_text = f"{i+1}. {label:<8} {format_confidence(conf)}"
            cv2.putText(frame, rank_text,
                        (x, y + 30 + i * 30),
                        FONT, SCALE_SMALL, color, THICK_NORMAL)

        return frame

    def draw_fps(self, frame, fps):
        """Draws FPS counter in top right"""
        h, w = frame.shape[:2]
        fps_text = f"FPS: {fps}"
        draw_text_with_background(
            frame, fps_text,
            (w - 130, 35),
            font_scale=SCALE_SMALL,
            text_color=YELLOW,
            bg_color=PANEL_BG
        )
        return frame

    def draw_controls(self, frame):
        """Draws keyboard controls at bottom of frame"""
        h, w  = frame.shape[:2]
        y     = h - 20
        x     = 20
        gap   = 160

        for i, (key, action) in enumerate(CONTROLS):
            text  = f"[{key}] {action}"
            color = CYAN if key == "Q" else LIGHT_GREY
            cv2.putText(frame, text,
                        (x + i * gap, y),
                        FONT, SCALE_XSMALL, color, THICK_THIN)

        return frame

    def draw_info_panel(self, frame, num_classes, paused=False):
        """Draws left info panel with app status"""
        x  = PANEL_X
        y  = PANEL_Y_START + 30

        # App title
        draw_text_with_background(
            frame, "SIGN LANGUAGE DETECTOR",
            (x, y),
            font=FONT_BOLD,
            font_scale=SCALE_XSMALL,
            text_color=CYAN,
            bg_color=HEADER_BG,
            padding=8
        )

        # Status
        status_text  = "PAUSED" if paused else "DETECTING"
        status_color = ORANGE   if paused else GREEN
        cv2.putText(frame, f"Status : {status_text}",
                    (x, y + 35),
                    FONT, SCALE_XSMALL, status_color, THICK_THIN)

        # Classes
        cv2.putText(frame, f"Classes: {num_classes}",
                    (x, y + 60),
                    FONT, SCALE_XSMALL, LIGHT_GREY, THICK_THIN)

        return frame

    def draw_paused_overlay(self, frame):
        """Draws semi-transparent PAUSED overlay"""
        overlay = frame.copy()
        h, w    = frame.shape[:2]
        cv2.rectangle(overlay, (0, 0), (w, h), BLACK, -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        cv2.putText(frame, "PAUSED",
                    (w//2 - 100, h//2),
                    FONT_BOLD, SCALE_XLARGE, ORANGE, THICK_BOLD)
        return frame

    def draw_screenshot_flash(self, frame):
        """Draws white flash effect when screenshot is taken"""
        overlay = frame.copy()
        h, w    = frame.shape[:2]
        cv2.rectangle(overlay, (0, 0), (w, h), WHITE, -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(frame, "SCREENSHOT SAVED!",
                    (w//2 - 200, h//2),
                    FONT_BOLD, SCALE_MEDIUM, GREEN, THICK_BOLD)
        return frame

    def render(self, frame, label, confidence, top_k_preds,
               fps, num_classes, paused=False):
        """
        Main render function - draws everything on frame
        Call this once per frame
        """
        if paused:
            self.draw_paused_overlay(frame)
            self.draw_controls(frame)
            return frame

        self.draw_roi_box(frame, confidence)
        self.draw_prediction(frame, label, confidence)
        self.draw_top_k(frame, top_k_preds)
        self.draw_fps(frame, fps)
        self.draw_info_panel(frame, num_classes)
        self.draw_controls(frame)

        return frame
