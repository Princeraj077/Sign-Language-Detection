# ============================================
# app/config/config.py
# All application settings in one place
# ============================================
import os

# ─── Base Paths ───────────────────────────────────────────
BASE        = r"C:\Users\princ\OneDrive\Documents\sign_language_detector"
MODEL_PATH  = os.path.join(BASE, "models", "final_model.h5")
CLASS_JSON  = os.path.join(BASE, "models", "class_indices.json")
SCREENSHOT_PATH = os.path.join(BASE, "app", "screenshots")

os.makedirs(SCREENSHOT_PATH, exist_ok=True)

# ─── Model Settings ───────────────────────────────────────
IMG_SIZE    = (224, 224)       # must match training size
IMG_WIDTH   = 224
IMG_HEIGHT  = 224

# ─── Camera Settings ──────────────────────────────────────
CAMERA_INDEX  = 0              # 0 = default webcam
FRAME_WIDTH   = 1280
FRAME_HEIGHT  = 720
FPS_TARGET    = 30

# ─── Region of Interest (ROI) ─────────────────────────────
# Box where user places their hand
ROI_TOP       = 100
ROI_BOTTOM    = 450
ROI_LEFT      = 400
ROI_RIGHT     = 750

# ─── Prediction Settings ──────────────────────────────────
CONFIDENCE_THRESHOLD = 0.75    # min confidence to show prediction
SMOOTH_FRAMES        = 5       # number of frames to smooth prediction over
TOP_K                = 3       # show top 3 predictions

# ─── UI Colors (BGR format for OpenCV) ────────────────────
ROI_BOX_COLOR        = (0,   255,  0  )  # green
ROI_BOX_COLOR_LOW    = (0,   165,  255)  # orange (low confidence)
TEXT_COLOR           = (255, 255,  255)  # white
TEXT_COLOR_GOOD      = (0,   255,  0  )  # green
TEXT_COLOR_BAD       = (0,   0,    255)  # red
BG_COLOR             = (0,   0,    0  )  # black
PANEL_COLOR          = (40,  40,   40 )  # dark grey

# ─── UI Font Settings ─────────────────────────────────────
FONT_SCALE_LARGE  = 2.0
FONT_SCALE_MEDIUM = 1.2
FONT_SCALE_SMALL  = 0.7
FONT_THICKNESS    = 2
BOX_THICKNESS     = 3

# ─── Controls ─────────────────────────────────────────────
KEY_QUIT        = ord('q')
KEY_SCREENSHOT  = ord('s')
KEY_PAUSE       = ord('p')
KEY_RESET       = ord('r')
