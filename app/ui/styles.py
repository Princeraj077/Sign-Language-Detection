# ============================================
# app/ui/styles.py
# All UI colors, fonts, and layout constants
# ============================================
import cv2

# ─── Fonts ────────────────────────────────────────────────
FONT            = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD       = cv2.FONT_HERSHEY_DUPLEX

# ─── Font Scales ──────────────────────────────────────────
SCALE_XLARGE    = 3.0
SCALE_LARGE     = 2.0
SCALE_MEDIUM    = 1.2
SCALE_SMALL     = 0.75
SCALE_XSMALL    = 0.6

# ─── Thickness ────────────────────────────────────────────
THICK_BOLD      = 4
THICK_NORMAL    = 2
THICK_THIN      = 1

# ─── Colors (BGR) ─────────────────────────────────────────
WHITE           = (255, 255, 255)
BLACK           = (0,   0,   0  )
GREEN           = (0,   255, 0  )
RED             = (0,   0,   255)
BLUE            = (255, 0,   0  )
ORANGE          = (0,   165, 255)
YELLOW          = (0,   255, 255)
CYAN            = (255, 255, 0  )
PURPLE          = (255, 0,   255)
DARK_GREY       = (40,  40,  40 )
LIGHT_GREY      = (180, 180, 180)
DARK_GREEN      = (0,   150, 0  )
DARK_RED        = (0,   0,   150)

# ─── Panel Colors ─────────────────────────────────────────
PANEL_BG        = (30,  30,  30 )
PANEL_BORDER    = (80,  80,  80 )
HEADER_BG       = (20,  20,  60 )

# ─── ROI Box Styles ───────────────────────────────────────
ROI_COLOR_HIGH  = GREEN           # confidence >= 90%
ROI_COLOR_MED   = ORANGE          # confidence >= 75%
ROI_COLOR_LOW   = RED             # confidence < 75%
ROI_THICKNESS   = 3
ROI_CORNER_LEN  = 30              # corner accent length

# ─── Prediction Text Styles ───────────────────────────────
PRED_TEXT_COLOR = WHITE
PRED_TEXT_SCALE = SCALE_LARGE
PRED_TEXT_THICK = THICK_BOLD
PRED_BG_COLOR   = DARK_GREY

# ─── Info Panel Layout ────────────────────────────────────
PANEL_X         = 20              # left panel x position
PANEL_Y_START   = 20              # top of panel
PANEL_LINE_H    = 35              # height between lines
PANEL_WIDTH     = 340             # panel width
PANEL_PADDING   = 12              # inner padding

# ─── Controls Text ────────────────────────────────────────
CONTROLS = [
    ("Q", "Quit"),
    ("S", "Screenshot"),
    ("P", "Pause / Resume"),
    ("R", "Reset buffer"),
]
