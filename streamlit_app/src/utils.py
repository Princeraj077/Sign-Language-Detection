# ============================================
# src/utils.py
# Shared UI helpers and style utilities
# ============================================

LANG_LABELS  = ["ASL + ISL", "ASL Only", "ISL Only"]
LANG_COLORS  = ["#a78bfa",   "#38bdf8",  "#34d399"]
LANG_BG      = ["#7c3aed22", "#0369a122","#05966922"]
LANG_BORDER  = ["#7c3aed44", "#0369a144","#05966944"]


def conf_color(c):
    """Return color string based on confidence level"""
    if c >= 0.90: return "#00d4ff"
    if c >= 0.75: return "#f59e0b"
    return "#ef4444"


def conf_bar_html(conf):
    """Render confidence bar as HTML"""
    color = conf_color(conf)
    pct   = int(conf * 100)
    return f"""
    <div style="background:#0d0d1a;border-radius:8px;height:12px;overflow:hidden;margin:8px 0">
      <div style="width:{pct}%;height:100%;background:{color};border-radius:8px;
                  transition:width 0.3s ease"></div>
    </div>
    <div style="text-align:right;color:{color};font-size:0.78rem;margin-top:2px">{pct}%</div>
    """


def pred_card_html(label, conf):
    """Render large prediction card as HTML"""
    color = conf_color(conf) if label not in ["---","..."] else "#4a5568"
    return f"""
    <div style="background:#1a1a2e;border:1px solid #00d4ff44;border-radius:14px;
                padding:24px;text-align:center;margin-bottom:12px">
      <div style="font-size:5rem;font-weight:800;color:{color};line-height:1">{label}</div>
      <div style="color:#8892b0;font-size:0.82rem;margin-top:8px">Current prediction</div>
    </div>
    """


def lang_badge_html(mode_idx):
    """Render language mode badge"""
    label  = LANG_LABELS[mode_idx]
    color  = LANG_COLORS[mode_idx]
    bg     = LANG_BG[mode_idx]
    border = LANG_BORDER[mode_idx]
    return f"""
    <span style="display:inline-block;background:{bg};color:{color};
                 border:1px solid {border};padding:3px 14px;border-radius:20px;
                 font-size:0.78rem;font-weight:600;letter-spacing:1px">{label}</span>
    """


def history_card_html(label, conf, mode_idx, is_new=False):
    """Render a single history card"""
    color   = conf_color(conf) if not is_new else "#00d4ff"
    border  = "#00d4ff" if is_new else "#ffffff11"
    pct     = int(conf * 100)
    mode_s  = LANG_LABELS[mode_idx][:3]
    m_color = LANG_COLORS[mode_idx]
    m_bg    = LANG_BG[mode_idx]
    m_bdr   = LANG_BORDER[mode_idx]
    return f"""
    <div style="background:#12122a;border:1px solid {border};border-radius:10px;
                padding:12px;text-align:center">
      <div style="font-size:2rem;font-weight:800;color:{color}">{label}</div>
      <div style="color:{color};font-size:0.75rem">{pct}%</div>
      <span style="background:{m_bg};color:{m_color};border:1px solid {m_bdr};
                   padding:1px 8px;border-radius:12px;font-size:0.6rem">{mode_s}</span>
    </div>
    """


CSS = """
<style>
.stApp { background-color: #0e1117; }
.title-box {
    background: linear-gradient(135deg,#1a1a2e 0%,#16213e 50%,#0f3460 100%);
    border: 1px solid #00d4ff33; border-radius:16px;
    padding:22px 32px; margin-bottom:24px; text-align:center;
}
.title-box h1 { color:#00d4ff; font-size:2.2rem; margin:0; letter-spacing:2px; }
.title-box p  { color:#8892b0; margin:6px 0 0; font-size:0.9rem; }
.section-label {
    color:#8892b0; font-size:0.7rem;
    text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;
}
.metric-row {
    background:#12122a; border:1px solid #ffffff11;
    border-radius:10px; padding:10px 14px;
    display:flex; justify-content:space-between; margin-bottom:8px;
}
.metric-row .lbl { color:#8892b0; font-size:0.78rem; }
.metric-row .val { color:#e6f1ff; font-size:0.9rem; font-weight:600; }
.top3-row {
    display:flex; justify-content:space-between;
    align-items:center; padding:7px 0;
    border-bottom:1px solid #ffffff0a;
}
div[data-testid="stCameraInput"] > div { border-radius:12px !important; overflow:hidden; }
.stButton > button {
    background:#1a1a2e !important; border:1px solid #00d4ff44 !important;
    color:#00d4ff !important; border-radius:8px !important;
    font-weight:600 !important; transition:all .2s !important;
}
.stButton > button:hover { background:#00d4ff22 !important; border-color:#00d4ff !important; }
</style>
"""
