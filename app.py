import html
import json
import math
from datetime import datetime

import streamlit as st

from agent import llm, storage
from agent.agent import GapDetectorAgent
from agent.extract import extract_profile_facts, remember_session
from agent.memory import MemoryStore, slugify
from agent.planner import PLANNER, build_plan
from agent.retrieve import build_context, priority_concepts, retrieve

st.set_page_config(
    page_title="Gap Detector",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

e = html.escape


def H(s):
    """Collapse whitespace so Streamlit's markdown never treats HTML as a code block."""
    return " ".join(s.split())


# ----------------------------------------------------------------------
# Theme
# ----------------------------------------------------------------------
LIGHT = dict(
    bg="#e8eaf6", shell="#fbfbff", card="#ffffff", line="#eaecf8", text="#1c1b33",
    muted="#76759a", accent="#6c5ce7", accent_soft="#f0eeff", accent_line="#c9c3ff",
    ink="#14132a", ink_text="#ffffff",
    good="#1c8f63", good_bg="#dcf6ea", warn="#9a6200", warn_bg="#fff0cf",
    bad="#d23761", bad_bg="#ffe4eb", idle="#7d7c9c", idle_bg="#eeeef7",
    shadow="0 1px 2px rgba(60,50,150,.05), 0 10px 24px -16px rgba(76,60,190,.25)", curve="#d6d9ee",
)
DARK = dict(
    bg="#0e0d19", shell="#16152a", card="#1f1e37", line="#2d2b4c", text="#eeecff",
    muted="#a3a1c7", accent="#8a7dff", accent_soft="#2a2750", accent_line="#4a4390",
    ink="#eeecff", ink_text="#14132a",
    good="#4fd1a1", good_bg="#16382f", warn="#f6c35a", warn_bg="#3d3216",
    bad="#ff7a9a", bad_bg="#43192a", idle="#a3a1c7", idle_bg="#2a2945",
    shadow="0 1px 2px rgba(0,0,0,.25), 0 10px 24px -16px rgba(0,0,0,.6)", curve="#24233f",
)
# colours used inside the gap-map graph
GRAPH = {
    "Light": dict(solid="#2bb585", shaky="#f6b73c", weak="#ef5777", untested="#c4c3dc",
                  edge="#a9a6d6", shaky_text="#3a2a00", text="#ffffff"),
    "Dark": dict(solid="#2bb585", shaky="#f6b73c", weak="#ef5777", untested="#4a4870",
                 edge="#6f6ca8", shaky_text="#3a2a00", text="#ffffff"),
}

theme = st.session_state.get("theme_pick", "Light")
PAL = DARK if theme == "Dark" else LIGHT


def css_vars(p):
    return ":root{" + ";".join(f"--{k.replace('_', '-')}:{v}" for k, v in p.items()) + "}"


def bg_curves(color):
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='1600' height='1000' viewBox='0 0 1600 1000' fill='none'>"
        f"<path d='M-50 180 C 300 40, 520 260, 900 120 S 1500 40, 1700 200' stroke='{color}' stroke-width='1.5'/>"
        f"<path d='M-50 820 C 250 700, 600 960, 980 860 S 1450 760, 1700 900' stroke='{color}' stroke-width='1.5'/>"
        "</svg>"
    )
    return 'url("data:image/svg+xml;utf8,' + svg.replace("#", "%23") + '")'


STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root { --r-sm: 10px; --r-md: 16px; --r-lg: 24px; --r-xl: 32px; }
html, body, .stApp, .stApp * { font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp [data-testid="stIconMaterial"], .stApp .material-icons { font-family: 'Material Symbols Rounded' !important; }

#MainMenu, footer, [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }

.stApp { color: var(--text) !important; background-color: var(--bg) !important; background-size: cover; background-attachment: fixed; }
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp span { color: inherit; }

/* The white shell */
[data-testid="stMainBlockContainer"] {
  position: relative;
  max-width: 1240px;
  margin: 28px auto;
  padding: 34px 38px 40px 118px !important;
  background: var(--shell);
  border: 1px solid var(--line);
  border-radius: var(--r-xl);
  box-shadow: 0 40px 90px -40px rgba(52, 40, 150, .35);
}
[data-testid="stVerticalBlock"] { gap: 1.1rem; }

/* Purple rail */
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] .rail) { position: static; height: 0; margin-bottom: -1.1rem; }
.rail {
  position: absolute; left: 16px; top: 16px; bottom: 16px; width: 70px;
  background: #6c5ce7; border-radius: var(--r-lg);
  display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 22px 0;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.08);
}
.rail-item {
  width: 44px; height: 44px; border-radius: var(--r-md); display: grid; place-items: center;
  color: rgba(255,255,255,.72);
}
.rail-item.on { background: #fff; color: #5a49d8; box-shadow: 0 8px 18px -8px rgba(20,10,90,.55); }
.rail-sep { flex: 1; }
.rail svg, .tab svg { width: 20px; height: 20px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }

/* Top bar */
.brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 17px; letter-spacing: -.01em; color: var(--text); }
.brand .mark { width: 34px; height: 34px; border-radius: var(--r-sm); background: var(--accent-soft); color: var(--accent); display: grid; place-items: center; }
.brand .mark svg { width: 19px; height: 19px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.tabs { display: flex; gap: 6px; }
.tab { white-space: nowrap; display: inline-flex; align-items: center; gap: 8px; padding: 8px 14px; border-radius: var(--r-sm); font-size: 14px; font-weight: 600; color: var(--muted); }
.tab.on { color: var(--accent); background: var(--accent-soft); }

.st-key-topactions { display: flex; flex-direction: row; justify-content: flex-end; gap: 10px; }
.st-key-topactions [data-testid="stElementContainer"] { width: auto !important; }
.stApp .st-key-topactions button[data-testid^="stBaseButton"] { min-height: 40px; padding: 6px 16px; white-space: nowrap; }
.stApp .st-key-topactions button[data-testid^="stBaseButton"] p { font-size: 13px; }

/* Clickable rail */
[data-testid="stLayoutWrapper"]:has(> .st-key-railnav) { margin-bottom: -1.1rem; }
.st-key-railnav { position: absolute; left: 29px; top: 38px; width: 44px; display: flex; flex-direction: column; gap: 10px; z-index: 5; }
.st-key-railnav [data-testid="stElementContainer"] { width: 44px !important; }
.stApp .st-key-railnav button[data-testid^="stBaseButton"] {
  width: 44px; min-width: 44px; height: 44px; min-height: 44px; padding: 0; border: 0; border-radius: var(--r-md);
  background: transparent; color: rgba(255,255,255,.78); box-shadow: none; justify-content: center;
}
.stApp .st-key-railnav button[data-testid^="stBaseButton"] p { display: none; }
.stApp .st-key-railnav button[data-testid^="stBaseButton"] [data-testid="stIconMaterial"] { font-size: 22px; color: inherit; margin: 0; }
.stApp .st-key-railnav button[data-testid^="stBaseButton"]:hover:not(:disabled) { background: rgba(255,255,255,.16); color: #fff; }
.stApp .st-key-railnav button[data-testid^="stBaseButton"]:disabled { opacity: .38; }
.stApp .st-key-railnav [class*="st-key-railon_"] button[data-testid^="stBaseButton"] { background: #fff; color: #5a49d8; box-shadow: 0 8px 18px -8px rgba(20,10,90,.55); opacity: 1; }

/* Headings */
.hero { margin-bottom: 16px; }
.hero.sm { margin-top: 14px; }
.stApp .hero h1 { padding: 0 !important; margin: 0 0 10px !important; }
.stApp .hero p { margin: 0 !important; }
.hero h1 { font-size: 44px; line-height: 1.08; font-weight: 800; letter-spacing: -.03em; margin: 0 0 14px; color: var(--text); }
.hero p { font-size: 15px; line-height: 1.6; color: var(--muted); max-width: 440px; margin: 0; }
.hero.sm h1 { font-size: 32px; margin-bottom: 8px; }
.hero.sm p { max-width: 620px; }

/* Cards (both HTML cards and keyed Streamlit containers) */
.card, [class*="st-key-card"] {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--r-lg);
  padding: 22px 24px; box-shadow: var(--shadow);
}
.st-key-card-topic, .st-key-card-recent, .st-key-card-legend { min-height: 300px; }
.st-key-card-topic { border: 1.5px dashed var(--accent-line); background: var(--accent-soft); box-shadow: none; }
.card h3, .ctitle { font-size: 16px; font-weight: 700; margin: 0 0 14px; color: var(--text); letter-spacing: -.01em; }
.csub { font-size: 13px; color: var(--muted); margin: -8px 0 14px; line-height: 1.5; }
.muted { color: var(--muted); }

/* Step cards on the start screen */
.steps { margin-bottom: 18px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
.stepcard { background: var(--card); border: 1px solid var(--line); border-radius: var(--r-lg); padding: 18px 18px 20px; box-shadow: var(--shadow); }
.stepcard svg { width: 100%; height: 92px; display: block; margin-bottom: 12px; }
.stepcard b { display: block; font-size: 15px; margin-bottom: 4px; color: var(--text); }
.stepcard span { font-size: 12.5px; line-height: 1.5; color: var(--muted); display: block; }

/* Chips and bars */
.chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; white-space: nowrap; }
.chip.good { background: var(--good-bg); color: var(--good); }
.chip.warn { background: var(--warn-bg); color: var(--warn); }
.chip.bad  { background: var(--bad-bg);  color: var(--bad); }
.chip.idle { background: var(--idle-bg); color: var(--idle); }
.chip.accent { background: var(--accent-soft); color: var(--accent); }
.bar { height: 7px; border-radius: 99px; background: var(--line); overflow: hidden; }
.bar > i { display: block; height: 100%; border-radius: 99px; }

.mrow { display: grid; grid-template-columns: 1fr 84px auto; align-items: center; gap: 14px; padding: 11px 0; border-top: 1px solid var(--line); }
.mrow:first-of-type { border-top: 0; padding-top: 0; }
.mname { font-size: 14px; font-weight: 600; color: var(--text); }
.srow { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 12px 0; border-top: 1px solid var(--line); }
.srow:first-of-type { border-top: 0; padding-top: 0; }
.srow b { display: block; font-size: 14px; color: var(--text); }
.srow small { display: block; margin-top: 3px; font-size: 12px; line-height: 1.45; color: var(--muted); }
.lrow { display: flex; gap: 12px; align-items: flex-start; padding: 9px 0; font-size: 13px; line-height: 1.45; color: var(--muted); }
.lrow .chip { min-width: 84px; justify-content: center; }

/* Ring stat cards */
.rings { margin-bottom: 18px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
.ringcard { display: flex; align-items: center; gap: 16px; background: var(--card); border: 1px solid var(--line); border-radius: var(--r-lg); padding: 16px 20px; box-shadow: var(--shadow); }
.ringcard svg { width: 68px; height: 68px; flex: none; }
.ringtxt { font-size: 13px; font-weight: 800; fill: var(--text); }
.rlabel { font-size: 15px; font-weight: 700; color: var(--text); }
.rsub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }

/* Question */
.qtext { font-size: 24px; line-height: 1.35; font-weight: 700; letter-spacing: -.015em; margin: 14px 0 18px; color: var(--text); }
.qtext.sm { font-size: 17px; margin: 14px 0 10px; }
.crumb { display: flex; gap: 8px; flex-wrap: wrap; }

.st-key-quizopts, .st-key-quizopts [data-testid="stElementContainer"], .st-key-quizopts [data-testid="stRadio"], .st-key-quizopts [data-testid="stRadioGroup"], .st-key-quizopts [data-testid="stRadioGroup"] > div { width: 100% !important; }
.st-key-quizopts div[role="radiogroup"] { flex-direction: column; align-items: stretch; gap: 10px; }
.st-key-quizopts label[data-testid="stRadioOption"] > div { width: 100%; }
.st-key-quizopts label[data-testid="stRadioOption"] {
  width: 100%; margin: 0; padding: 14px 18px; border: 1.5px solid var(--line); border-radius: var(--r-md);
  background: var(--card); cursor: pointer; transition: border-color .15s, background .15s;
}
.st-key-quizopts label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
.st-key-quizopts label[data-testid="stRadioOption"] p { font-size: 15px; font-weight: 600; color: var(--text); margin: 0; }
.st-key-quizopts label[data-testid="stRadioOption"]:hover { border-color: var(--accent-line); }
.st-key-quizopts label[data-testid="stRadioOption"][data-selected="true"] { border-color: var(--accent); background: var(--accent-soft); }

.result { display: flex; align-items: center; gap: 12px; }
.result .badge { width: 40px; height: 40px; border-radius: var(--r-sm); display: grid; place-items: center; }
.result .badge svg { width: 22px; height: 22px; fill: none; stroke: currentColor; stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round; }
.result.good .badge { background: var(--good-bg); color: var(--good); }
.result.bad .badge { background: var(--bad-bg); color: var(--bad); }
.result b { font-size: 18px; color: var(--text); }
.answers { display: grid; gap: 8px; margin: 14px 0; font-size: 14px; }
.answers div { display: flex; gap: 10px; align-items: baseline; color: var(--muted); }
.answers strong { color: var(--text); }
.explain { background: var(--accent-soft); border-radius: var(--r-md); padding: 14px 16px; font-size: 14px; line-height: 1.55; color: var(--text); margin-bottom: 8px; }

.rootitem { padding: 12px 0; border-top: 1px solid var(--line); }
.rootitem:first-of-type { border-top: 0; padding-top: 0; }
.rootitem b { font-size: 15px; margin-left: 10px; color: var(--text); }
.rootitem p { font-size: 13px; line-height: 1.55; color: var(--muted); margin: 8px 0 0; }
.arrow { width: 16px; height: 16px; fill: none; stroke: var(--muted); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.pair { display: flex; align-items: center; gap: 8px; }

/* Inputs */
[data-testid="stTextInputRootElement"] { background: var(--card) !important; border: 1.5px solid var(--line) !important; border-radius: var(--r-md) !important; }
[data-testid="stTextInputRootElement"] * { background: transparent !important; border-color: transparent !important; }
[data-testid="stTextInputRootElement"]:focus-within { border-color: var(--accent) !important; }
[data-testid="stTextInput"] input { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; font-size: 15px; font-weight: 600; padding: 12px 14px; }
[data-testid="stTextInput"] input::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; font-weight: 500; }

/* Buttons */
.stApp button[kind], .stApp [data-testid^="stBaseButton"] {
  border-radius: var(--r-md); font-weight: 700; padding: 10px 20px; min-height: 44px;
  border: 1.5px solid var(--line); background: var(--card); color: var(--text); transition: filter .15s, border-color .15s;
}
.stApp [data-testid^="stBaseButton"] p { color: inherit; font-size: 14px; font-weight: 700; }
.stApp button[data-testid="stBaseButton-secondary"]:hover { border-color: var(--accent-line); color: var(--accent); }
.stApp button[data-testid="stBaseButton-primary"] { background: var(--accent); border-color: var(--accent); color: #fff; box-shadow: 0 10px 20px -10px var(--accent); }
.stApp button[data-testid="stBaseButton-primary"] p { color: #fff; }
.stApp button[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.08); color: #fff; }
.stApp button[data-testid^="stBaseButton"]:disabled { opacity: .45; box-shadow: none; }
.stApp .st-key-chips button[data-testid^="stBaseButton"] { min-height: 34px; padding: 4px 14px; border-radius: 999px; background: var(--card); border: 1.5px solid var(--accent-line); }
.stApp .st-key-chips button[data-testid^="stBaseButton"] p { font-size: 13px; color: var(--accent); }

/* Memory */
[data-testid="stRadio"] label p, [data-testid="stCheckbox"] label p, [data-testid="stToggle"] label p { color: var(--text); }
[data-testid="stToggle"] label > div:first-child { background-color: var(--idle-bg); border-radius: 999px; }
.st-key-card-you, .st-key-card-remember { min-height: 340px; }
.memnote { display: flex; gap: 10px; align-items: center; background: var(--accent-soft); border: 1px solid var(--accent-line); color: var(--text); border-radius: var(--r-md); padding: 10px 14px; font-size: 13.5px; line-height: 1.5; margin-bottom: 14px; }
.memnote b { color: var(--accent); }
[class*="st-key-memrow_"] { border-top: 1px solid var(--line); padding-top: 10px; margin-top: 4px; }
[class*="st-key-memrow_"]:first-of-type { border-top: 0; padding-top: 0; margin-top: 0; }
.stApp [class*="st-key-memrow_"] button[data-testid^="stBaseButton"] { min-height: 34px; padding: 4px 16px; border-radius: 999px; }
.stApp [class*="st-key-memrow_"] button[data-testid^="stBaseButton"] p { font-size: 13px; }
.st-key-memnav button[data-testid^="stBaseButton"] { min-height: 38px; padding: 6px 14px; }
[data-testid="stTextArea"] textarea { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; font-size: 14px; font-weight: 500; background: var(--card) !important; border-radius: var(--r-md); }
[data-testid="stTextArea"] textarea::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; }
[data-testid="stTextArea"] > div, [data-testid="stTextArea"] [data-baseweb] { background: var(--card) !important; border-color: var(--line) !important; border-radius: var(--r-md) !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--card) !important; border: 1.5px dashed var(--accent-line) !important; border-radius: var(--r-md); }
[data-testid="stElementToolbar"] { display: none !important; }
[data-testid="stAlert"] { border-radius: var(--r-md); }
[data-testid="stGraphVizChart"] svg { max-width: 100%; height: auto; }
[data-testid="stGraphVizChart"] { overflow-x: auto; }

@media (max-width: 1000px) {
  [data-testid="stMainBlockContainer"] { padding: 24px 20px 30px 20px !important; margin: 10px; border-radius: var(--r-lg); }
  .rail, .st-key-railnav { display: none; }
  .steps, .rings { grid-template-columns: 1fr; }
  .hero h1 { font-size: 34px; }
  .tabs { display: none; }
}
"""

st.markdown(
    "<style>" + css_vars(PAL) + STATIC_CSS
    + f".stApp{{background-image:{bg_curves(PAL['curve'])} !important;}}</style>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Small building blocks
# ----------------------------------------------------------------------
ICONS = {
    "home": '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/>',
    "quiz": '<polyline points="9 11 12 14 22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>',
    "map": '<circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.6" y1="13.5" x2="15.4" y2="17.5"/><line x1="15.4" y1="6.5" x2="8.6" y2="10.5"/>',
    "repeat": '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21v-1a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v1"/>',
    "check": '<polyline points="5 12.5 10 17.5 19 7"/>',
    "cross": '<line x1="6" y1="6" x2="18" y2="18"/><line x1="18" y1="6" x2="6" y2="18"/>',
    "arrow": '<line x1="4" y1="12" x2="20" y2="12"/><polyline points="14 6 20 12 14 18"/>',
}


def svg(name, cls=""):
    c = f' class="{cls}"' if cls else ""
    return f'<svg viewBox="0 0 24 24"{c}>{ICONS[name]}</svg>'


def chip(text, kind):
    return f'<span class="chip {kind}">{e(text)}</span>'


STATUS_CHIP = {
    "solid": ("Solid", "good"),
    "shaky": ("Shaky", "warn"),
    "weak": ("Weak", "bad"),
    "untested": ("Not tested", "idle"),
}


def status_chip(status):
    label, kind = STATUS_CHIP[status]
    return chip(label, kind)


def ring(pct, color, label, sub):
    r = 27
    c = 2 * math.pi * r
    off = c * (1 - max(0, min(100, pct)) / 100)
    return H(f"""
    <div class="ringcard">
      <svg viewBox="0 0 68 68">
        <circle cx="34" cy="34" r="{r}" fill="none" style="stroke:var(--line)" stroke-width="7"/>
        <circle cx="34" cy="34" r="{r}" fill="none" style="stroke:{color}" stroke-width="7" stroke-linecap="round"
                stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}" transform="rotate(-90 34 34)"/>
        <text x="34" y="39" text-anchor="middle" class="ringtxt">{int(round(pct))}%</text>
      </svg>
      <div><div class="rlabel">{e(label)}</div><div class="rsub">{e(sub)}</div></div>
    </div>""")


def hero(title, sub, small=False):
    cls = "hero sm" if small else "hero"
    st.markdown(H(f'<div class="{cls}"><h1>{e(title)}</h1><p>{e(sub)}</p></div>'), unsafe_allow_html=True)


def cname(agent, cid):
    return agent.concepts[cid]["name"]


def reset_session():
    for k in ("agent", "feedback", "view"):
        st.session_state.pop(k, None)


# ----------------------------------------------------------------------
# Memory helpers
# ----------------------------------------------------------------------
def get_name():
    """The student's name. The text box key disappears on other screens, so keep a copy too."""
    return str(st.session_state.get("student_name", st.session_state.get("student", ""))).strip()


def get_store():
    name = get_name()
    return MemoryStore(name) if name else None


STYLE_OPTIONS = ["Not set", "Short", "Step by step", "Examples first"]


def save_style():
    store = get_store()
    if store is None:
        return
    value = st.session_state.get("explain_style", "Not set")
    existing = store.find("preference", "format")
    if value == "Not set":
        if existing:
            store.delete(existing["id"])
        st.session_state.pref_msg = ("idle", "Explanation style cleared.")
        return
    store.upsert("preference", "format", value, label="Explanation style",
                 source="stated", confidence=0.9)
    st.session_state.pref_msg = ("good", f"Explanation style: {value}.")


def save_preference_note():
    store = get_store()
    if store is None:
        st.session_state.pref_msg = ("warn", "Type your name first, so I know whose memory to use.")
        return
    text = str(st.session_state.get("pref_note", "")).strip()
    if not text:
        st.session_state.pref_msg = ("warn", "Write a short study preference first.")
        return
    try:
        facts = [f for f in extract_profile_facts(text) if f["type"] == "preference"]
    except Exception:
        facts = []
    if not facts:
        st.session_state.pref_msg = ("idle", "No study preference found. Try: short explanations with examples.")
        return
    for f in facts:
        key = f["key"] if f["key"] in ("format", "language") else "format"
        if key == "format":
            key = "format_note"
        label = "Language" if key == "language" else "Explanation note"
        store.upsert("preference", key, f["value"], label=label, source="stated", confidence=0.9)
    st.session_state.pref_msg = ("good", "Remembered: " + ", ".join(f"{f['key']} = {f['value']}" for f in facts))
    st.session_state.pref_note = ""

def toggle_theme():
    st.session_state.theme_pick = "Light" if st.session_state.get("theme_pick", "Light") == "Dark" else "Dark"


def open_memory():
    st.session_state.view = "memory"


def close_memory():
    st.session_state.pop("view", None)


def explain_text(agent, cid):
    """Explanation for a concept, with the student's remembered context when the LLM layer supports it."""
    name = cname(agent, cid)
    ctx = ""
    if getattr(agent, "student", ""):
        try:
            store = MemoryStore(agent.student)
            q = dict(task="explain", topic=agent.topic, concepts=[cid],
                     related=sorted(agent.ancestors(cid)), text=name)
            ctx = build_context(retrieve(store, q))
        except Exception:
            ctx = ""
    if ctx:
        try:
            return llm.explain_concept(name, "root gap", memory_context=ctx)
        except TypeError:
            pass                       # llm.py does not take memory_context yet
    return llm.explain_concept(name, "root gap")


def sync_memory(agent):
    """Save long-term facts once when the report appears and once after the re-test."""
    if not getattr(agent, "student", "") or getattr(agent, "mem_phase", None) == agent.phase:
        return
    try:
        remember_session(MemoryStore(agent.student), agent)
    except Exception:
        pass                           # memory is a bonus, never crash the quiz for it
    agent.mem_phase = agent.phase


def show_graph(dot):
    for kw in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            st.graphviz_chart(dot, **kw)
            return
        except TypeError:
            continue


def gap_map_dot(agent):
    g = GRAPH[theme]
    roots = set(agent.report()["roots"]) if agent.phase in ("report", "retest", "done") else set()
    lines = [
        "digraph G {", "bgcolor=transparent;", "rankdir=LR;", "nodesep=0.32;", "ranksep=0.65;",
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, margin="0.22,0.12", penwidth=0];',
        f'edge [color="{g["edge"]}", arrowsize=0.7, penwidth=1.4];',
    ]
    for cid, c in agent.concepts.items():
        status = agent.tracker.status(cid)
        font = g["shaky_text"] if status == "shaky" else g["text"]
        extra = f', peripheries=2, color="{g["weak"]}", penwidth=2' if cid in roots else ""
        label = c["name"].replace('"', "'")
        lines.append(f'"{cid}" [label="{label}", fillcolor="{g[status]}", fontcolor="{font}"{extra}];')
        for p in c["prerequisites"]:
            lines.append(f'"{p}" -> "{cid}";')
    lines.append("}")
    return "\n".join(lines)


def legend_chips():
    return " ".join(status_chip(s) for s in ("solid", "shaky", "weak", "untested"))


# ----------------------------------------------------------------------
# Illustrations for the start screen
# ----------------------------------------------------------------------
INK = "var(--text)"
SOFT = "var(--accent-soft)"
ACC = "var(--accent)"
SUN = "#ffc857"

ILL_PROBE = H(f"""
<svg viewBox="0 0 120 84" fill="none">
  <rect x="20" y="8" width="80" height="68" rx="12" style="fill:{SOFT};stroke:{INK}" stroke-width="2"/>
  <circle cx="36" cy="26" r="6" style="fill:{SUN};stroke:{INK}" stroke-width="2"/>
  <rect x="50" y="22" width="38" height="8" rx="4" style="fill:var(--card);stroke:{INK}" stroke-width="2"/>
  <circle cx="36" cy="46" r="6" style="fill:var(--card);stroke:{INK}" stroke-width="2"/>
  <rect x="50" y="42" width="28" height="8" rx="4" style="fill:var(--card);stroke:{INK}" stroke-width="2"/>
  <circle cx="36" cy="64" r="6" style="fill:var(--card);stroke:{INK}" stroke-width="2"/>
  <rect x="50" y="60" width="34" height="8" rx="4" style="fill:var(--card);stroke:{INK}" stroke-width="2"/>
  <path d="M32.5 26l2.5 2.5 4-5" style="stroke:{INK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>""")

ILL_DETECT = H(f"""
<svg viewBox="0 0 120 84" fill="none">
  <path d="M60 22L32 58M60 22L88 58M32 58L60 66M88 58L60 66" style="stroke:{INK}" stroke-width="2" stroke-linecap="round"/>
  <circle cx="60" cy="20" r="12" style="fill:#ffd9e1;stroke:{INK}" stroke-width="2"/>
  <circle cx="60" cy="20" r="18" stroke="#ef5777" stroke-width="2" stroke-dasharray="3 4"/>
  <circle cx="32" cy="58" r="10" style="fill:{SOFT};stroke:{INK}" stroke-width="2"/>
  <circle cx="88" cy="58" r="10" style="fill:{SOFT};stroke:{INK}" stroke-width="2"/>
  <circle cx="60" cy="68" r="8" style="fill:{SUN};stroke:{INK}" stroke-width="2"/>
</svg>""")

ILL_LOOP = H(f"""
<svg viewBox="0 0 120 84" fill="none">
  <path d="M84 30a28 28 0 0 0-48-6" style="stroke:{INK}" stroke-width="2" stroke-linecap="round"/>
  <polyline points="34 10 36 24 50 24" style="stroke:{INK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M36 54a28 28 0 0 0 48 6" style="stroke:{INK}" stroke-width="2" stroke-linecap="round"/>
  <polyline points="86 74 84 60 70 60" style="stroke:{INK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="60" cy="42" r="14" style="fill:{SUN};stroke:{INK}" stroke-width="2"/>
  <path d="M53 42l5 5 9-10" style="stroke:{INK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
</svg>""")


# ----------------------------------------------------------------------
# Shell: rail and top bar
# ----------------------------------------------------------------------
def current_stage():
    if st.session_state.get("view") == "memory":
        return "memory"
    return session_stage()


def session_stage():
    agent = st.session_state.get("agent")
    if agent is None:
        return "start"
    return {"diagnostic": "diagnostic", "report": "report", "retest": "retest", "done": "retest"}[agent.phase]


STAGES = [
    ("start", "home", "Start"),
    ("diagnostic", "quiz", "Diagnostic"),
    ("report", "map", "Gap map"),
    ("retest", "repeat", "Re-test"),
]
# (stage, material icon, tooltip)
RAIL = [
    ("start", "home", "Start page (ends the current session)"),
    ("diagnostic", "task_alt", "Diagnostic"),
    ("report", "hub", "Gap map"),
    ("retest", "sync", "Re-test"),
    ("memory", "person", "My memory"),
]


def render_shell():
    stage = current_stage()
    st.markdown('<div class="rail"></div>', unsafe_allow_html=True)

    # Clickable side icons. Home starts over, the person icon opens My memory, and the
    # icon of the stage you are in goes back to it. Other stages are shown but not clickable.
    in_memory = st.session_state.get("view") == "memory"
    here = session_stage()
    with st.container(key="railnav"):
        for key, icon, tip in RAIL:
            on = key == stage
            if key == "start":
                action, enabled = reset_session, True
            elif key == "memory":
                action, enabled = open_memory, True
            else:
                action, enabled = close_memory, (key == here and in_memory) or on
            st.button(tip, icon=f":material/{icon}:", help=tip, disabled=not enabled, on_click=action,
                      key=f"{'railon' if on else 'railoff'}_{key}")

    with st.container(key="topbar"):
        c1, c2, c3 = st.columns([3, 5, 6], vertical_alignment="center")
        with c1:
            st.markdown(H(f'<div class="brand"><span class="mark">{svg("map")}</span>Gap Detector</div>'),
                        unsafe_allow_html=True)
        with c2:
            tabs = "".join(
                f'<span class="tab{" on" if key == stage else ""}">{svg(icon)}{label}</span>'
                for key, icon, label in STAGES[1:]
            )
            st.markdown(H(f'<div class="tabs">{tabs}</div>'), unsafe_allow_html=True)
        with c3:
            with st.container(key="topactions"):
                dark = st.session_state.get("theme_pick", "Light") == "Dark"
                st.button("Light mode" if dark else "Dark mode",
                          icon=":material/light_mode:" if dark else ":material/dark_mode:",
                          on_click=toggle_theme, key="themebtn")
                st.button("Back" if in_memory else "My memory", on_click=close_memory if in_memory else open_memory,
                          key="memnav")
                if "agent" in st.session_state:
                    st.button("New session", on_click=reset_session, key="newbtn")


# ----------------------------------------------------------------------
# Screens
# ----------------------------------------------------------------------
def recent_sessions(n=3):
    try:
        with open(storage.PATH, "r", encoding="utf-8") as f:
            return json.load(f)[-n:][::-1]
    except Exception:
        return []


def session_row(s):
    before = s.get("before") or {}
    after = s.get("after") or {}
    weak = [c for c, v in before.items() if v.get("status") == "weak"]
    closed = [c for c in weak if (after.get(c) or {}).get("status") == "solid"]
    if not weak:
        label, kind = "No gaps found", "good"
    else:
        label = f"{len(closed)} of {len(weak)} gaps closed"
        kind = "good" if len(closed) == len(weak) else ("warn" if closed else "idle")
    try:
        when = datetime.strptime(s["saved_at"], "%Y-%m-%d %H:%M:%S").strftime("%d %b, %I:%M %p")
    except Exception:
        when = s.get("saved_at", "")
    return H(f'<div class="srow"><div><b>{e(s.get("topic", ""))}</b><small>{e(when)}</small></div>{chip(label, kind)}</div>')


def pick_topic(t):
    st.session_state.topic = t


def start_screen():
    st.session_state.setdefault("topic", "Python basics")
    demo = hasattr(llm, "_QUESTION_BANK")

    left, right = st.columns([5, 7], vertical_alignment="center")
    with left:
        hero("Find the gap behind the mistake.",
             "Answer a short quiz that adapts as you go. Every wrong answer is traced back to the concept it depends on.")
    with right:
        st.markdown(H(f"""
        <div class="steps">
          <div class="stepcard">{ILL_PROBE}<b>Probe</b><span>A short quiz that adapts to each answer.</span></div>
          <div class="stepcard">{ILL_DETECT}<b>Detect</b><span>Wrong answers are traced back to the root concept.</span></div>
          <div class="stepcard">{ILL_LOOP}<b>Close the loop</b><span>Re-test only what was weak and watch it improve.</span></div>
        </div>"""), unsafe_allow_html=True)

    c1, c2, c3 = st.columns([5, 4, 3])
    with c1:
        with st.container(key="card-topic"):
            st.markdown('<div class="ctitle">What are you studying?</div>', unsafe_allow_html=True)
            topic = st.text_input("Topic", key="topic", label_visibility="collapsed",
                                  placeholder="For example, SQL joins")
            suggestions = ["Python basics"] if demo else ["Python basics", "SQL joins", "Photosynthesis", "Newton's laws"]
            with st.container(key="chips"):
                for i in range(0, len(suggestions), 2):
                    cols = st.columns(2)
                    for col, t in zip(cols, suggestions[i:i + 2]):
                        with col:
                            st.button(t, key=f"chip_{t}", on_click=pick_topic, args=(t,))
            if demo:
                st.markdown('<div class="csub">Sample questions only cover Python basics until the Gemini part is connected.</div>',
                            unsafe_allow_html=True)
            if st.button("Start diagnostic", type="primary", disabled=not topic.strip()):
                try:
                    new_agent = GapDetectorAgent(topic.strip())
                    new_agent.student = get_name()
                    new_agent.remembered = []
                    if new_agent.student:
                        mem = MemoryStore(new_agent.student)
                        mem.refresh_staleness()
                        new_agent.remembered = priority_concepts(mem, new_agent.concepts.keys())
                        new_agent.priority_queue = list(new_agent.remembered)
                    st.session_state.agent = new_agent
                    st.session_state.feedback = None
                    st.rerun()
                except Exception as ex:
                    st.error(f"Could not start the diagnostic: {ex}")

    with c2:
        with st.container(key="card-recent"):
            st.markdown('<div class="ctitle">Recent sessions</div>', unsafe_allow_html=True)
            sessions = recent_sessions()
            if sessions:
                st.markdown("".join(session_row(s) for s in sessions), unsafe_allow_html=True)
            else:
                st.markdown('<div class="csub" style="margin:0">Nothing yet. Finish a re-test and the result shows up here.</div>',
                            unsafe_allow_html=True)

    with c3:
        with st.container(key="card-legend"):
            st.markdown('<div class="ctitle">Reading the map</div>', unsafe_allow_html=True)
            rows = [
                ("solid", "Answered right, or assumed from a harder answer."),
                ("shaky", "Mixed answers. Needs one more check."),
                ("weak", "Answered wrong."),
                ("untested", "Not asked."),
            ]
            st.markdown("".join(H(f'<div class="lrow">{status_chip(s)}<span>{e(t)}</span></div>') for s, t in rows),
                        unsafe_allow_html=True)

    y1, y2 = st.columns([5, 7])
    with y1:
        with st.container(key="card-you"):
            st.markdown('<div class="ctitle">Your name</div>'
                        '<div class="csub">This name keys your memory on this browser. I save weak concepts, misconceptions, session history and how you like explanations, not a personal profile.</div>',
                        unsafe_allow_html=True)
            st.text_input("Your name", value=st.session_state.get("student", ""), key="student_name",
                          placeholder="Your name", label_visibility="collapsed")
            st.session_state.student = get_name()
            store = get_store()
            saved_style = store.find("preference", "format") if store else None
            style_options = list(STYLE_OPTIONS)
            if saved_style and saved_style["value"] not in style_options:
                style_options.append(saved_style["value"])
            saved_value = saved_style["value"] if saved_style and saved_style["value"] in style_options else "Not set"
            st.markdown('<div class="csub" style="margin:14px 0 4px">How I like explanations</div>', unsafe_allow_html=True)
            st.selectbox("Explanation style", style_options, index=style_options.index(saved_value),
                         key="explain_style", on_change=save_style, label_visibility="collapsed",
                         disabled=not bool(get_name()))
            with st.expander("Or describe your explanation style (optional)"):
                st.text_input("Study preference", key="pref_note", label_visibility="collapsed",
                              placeholder="e.g. short explanations with examples")
                st.button("Save preference", on_click=save_preference_note)
            pref_msg = st.session_state.get("pref_msg")
            if pref_msg:
                kind, text = pref_msg
                st.markdown(H(f'<div style="margin-top:8px">{chip(text, kind)}</div>'), unsafe_allow_html=True)
            st.markdown('<div class="csub" style="margin:10px 0 0">Use the same name next time to continue where you left off.</div>',
                        unsafe_allow_html=True)
    with y2:
        with st.container(key="card-remember"):
            st.markdown('<div class="ctitle">What I remember</div>', unsafe_allow_html=True)
            mem = get_store()
            items = mem.list() if mem else []
            weak = [i for i in items if i["type"] == "weak_concept" and i["status"] != "resolved"]
            fixed = [i for i in items if i["type"] == "weak_concept" and i["status"] == "resolved"]
            history = sorted((i for i in items if i["type"] == "history"), key=lambda i: -i["updated_at"])
            rows = ""
            prefs = [i for i in items if i["type"] == "preference" and i["status"] != "resolved"]
            if prefs:
                lines = ", ".join(f"{i.get('label') or i['key']}: {i['value']}" for i in prefs[:3])
                rows += H(f'<div class="srow"><div><b>Preferences</b><small>{e(lines)}</small></div></div>')
            if weak:
                rows += H(f'<div class="srow"><div><b>Weak spots</b><small>{e(", ".join(i["label"] for i in weak[:6]))}</small></div></div>')
            if history:
                rows += H(f'<div class="srow"><div><b>Last session</b><small>{e(history[0]["value"])}</small></div></div>')
            if fixed:
                rows += H(f'<div class="srow"><div><b>Fixed</b><small>{e(", ".join(i["label"] for i in fixed[:4]))}</small></div></div>')
            if rows:
                st.markdown(rows, unsafe_allow_html=True)
                st.button("Open My memory", on_click=open_memory, key="open_mem_card")
            else:
                st.markdown('<div class="csub" style="margin:0">Nothing yet. Set an explanation style or finish a session, and I will remember the long-term parts.</div>',
                            unsafe_allow_html=True)


def mastery_card(agent):
    rows = []
    for cid in agent.order:
        status = agent.tracker.status(cid)
        score = agent.tracker.score[cid] if status != "untested" else 0
        color = {"solid": "var(--good)", "shaky": "#f6b73c", "weak": "var(--bad)", "untested": "var(--line)"}[status]
        label = status_chip(status)
        if cid in agent.tracker.inferred:
            label = chip("Assumed", "good")
        rows.append(H(f"""
        <div class="mrow"><div class="mname">{e(cname(agent, cid))}</div>
        <div class="bar"><i style="width:{score * 100:.0f}%;background:{color}"></i></div>{label}</div>"""))
    st.markdown('<div class="ctitle">Your mastery so far</div>' + "".join(rows), unsafe_allow_html=True)


def next_question():
    st.session_state.feedback = None


def quiz_screen(agent):
    fb = st.session_state.get("feedback")
    q = None
    if not fb:
        q = agent.get_question()
        if q is None:
            st.rerun()
            return

    phase_label = "Diagnostic" if agent.phase == "diagnostic" else "Re-test"
    answered = [h for h in agent.history if h["phase"] == agent.phase]
    number = len(answered) if fb else len(answered) + 1
    hero(f"{phase_label}: question {number}",
         "Pick the best answer. Concepts you already know are skipped, and a wrong answer sends us back to check what it relies on.",
         small=True)

    if agent.phase == "diagnostic" and getattr(agent, "remembered", None):
        names = ", ".join(cname(agent, c) for c in agent.remembered)
        st.markdown(H(f'<div class="memnote"><span><b>Remembered from last time:</b> {e(names)} was a gap, so we check it first.</span></div>'),
                    unsafe_allow_html=True)

    left, right = st.columns([7, 4])
    with left:
        with st.container(key="card-quiz"):
            if fb:
                cls, icon, title = ("good", "check", "Correct") if fb["correct"] else ("bad", "cross", "Not quite")
                st.markdown(H(f"""
                <div class="crumb">{chip(fb["concept"], "accent")}</div>
                <div class="qtext sm">{e(fb["question"])}</div>
                <div class="result {cls}"><span class="badge">{svg(icon)}</span><b>{title}</b></div>
                <div class="answers">
                  <div>Your answer <strong>{e(str(fb["choice"]))}</strong></div>
                  <div>Correct answer <strong>{e(str(fb["correct_answer"]))}</strong></div>
                </div>
                {'<div class="explain">' + e(fb["explanation"]) + '</div>' if fb["explanation"] else ''}"""),
                    unsafe_allow_html=True)
                st.button("Next question", type="primary", on_click=next_question)
            else:
                level = "Easier question" if q.get("difficulty", 1) == 1 else "Harder question"
                st.markdown(H(f"""
                <div class="crumb">{chip(cname(agent, q["concept_id"]), "accent")}{chip(level, "idle")}</div>
                <div class="qtext">{e(q["question"])}</div>"""), unsafe_allow_html=True)
                with st.container(key="quizopts"):
                    choice = st.radio("Answer", q["options"], index=None, key=f"radio_{q['id']}",
                                      label_visibility="collapsed")
                if st.button("Submit answer", type="primary", disabled=choice is None):
                    result = agent.submit_answer(choice)
                    st.session_state.feedback = {**result, "question": q["question"], "choice": choice}
                    st.rerun()

    with right:
        with st.container(key="card-mastery"):
            mastery_card(agent)


def report_screen(agent):
    rep = agent.report()
    total = len(agent.order)
    solid = sum(1 for s in rep["status"].values() if s == "solid")
    weak = len(rep["weak"])
    answered = len(agent.history)
    right_n = sum(1 for h in agent.history if h["correct"])

    if weak:
        names = ", ".join(cname(agent, c) for c in rep["roots"])
        hero("Your gap map", f"{weak} of {total} concepts are weak. Start with {names}, because the others lean on it.", small=True)
    else:
        hero("Your gap map", "No gaps found. Every concept checked out as solid.", small=True)

    st.markdown(
        '<div class="rings">'
        + ring(solid / total * 100, "var(--good)", "Solid", f"{solid} of {total} concepts")
        + ring(weak / total * 100, "var(--bad)", "Weak", f"{weak} of {total} concepts")
        + ring((right_n / answered * 100) if answered else 0, "var(--accent)", "Correct answers", f"{right_n} of {answered} questions")
        + "</div>",
        unsafe_allow_html=True,
    )

    old = getattr(agent, "remembered", [])
    if old:
        still = [c for c in old if c in rep["weak"]]
        fixed = [c for c in old if rep["status"][c] == "solid"]
        bits = []
        if still:
            bits.append("<b>Still weak from last time:</b> " + e(", ".join(cname(agent, c) for c in still)) + ".")
        if fixed:
            bits.append("<b>Fixed since last time:</b> " + e(", ".join(cname(agent, c) for c in fixed)) + ".")
        if bits:
            st.markdown(H(f'<div class="memnote"><span>{" ".join(bits)}</span></div>'), unsafe_allow_html=True)

    left, right = st.columns([7, 4])
    with left:
        with st.container(key="card-map"):
            st.markdown(H(f'<div class="ctitle">Concept map</div><div class="csub">Arrows point from a prerequisite to the concept built on it. A double outline marks a root gap.</div><div style="margin-bottom:6px">{legend_chips()}</div>'),
                        unsafe_allow_html=True)
            show_graph(gap_map_dot(agent))
    with right:
        with st.container(key="card-roots"):
            if rep["roots"]:
                items = "".join(
                    H(f'<div class="rootitem">{chip("Root gap", "bad")}{chip("Remembered", "accent") if c in old else ""}<b>{e(cname(agent, c))}</b><p>{e(explain_text(agent, c))}</p></div>')
                    for c in rep["roots"]
                )
                st.markdown('<div class="ctitle">Fix these first</div>' + items, unsafe_allow_html=True)
            else:
                st.markdown('<div class="ctitle">Nothing to fix</div><div class="csub" style="margin:0">You can start a new session on another topic.</div>',
                            unsafe_allow_html=True)
            if rep["weak"]:
                st.button("Practice my gaps", type="primary", on_click=agent.start_retest)

        if rep["downstream"]:
            with st.container(key="card-downstream"):
                items = "".join(
                    H(f'<div class="srow"><div><b>{e(cname(agent, c))}</b><small>Depends on {e(", ".join(cname(agent, p) for p in causes))}</small></div>{chip("Weak", "bad")}</div>')
                    for c, causes in rep["downstream"].items()
                )
                st.markdown('<div class="ctitle">Weak because of those</div>' + items, unsafe_allow_html=True)

        if rep["inferred"]:
            names = ", ".join(cname(agent, c) for c in rep["inferred"])
            st.markdown(H(f'<div class="card"><div class="ctitle">Assumed solid</div><div class="csub" style="margin:0">You answered a harder question correctly, so we did not ask about {e(names)}.</div></div>'),
                        unsafe_allow_html=True)


def final_screen(agent):
    if not agent.saved:
        try:
            storage.save_session(agent)
        except Exception:
            pass  # saving is a bonus, never crash the app for it
        agent.saved = True

    weak_before = [c for c, v in agent.before.items() if v["status"] == "weak"]
    now = {c: agent.tracker.status(c) for c in weak_before}
    closed = [c for c in weak_before if now[c] == "solid"]
    improving = [c for c in weak_before if now[c] == "shaky"]
    still = [c for c in weak_before if now[c] == "weak"]
    n = max(1, len(weak_before))

    hero("Re-test results", f"{len(closed)} of {len(weak_before)} gaps closed.", small=True)
    st.markdown(
        '<div class="rings">'
        + ring(len(closed) / n * 100, "var(--good)", "Closed", f"{len(closed)} of {len(weak_before)} gaps")
        + ring(len(improving) / n * 100, "#f6b73c", "Improving", f"{len(improving)} of {len(weak_before)} gaps")
        + ring(len(still) / n * 100, "var(--bad)", "Still weak", f"{len(still)} of {len(weak_before)} gaps")
        + "</div>",
        unsafe_allow_html=True,
    )

    notes = {
        "solid": "Gap closed.",
        "shaky": "Improving. One more correct answer would close it.",
        "weak": "Still weak. Worth another look.",
    }
    left, right = st.columns([7, 4])
    with left:
        with st.container(key="card-map"):
            st.markdown(H(f'<div class="ctitle">Concept map after the re-test</div><div style="margin-bottom:6px">{legend_chips()}</div>'),
                        unsafe_allow_html=True)
            show_graph(gap_map_dot(agent))
    with right:
        with st.container(key="card-after"):
            rows = "".join(
                H(f'<div class="srow"><div><b>{e(cname(agent, c))}</b><small>{e(notes.get(now[c], ""))}</small></div>'
                  f'<div class="pair">{status_chip("weak")}{svg("arrow", "arrow")}{status_chip(now[c])}</div></div>')
                for c in weak_before
            )
            st.markdown('<div class="ctitle">Before and after</div>' + rows, unsafe_allow_html=True)
            st.button("Start a new session", type="primary", on_click=reset_session)


# ----------------------------------------------------------------------
# My memory screen
# ----------------------------------------------------------------------
def do_delete(name, item_id):
    store = MemoryStore(name)
    it = store.get(item_id)
    store.delete(item_id)
    if it and it.get("type") == "preference" and it.get("key") == "format":
        st.session_state.pop("explain_style", None)


def do_edit(name, item_id, key):
    value = str(st.session_state.get(key, "")).strip()
    if value:
        store = MemoryStore(name)
        it = store.get(item_id)
        store.edit(item_id, value)
        if it and it.get("type") == "preference" and it.get("key") == "format":
            st.session_state.explain_style = value


def do_fixed(name, item_id):
    MemoryStore(name).set_status(item_id, "resolved")


def do_share(name, item_id, key):
    MemoryStore(name).set_sharing(item_id, [PLANNER] if st.session_state.get(key) else [])


def do_clear(name):
    MemoryStore(name).clear()
    st.session_state.pop("wipe_ok", None)
    st.session_state.pop("explain_style", None)
    st.session_state.pop("pref_note", None)


def do_import(name):
    up = st.session_state.get(f"imp_file_{st.session_state.get('imp_n', 0)}")
    if up is None:
        st.session_state.imp_msg = ("error", "Choose a memory file first.")
        return
    mode = "replace" if str(st.session_state.get("imp_mode", "")).startswith("Replace") else "merge"
    try:
        n = MemoryStore(name).import_json(up.getvalue().decode("utf-8"), mode=mode)
        st.session_state.imp_msg = ("success", f"Imported. {n} memories added or updated.")
        st.session_state.imp_n = st.session_state.get("imp_n", 0) + 1
        st.session_state.pop("explain_style", None)
    except (ValueError, UnicodeDecodeError) as ex:
        st.session_state.imp_msg = ("error", f"That file could not be imported, so nothing changed. {ex}")


SECTIONS = [
    ("Preferences", ("preference",), "How you like explanations. I use this when I teach a gap."),
    ("Weak spots", ("weak_concept",), "Concepts I found hard for you. I check these first next time."),
    ("Misconceptions", ("misconception",), "Specific wrong ideas I noticed in your answers."),
    ("Past sessions", ("history",), "One line per session."),
]


def memory_row(name, it):
    state = {"active": ("Active", "good"), "stale": ("Not seen for 30+ days", "warn"), "resolved": ("Fixed", "idle")}[it["status"]]
    src = ("You said", "accent") if it["source"] == "stated" else ("I noticed", "idle")
    if it["type"] in ("weak_concept", "misconception"):
        title = it["label"]
        sub = it["value"][0].upper() + it["value"][1:]
        if it["topic"]:
            sub += f" ({it['topic']})"
    elif it["type"] == "history":
        title = it["label"]
        sub = it["value"]
    else:
        title = (it.get("label") or it["key"]).replace("_", " ").capitalize()
        sub = it["value"][0].upper() + it["value"][1:]
    iid = it["id"]
    with st.container(key=f"memrow_{iid}"):
        st.markdown(H(f'<div class="srow"><div><b>{e(title)}</b><small>{e(sub)}</small></div>'
                      f'<div class="pair">{chip(*state)}{chip(*src)}</div></div>'), unsafe_allow_html=True)
        a, b, c = st.columns([5, 2, 2], vertical_alignment="center")
        with a:
            skey = f"share_{iid}"
            st.toggle("Share with study planner", value=PLANNER in it["shared_with"], key=skey,
                      on_change=do_share, args=(name, iid, skey))
        with b:
            if it["type"] in ("goal", "preference", "misconception"):
                with st.popover("Edit"):
                    ekey = f"edit_{iid}"
                    st.text_input("New value", value=it["value"], key=ekey)
                    st.button("Save change", key=f"save_{iid}", type="primary", on_click=do_edit, args=(name, iid, ekey))
            elif it["type"] == "weak_concept" and it["status"] != "resolved":
                st.button("Mark fixed", key=f"fix_{iid}", on_click=do_fixed, args=(name, iid))
        with c:
            st.button("Delete", key=f"del_{iid}", on_click=do_delete, args=(name, iid))


def memory_screen():
    hero("My memory", "Everything I remember for this name. Fix it, share it or delete it any time.", small=True)
    name = get_name()
    store = get_store()
    if store is None:
        with st.container(key="card-nomem"):
            st.markdown('<div class="ctitle">No name yet</div><div class="csub" style="margin:0 0 12px">Go back and type your name on the start page, and your memory will show up here.</div>',
                        unsafe_allow_html=True)
            st.button("Back to start", on_click=close_memory, type="primary", key="nomem_back")
        return

    store.refresh_staleness()
    items = store.list()
    left, right = st.columns([7, 4])
    with left:
        if not items:
            with st.container(key="card-memempty"):
                st.markdown(H(f'<div class="ctitle">Nothing remembered for {e(name)} yet</div><div class="csub" style="margin:0">Finish a session and the long-term parts appear here.</div>'),
                            unsafe_allow_html=True)
        for n, (title, types, sub) in enumerate(SECTIONS):
            group = [i for i in items if i["type"] in types]
            if types == ("history",):
                group = sorted(group, key=lambda i: -i["updated_at"])[:5]
            if not group:
                continue
            with st.container(key=f"card-mem-{n}"):
                st.markdown(f'<div class="ctitle">{e(title)}</div><div class="csub">{e(sub)}</div>', unsafe_allow_html=True)
                for it in group:
                    memory_row(name, it)

    with right:
        with st.container(key="card-planner"):
            plan = build_plan(store)
            st.markdown('<div class="ctitle">Study planner</div>'
                        '<div class="csub">A second agent that uses the same memory. It only sees what you switch on with Share.</div>',
                        unsafe_allow_html=True)
            if not plan["shared"]:
                st.markdown('<div class="csub" style="margin:0">Nothing shared yet. Switch on Share for a weak spot and a plan appears here.</div>',
                            unsafe_allow_html=True)
            else:
                head = []
                if plan["goal"]:
                    head.append(f"Goal: {plan['goal']}")
                if plan["language"]:
                    head.append(f"Language: {plan['language']}")
                if plan.get("format"):
                    head.append(f"Explanation: {plan['format']}")
                if head:
                    st.markdown(H(f'<div class="memnote"><span>{e(" | ".join(head))}</span></div>'), unsafe_allow_html=True)
                if plan["steps"]:
                    st.markdown("".join(
                        H(f'<div class="srow"><div><b>Day {s["day"]}: {e(s["title"])}</b><small>{e(s["detail"])}</small></div></div>')
                        for s in plan["steps"]), unsafe_allow_html=True)
                else:
                    st.markdown('<div class="csub" style="margin:0">No weak spots shared, so there is nothing to plan yet.</div>',
                                unsafe_allow_html=True)

        with st.container(key="card-move"):
            st.markdown('<div class="ctitle">Take it with you</div>'
                        '<div class="csub">Download your memory and load it on another device or browser.</div>',
                        unsafe_allow_html=True)
            st.download_button("Download my memory", data=store.export_json(), file_name=f"{slugify(name)}-memory.json",
                               mime="application/json", key="dl_mem")
            st.file_uploader("Memory file", type="json", key=f"imp_file_{st.session_state.get('imp_n', 0)}",
                             label_visibility="collapsed")
            st.radio("When importing", ["Merge with what I have", "Replace everything"], key="imp_mode",
                     label_visibility="collapsed")
            st.button("Import", on_click=do_import, args=(name,), key="imp_btn")
            msg = st.session_state.get("imp_msg")
            if msg:
                getattr(st, msg[0])(msg[1])

        with st.container(key="card-wipe"):
            st.markdown('<div class="ctitle">Delete everything</div><div class="csub">Removes every memory for this name. This cannot be undone.</div>',
                        unsafe_allow_html=True)
            ok = st.checkbox("I am sure", key="wipe_ok")
            st.button("Delete all my memory", disabled=not ok, on_click=do_clear, args=(name,), key="wipe_btn")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
render_shell()

agent = st.session_state.get("agent")
if st.session_state.get("view") == "memory":
    memory_screen()
elif agent is None:
    start_screen()
elif agent.phase in ("diagnostic", "retest"):
    quiz_screen(agent)
else:
    sync_memory(agent)
    if agent.phase == "report":
        report_screen(agent)
    else:
        final_screen(agent)
