"""
GENÇ-ÖZELGE — GİB Özelge Hukuki Arama Motoru — Pinecone + BM25 Hybrid
"""

import glob
import html as html_lib
import json
import os
import pickle
import re

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

try:
    import ml_ranker
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

load_dotenv(override=True)

st.set_page_config(
    page_title="GENÇ-ÖZELGE",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Initialize interactive state tracking ──────────────────────────────────
if "activeNav" not in st.session_state:
    st.session_state.activeNav = "ozelge"  # ozelge, danistay, mevzuat, akademik
if "derinMode" not in st.session_state:
    st.session_state.derinMode = None  # None, "cok", "kron"
if "bm25_mode" not in st.session_state:
    st.session_state.bm25_mode = True  # BM25 hybrid search toggle
if "aiOzet_visible" not in st.session_state:
    st.session_state.aiOzet_visible = False  # AI summary panel visibility
if "ollama_mode" not in st.session_state:
    st.session_state.ollama_mode = os.getenv("USE_OLLAMA", "").lower() in ("true", "1", "yes")
if "kelimeFiltre" not in st.session_state:
    st.session_state.kelimeFiltre = False  # Word filtering toggle
if "topbar_filters" not in st.session_state:
    st.session_state.topbar_filters = False  # Show filter panel

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
INDEX_FILE = os.path.join(OUTPUT_DIR, "bm25_index.pkl")
NOTES_FILE = os.path.join(OUTPUT_DIR, "notes.json")
SAVED_FILE = os.path.join(OUTPUT_DIR, "saved.json")
TOP_N_DEFAULT = 25
TOP_N_MAX     = 100
RRF_K         = 60

PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ozelge")
PINECONE_HOST       = os.getenv("PINECONE_HOST", "")
USE_PINECONE        = bool(PINECONE_API_KEY)

# ── CSS — GENÇ-ÖZELGE · Light Theme (Navy + White) ──────────────────────────
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,500;8..60,600;8..60,700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Tokens ─────────────────────────────────────────────────────────────── */
:root {
  --navy:     #0b2545;
  --navy2:    #13315c;
  --navy3:    #1a4070;
  --gold:     #b8860b;
  --gold-lt:  #f5e6b8;

  --bg:       #f5f4f0;
  --bg2:      #eceae3;
  --surface:  #ffffff;
  --surface2: #faf9f5;

  --ink:      #1a1d24;
  --ink2:     #3d4452;
  --ink3:     #6b7280;

  --line:     #dddbd2;
  --line2:    #cbc9bf;
  --line3:    #eae8e0;

  --hover:    #f0ede4;
  --sel:      #e6ecf5;

  --accent-blue:  #2563eb;
  --accent-green: #16a34a;
  --accent-amber: #d97706;

  --r:  4px;
  --r2: 8px;
  --sh:    0 1px 3px rgba(11,37,69,.08), 0 4px 16px rgba(11,37,69,.06);
  --sh-lg: 0 8px 32px rgba(11,37,69,.14);

  --font-sans:  'Inter Tight', 'Inter', system-ui, sans-serif;
  --font-serif: 'Source Serif 4', Georgia, serif;
  --font-mono:  'JetBrains Mono', ui-monospace, monospace;

  --sidebar-w: 220px;
}

/* ── Base ───────────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
  font-family: var(--font-sans) !important;
  background: var(--bg) !important;
  color: var(--ink) !important;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container {
  padding: 0.8rem 1.2rem 0 1.2rem !important;
  max-width: 100% !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: rgba(107,114,128,.22);
  border-radius: 4px;
  border: 2px solid transparent;
  background-clip: content-box;
}
::-webkit-scrollbar-thumb:hover {
  background: rgba(107,114,128,.4);
  background-clip: content-box;
}

/* Text selection */
::selection { background: var(--sel); color: var(--ink); }

/* ══════════════════════════════════════════════════════════════════════════
   SIDEBAR — navy background
   ══════════════════════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
  background: var(--navy) !important;
  border-right: 1px solid rgba(255,255,255,.06) !important;
}
[data-testid="stSidebar"] > div { padding-top: 0.5rem !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: rgba(255,255,255,.7) !important;
}
[data-testid="stSidebar"] label {
  color: rgba(255,255,255,.6) !important;
}
[data-testid="stSidebar"] .stSelectbox > div > div {
  background: rgba(255,255,255,.08) !important;
  border-color: rgba(255,255,255,.12) !important;
  color: rgba(255,255,255,.85) !important;
}

/* Logo */
.logo-section {
  padding: 14px 0 12px;
  border-bottom: 1px solid rgba(255,255,255,.08);
  margin-bottom: 10px;
}
.logo-row { display: flex; align-items: center; gap: 10px; }
.logo-icon {
  width: 34px; height: 34px;
  background: var(--gold);
  border-radius: 3px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem;
  flex-shrink: 0;
}
.logo-text {
  font-family: var(--font-serif);
  font-size: 1.05rem;
  font-weight: 700;
  color: #fff;
  letter-spacing: -0.01em;
  line-height: 1.1;
}
.logo-text em { color: var(--gold); font-style: normal; }
.logo-tagline {
  font-size: 0.6rem;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: rgba(255,255,255,.45);
  padding-top: 4px;
}

/* Sidebar section labels */
.sb-section-label {
  font-size: 0.6rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: rgba(255,255,255,.38);
  margin-bottom: 8px;
  display: flex;
  align-items: center;
  gap: 6px;
}

/* Sidebar nav items */
.nav-item-main {
  display: flex; align-items: center; gap: 9px;
  padding: 9px 14px 9px 24px;
  font-size: 0.79rem;
  font-weight: 500;
  color: rgba(255,255,255,.65);
  margin-bottom: 1px;
  transition: background .12s, color .12s;
  position: relative;
}
.nav-item-main:hover {
  background: rgba(255,255,255,.07);
  color: rgba(255,255,255,.9);
}
.nav-item-main.open {
  background: rgba(255,255,255,.1);
  color: #fff;
}
.nav-item-main.open::before {
  content: "";
  position: absolute;
  left: 0; top: 0; bottom: 0;
  width: 3px;
  background: var(--gold);
  border-radius: 0 2px 2px 0;
}

/* Sidebar nav badge */
.nav-bottom-badge {
  margin-left: auto;
  font-size: 0.6rem;
  padding: 1px 6px;
  background: rgba(184,134,11,.25);
  color: var(--gold);
  border-radius: 999px;
  font-weight: 700;
}

/* Sidebar bottom items */
.nav-bottom-item {
  display: flex; align-items: center; gap: 9px;
  padding: 9px 12px;
  background: rgba(255,255,255,.06);
  border: 1px solid rgba(255,255,255,.08);
  border-radius: var(--r);
  font-size: 0.76rem;
  font-weight: 500;
  color: rgba(255,255,255,.7);
  margin-bottom: 5px;
  transition: background .13s, color .13s;
}
.nav-bottom-item:hover { background: rgba(255,255,255,.11); color: #fff; }

.nav-divider {
  border: 0;
  border-top: 1px solid rgba(255,255,255,.07);
  margin: 10px 0;
}

/* User chip */
.user-row {
  display: flex; align-items: center; gap: 10px;
  padding: 10px 2px 4px;
}
.user-av {
  width: 30px; height: 30px;
  background: var(--navy);
  border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.68rem;
  font-weight: 700;
  color: #fff;
  flex-shrink: 0;
  border: 2px solid rgba(255,255,255,.15);
}
.user-name  { font-size: 0.76rem; font-weight: 600; color: rgba(255,255,255,.9); line-height: 1.25; }
.user-email { font-size: 0.62rem; color: rgba(255,255,255,.4); line-height: 1.2; margin-top: 1px; }

/* Expanders on sidebar */
details > summary {
  background: rgba(255,255,255,.06) !important;
  color: rgba(255,255,255,.7) !important;
  border-radius: var(--r) !important;
  padding: 9px 12px !important;
  font-size: 0.79rem !important;
  font-weight: 500 !important;
  border: 1px solid rgba(255,255,255,.08) !important;
  list-style: none !important;
  transition: background .12s;
}
details > summary:hover { background: rgba(255,255,255,.1) !important; }
details[open] > summary {
  border-radius: var(--r) var(--r) 0 0 !important;
  background: rgba(255,255,255,.1) !important;
}
details > div {
  background: rgba(255,255,255,.04) !important;
  border: 1px solid rgba(255,255,255,.08) !important;
  border-top: none !important;
  border-radius: 0 0 var(--r) var(--r) !important;
  padding: 10px 12px !important;
}

/* ══════════════════════════════════════════════════════════════════════════
   TOPBAR — light surface with chip buttons
   ══════════════════════════════════════════════════════════════════════════ */
.toolbar-row {
  display: flex; align-items: center; gap: 6px;
  padding: 0 0 10px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--line);
  background: var(--surface);
  flex-wrap: wrap;
}
.tb-breadcrumb {
  display: flex; align-items: center; gap: 6px;
  font-size: 0.76rem; color: var(--ink3);
  margin-right: 14px; padding-right: 14px;
  border-right: 1px solid var(--line2);
  white-space: nowrap;
}
.tb-breadcrumb strong { color: var(--ink); font-weight: 600; }
.tpill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 6px 12px;
  border: 1px solid var(--line2);
  border-radius: 999px;
  background: var(--surface);
  color: var(--ink2);
  font-size: 0.76rem;
  font-weight: 500;
  white-space: nowrap;
  transition: all .13s;
}
.tpill:hover { background: var(--hover); border-color: var(--line2); color: var(--ink); }
.tpill.active {
  background: var(--navy);
  color: #fff;
  border-color: var(--navy);
}
.tpill.gold {
  background: #fef3c7;
  color: #92400e;
  border-color: #fcd34d;
}
.tpill.emerald {
  background: #f0fdf4;
  color: #15803d;
  border-color: #bbf7d0;
}
.tpill.blue {
  background: #eff6ff;
  color: #1d4ed8;
  border-color: #bfdbfe;
}
.tstatus {
  margin-left: auto;
  display: inline-flex; align-items: center; gap: 7px;
  padding: 5px 11px;
  background: var(--surface);
  border: 1px solid var(--line2);
  border-radius: 999px;
  font-size: 0.7rem;
  color: var(--ink3);
  font-weight: 500;
}
.tstatus-dot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: var(--ink3);
}
.tstatus.on .tstatus-dot {
  background: var(--accent-green);
  box-shadow: 0 0 0 3px rgba(22,163,74,.18);
}

/* ══════════════════════════════════════════════════════════════════════════
   INPUTS — white surface with navy focus
   ══════════════════════════════════════════════════════════════════════════ */
.stTextArea > div > div > textarea {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 2px solid var(--navy) !important;
  border-radius: var(--r2) !important;
  font-size: 0.9rem !important;
  font-family: var(--font-sans) !important;
  line-height: 1.65 !important;
  padding: 14px 16px !important;
  box-shadow: var(--sh-lg);
  transition: border-color .15s, box-shadow .15s;
}
.stTextArea > div > div > textarea:focus {
  border-color: var(--navy) !important;
  box-shadow: var(--sh-lg) !important;
}
.stTextArea > div > div > textarea::placeholder { color: var(--ink3) !important; }
.stTextArea label { display: none !important; }

.stTextInput > div > div > input {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1.5px solid var(--line2) !important;
  border-radius: var(--r) !important;
  font-size: 0.83rem !important;
  padding: 7px 12px !important;
  transition: border-color .15s;
}
.stTextInput > div > div > input:focus {
  border-color: var(--navy) !important;
}
.stTextInput > div > div > input::placeholder { color: var(--ink3) !important; }
.stTextInput label { display: none !important; }

.stSelectbox > div > div {
  background: var(--surface) !important;
  border-color: var(--line2) !important;
  color: var(--ink) !important;
  border-radius: var(--r) !important;
}
.stSelectbox label { color: var(--ink3) !important; font-size: 0.78rem !important; font-weight: 500 !important; }

/* ══════════════════════════════════════════════════════════════════════════
   BUTTONS — light theme with navy hover
   ══════════════════════════════════════════════════════════════════════════ */
div[data-testid="stButton"] > button {
  background: var(--surface) !important;
  color: var(--ink2) !important;
  border: 1px solid var(--line2) !important;
  border-radius: var(--r) !important;
  padding: 7px 12px !important;
  font-size: 0.79rem !important;
  font-weight: 500 !important;
  width: 100% !important;
  transition: all .13s !important;
  margin-top: 4px !important;
  box-shadow: none !important;
  white-space: nowrap !important;
}
div[data-testid="stButton"] > button:hover {
  background: var(--hover) !important;
  color: var(--navy) !important;
  border-color: var(--navy) !important;
  transform: translateY(-1px);
  box-shadow: var(--sh) !important;
}
div[data-testid="stButton"] > button:active {
  transform: translateY(0);
}
div[data-testid="stButton"] > button:disabled {
  opacity: 0.4 !important;
  cursor: not-allowed !important;
  transform: none !important;
}

/* ══════════════════════════════════════════════════════════════════════════
   RESULT CARDS — light surface with navy accents
   ══════════════════════════════════════════════════════════════════════════ */
.cnt {
  font-size: 0.76rem;
  color: var(--ink3);
  margin: 8px 2px 10px;
  letter-spacing: 0.01em;
}
.cnt b { color: var(--ink); font-weight: 600; }

.rcard {
  background: var(--surface);
  border-bottom: 1px solid var(--line3);
  padding: 14px 16px;
  margin-bottom: 0;
  transition: background .1s;
  position: relative;
  cursor: pointer;
  display: grid;
  grid-template-columns: auto 1fr auto;
  gap: 0;
}
.rcard:hover {
  background: var(--hover);
}
.rcard.sel {
  background: var(--sel);
  box-shadow: inset 3px 0 0 var(--navy);
}
.rcard-title {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--ink);
  line-height: 1.35;
  margin-bottom: 5px;
  text-wrap: pretty;
}
.rcard-title mark {
  background: rgba(184,134,11,.2);
  color: var(--ink);
  padding: 1px 3px;
  border-radius: 2px;
}
.rcard-meta {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  font-size: 0.69rem;
  color: var(--ink3);
  margin-bottom: 5px;
  font-variant-numeric: tabular-nums;
}
.rcard-meta-sep { color: var(--ink3); opacity: 0.5; }
.rcard-konu {
  font-size: 0.76rem;
  color: var(--ink2);
  line-height: 1.5;
  margin-top: 5px;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  text-wrap: pretty;
}
.rcard-konu mark {
  background: rgba(184,134,11,.2);
  color: var(--ink);
  padding: 1px 3px;
  border-radius: 2px;
}

/* Badge pills for result types */
.ritem-badge {
  font-size: 0.62rem;
  font-weight: 700;
  padding: 1px 7px;
  border-radius: 2px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  border: 1px solid;
}
.badge-ozelge  { background: #eef4fb; color: #1e4b87; border-color: #c8d8ed; }
.badge-danistay { background: #f0e9f7; color: #5a2d8a; border-color: #d8c8e8; }
.badge-mevzuat  { background: #e8f4ec; color: #1d6f3a; border-color: #c4dfcc; }
.badge-akademik { background: #fbecde; color: #8a4318; border-color: #e8d2b4; }

/* Result tags */
.ritem-tags { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 7px; }
.ritem-tag {
  font-size: 0.66rem;
  padding: 1px 6px;
  background: var(--line3);
  color: var(--ink2);
  border-radius: 2px;
}

.rank-dot {
  display: inline-flex; align-items: center; justify-content: center;
  color: var(--ink3);
  min-width: 20px; height: 20px;
  font-size: 0.62rem;
  font-weight: 700;
  font-family: var(--font-mono);
  flex-shrink: 0;
  font-variant-numeric: tabular-nums;
}
.score-pill {
  background: var(--line3);
  color: var(--ink3);
  font-size: 0.6rem;
  font-weight: 600;
  font-family: var(--font-mono);
  padding: 2px 5px;
  border-radius: 2px;
}

/* ══════════════════════════════════════════════════════════════════════════
   DETAIL PANEL — white surface with serif typography
   ══════════════════════════════════════════════════════════════════════════ */
.det-header {
  border-bottom: 1px solid var(--line);
  padding-bottom: 16px;
  margin-bottom: 14px;
}
.det-badge {
  display: inline-block;
  font-size: 0.62rem;
  font-weight: 700;
  padding: 1px 7px;
  border-radius: 2px;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  border: 1px solid;
}
.det-title {
  font-family: var(--font-serif);
  font-size: 1.35rem;
  font-weight: 700;
  color: var(--ink);
  margin: 12px 0 10px;
  line-height: 1.25;
  letter-spacing: -0.01em;
  text-wrap: pretty;
}
.det-meta {
  display: flex; gap: 14px; flex-wrap: wrap;
  font-size: 0.72rem;
  color: var(--ink3);
  font-variant-numeric: tabular-nums;
}
.det-meta span { display: inline-flex; align-items: center; gap: 4px; }

.konu-box {
  background: var(--surface2);
  border-left: 3px solid var(--gold);
  border-radius: 0 var(--r) var(--r) 0;
  padding: 10px 12px;
  margin: 10px 0 16px;
  font-size: 0.84rem;
  color: var(--ink2);
  line-height: 1.6;
  text-wrap: pretty;
}
.konu-box b { color: var(--navy); font-weight: 600; }

/* Mevzuat pills */
.dp-mev {
  padding: 10px 12px;
  margin-bottom: 20px;
  background: var(--surface2);
  border-left: 3px solid var(--gold);
  border-radius: 0 var(--r) var(--r) 0;
}
.dp-mev-lbl {
  font-size: 0.6rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-weight: 700;
  color: var(--ink3);
  margin-bottom: 5px;
}
.mev-pill {
  display: inline-flex; align-items: center; gap: 4px;
  font-family: var(--font-mono);
  font-size: 0.66rem;
  padding: 2px 8px;
  border-radius: 2px;
  background: var(--surface);
  border: 1px solid var(--line2);
  color: var(--navy);
  text-decoration: none;
  margin-right: 5px;
  margin-bottom: 4px;
}
.mev-pill:hover { background: var(--sel); border-color: var(--navy); }

.body-container {
  background: var(--surface);
  border-radius: var(--r2);
  padding: 24px 26px 48px;
}
.body-text {
  color: var(--ink) !important;
  font-size: 0.88rem;
  line-height: 1.65;
  white-space: pre-wrap;
  font-family: var(--font-serif);
  text-wrap: pretty;
}
.body-text mark {
  background: rgba(184,134,11,.2);
  color: var(--ink);
  padding: 1px 3px;
  border-radius: 2px;
  font-weight: 500;
}

/* Section cards */
.section-card {
  margin-bottom: 22px;
}
.section-card h3, .section-header {
  font-family: var(--font-serif);
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--navy);
  margin-bottom: 8px;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--line3);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.section-talep   .section-header { color: var(--accent-blue); }
.section-mevzuat .section-header { color: var(--gold); }
.section-sonuc   .section-header { color: var(--accent-green); }
.section-body {
  font-family: var(--font-serif);
  font-size: 0.88rem;
  line-height: 1.65;
  color: var(--ink);
  white-space: pre-wrap;
  text-wrap: pretty;
}
.section-body mark {
  background: rgba(184,134,11,.2);
  color: var(--ink);
  padding: 1px 3px;
  border-radius: 2px;
}

/* AI Summary strip */
.ai-summary-box {
  border-top: 1px solid var(--line);
  background: var(--surface2);
  border-radius: 0;
  padding: 0;
  margin-bottom: 0;
  position: relative;
  overflow: hidden;
}
.ai-summary-head {
  display: flex; align-items: center; gap: 6px;
  padding: 10px 14px 8px;
  border-bottom: 1px solid var(--line3);
}
.ai-summary-header {
  display: flex; align-items: center; gap: 6px;
  font-size: 0.79rem;
  font-weight: 600;
  color: var(--navy);
  font-family: var(--font-serif);
}
.ai-engine-badge {
  font-size: 0.6rem;
  padding: 1px 6px;
  border-radius: 999px;
  font-weight: 700;
  letter-spacing: 0.04em;
}
.ai-ollama { background: #dcfce7; color: #15803d; }
.ai-cloud  { background: #eff6ff; color: #1d4ed8; }
.ai-row {
  font-size: 0.87rem;
  line-height: 1.7;
  color: var(--ink-2);
  margin-bottom: 8px;
  font-family: var(--font-serif);
}
.ai-row b {
  color: var(--navy);
  font-weight: 600;
  font-family: var(--font-sans);
  font-size: 0.78rem;
  letter-spacing: 0.02em;
  display: inline-block;
  margin-right: 4px;
}

/* AI loading animation */
.ai-strip-loading {
  display: flex; align-items: center; gap: 8px;
  color: var(--ink3); font-size: 0.79rem;
  padding: 12px 14px;
}
.ai-dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--navy);
  animation: ai-pulse 1.2s ease-in-out infinite;
}
.ai-dot:nth-child(2) { animation-delay: .2s; }
.ai-dot:nth-child(3) { animation-delay: .4s; }
@keyframes ai-pulse { 0%,80%,100% { opacity: .25; } 40% { opacity: 1; } }

/* Empty state */
.empty-state {
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  height: 60vh;
  color: var(--ink3);
  text-align: center;
  padding: 40px 24px 80px;
}
.empty-state-icon {
  width: 72px; height: 72px;
  border-radius: 50%;
  background: var(--surface);
  border: 1px solid var(--line);
  display: flex; align-items: center; justify-content: center;
  font-size: 1.8rem;
  opacity: 0.5;
  margin-bottom: 18px;
}
.empty-state-title {
  font-family: var(--font-serif);
  font-size: 1.15rem;
  font-weight: 600;
  color: var(--ink2);
  margin-bottom: 10px;
}
.empty-state-body {
  font-size: 0.82rem;
  line-height: 1.8;
  color: var(--ink3);
  max-width: 300px;
}

/* Home hero eyebrow */
.home-eyebrow {
  font-size: 0.66rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.1em;
  color: var(--navy); margin-bottom: 12px;
  display: flex; align-items: center; justify-content: center; gap: 6px;
}
.home-eyebrow::before, .home-eyebrow::after {
  content: ""; flex: 1; max-width: 40px; height: 1px; background: var(--line2);
}
.home-title-big {
  font-family: var(--font-serif);
  font-size: 2rem; font-weight: 700;
  color: var(--ink); line-height: 1.2;
  letter-spacing: -0.02em; margin-bottom: 8px;
}
.home-title-big em { color: var(--navy); font-style: normal; }

/* Category cards */
.cat-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--r);
  padding: 16px 14px;
  text-align: left;
  cursor: pointer;
  transition: border-color .13s, transform .13s, box-shadow .13s;
}
.cat-card:hover {
  border-color: var(--navy);
  transform: translateY(-2px);
  box-shadow: var(--sh);
}
.cat-card-label { font-size: 0.76rem; font-weight: 600; color: var(--ink); line-height: 1.3; }
.cat-card-count { font-size: 0.66rem; color: var(--ink3); margin-top: 2px; }

/* Search hint pills */
.search-hint-pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px;
  background: var(--surface);
  border: 1px solid var(--line2);
  border-radius: 999px;
  color: var(--ink2);
  font-size: 0.72rem;
  cursor: pointer;
  transition: border-color .13s, color .13s;
  text-decoration: none;
}
.search-hint-pill:hover { border-color: var(--navy); color: var(--navy); }

/* Saved / similar cards */
.saved-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--r);
  padding: 12px 15px;
  margin-bottom: 10px;
  transition: border-color .15s, background .15s;
}
.saved-card:hover {
  border-color: var(--navy);
  background: var(--hover);
}
.saved-title {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--ink);
  line-height: 1.4;
  text-wrap: pretty;
}
.saved-meta {
  font-size: 0.71rem;
  color: var(--ink3);
  margin-top: 4px;
  font-variant-numeric: tabular-nums;
}

/* ══════════════════════════════════════════════════════════════════════════
   TABS — light theme with navy active tab
   ══════════════════════════════════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  border-bottom: 1px solid var(--line) !important;
  background: transparent !important;
  padding: 0 !important;
}
.stTabs [data-baseweb="tab"] {
  font-size: 0.79rem !important;
  font-weight: 500 !important;
  color: var(--ink3) !important;
  padding: 9px 14px !important;
  border-radius: var(--r) var(--r) 0 0 !important;
  border: 1px solid transparent !important;
  border-bottom: none !important;
  background: transparent !important;
  transition: color .12s, background .12s !important;
  margin-bottom: -1px !important;
}
.stTabs [data-baseweb="tab"]:hover {
  color: var(--ink) !important;
  background: var(--hover) !important;
}
.stTabs [aria-selected="true"] {
  color: var(--navy) !important;
  font-weight: 600 !important;
  background: var(--surface) !important;
  border-color: var(--line) !important;
  border-bottom: 1px solid var(--surface) !important;
}
[data-testid="stTabPanel"] {
  background: transparent !important;
  padding-top: 16px !important;
}

/* ══════════════════════════════════════════════════════════════════════════
   MISC — light theme
   ══════════════════════════════════════════════════════════════════════════ */
.stSlider > div { color: var(--ink2) !important; }
.stSlider [data-baseweb="slider"] > div > div { background: var(--navy) !important; }
.stSlider [role="slider"] {
  background: var(--navy) !important;
  border: 2px solid var(--surface) !important;
  box-shadow: 0 0 0 1px var(--navy) !important;
}

hr { border-color: var(--line) !important; }

.stAlert {
  background: var(--surface) !important;
  border-color: var(--line) !important;
  border-radius: var(--r) !important;
  color: var(--ink2) !important;
}
.stAlert[data-baseweb="notification"] [data-testid="stMarkdownContainer"] {
  color: var(--ink2) !important;
}

.stProgress > div > div {
  background: linear-gradient(90deg, var(--navy), var(--navy2)) !important;
  border-radius: 999px !important;
}
.stProgress > div { background: var(--surface) !important; border-radius: 999px !important; }

.stSpinner > div { border-top-color: var(--navy) !important; }

/* Dataframe */
.stDataFrame { background: var(--surface) !important; border-radius: var(--r) !important; }
.stDataFrame [data-testid="stTable"] { background: var(--surface) !important; }

/* Bar chart */
[data-testid="stBarChart"] { background: transparent !important; }

/* Tag chips (kategori) */
.cat-chip {
  display: inline-flex; align-items: center; gap: 4px;
  background: var(--sel);
  color: var(--navy);
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 600;
  margin-right: 4px;
  border: 1px solid rgba(11,37,69,.15);
}

/* AI badge on result card */
.ai-badge {
  display: inline-block;
  font-size: 0.6rem;
  background: #eff6ff;
  color: #1d4ed8;
  padding: 2px 7px;
  border-radius: 999px;
  margin-left: 4px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  border: 1px solid #bfdbfe;
}

/* ══════════════════════════════════════════════════════════════════════════
   SIDEBAR BUTTONS — navy style
   ══════════════════════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] div[data-testid="stButton"] > button {
  background: rgba(255,255,255,.06) !important;
  color: rgba(255,255,255,.7) !important;
  border: 1px solid rgba(255,255,255,.08) !important;
}
[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
  background: rgba(255,255,255,.13) !important;
  color: #fff !important;
  border-color: rgba(255,255,255,.2) !important;
}

/* Responsive media queries */
@media (max-width: 768px) {
  .toolbar-row {
    flex-wrap: wrap;
    gap: 5px;
  }
  .tpill {
    font-size: 0.68rem;
    padding: 5px 8px;
  }
  .tstatus {
    font-size: 0.65rem;
  }
}

</style>""", unsafe_allow_html=True)


# ── Pinecone Helper Functions ─────────────────────────────────────────────────

@st.cache_resource(show_spinner="Embedding modeli yükleniyor…")
def load_embedding_model():
    return SentenceTransformer('intfloat/multilingual-e5-large')

@st.cache_resource(show_spinner="Pinecone'a bağlanıyor…")
def init_pinecone():
    if not USE_PINECONE:
        return None
    try:
        _proxy_keys = ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]
        _saved = {k: os.environ.pop(k) for k in _proxy_keys if k in os.environ}
        try:
            pc    = Pinecone(api_key=PINECONE_API_KEY)
            index = pc.Index(host=PINECONE_HOST) if PINECONE_HOST else pc.Index(PINECONE_INDEX_NAME)
        finally:
            os.environ.update(_saved)
        return index
    except Exception as e:
        st.warning(f"⚠️ Pinecone bağlantısı başarısız: {e}")
        return None

def embed_text(text: str, model) -> list:
    try:
        return model.encode(text, convert_to_tensor=False).tolist()
    except Exception as e:
        st.warning(f"Embedding hatası: {e}")
        return None

def search_pinecone(query: str, pinecone_index, model, top_k: int = TOP_N_DEFAULT) -> list:
    if not pinecone_index:
        return []
    try:
        query_vector = embed_text(query, model)
        if not query_vector:
            return []
        results = pinecone_index.query(vector=query_vector, top_k=top_k * 4, include_metadata=True)
        seen, out = set(), []
        for match in results.get("matches", []):
            df_idx = int(match["metadata"].get("df_idx", -1))
            if df_idx < 0 or df_idx in seen:
                continue
            seen.add(df_idx)
            out.append({"df_idx": df_idx, "score": match["score"], "source": "pinecone"})
            if len(out) >= top_k:
                break
        return out
    except Exception as e:
        st.warning(f"Pinecone arama hatası: {e}")
        return []

def find_similar_docs(row: pd.Series, pinecone_index, model, exclude_idx: int, top_k: int = 6) -> list:
    if not pinecone_index or not model:
        return []
    try:
        text = " ".join(filter(None, [
            str(row.get("baslik", "") or ""),
            str(row.get("konu",   "") or ""),
            str(row.get("icerik_metin", "") or "")[:500],
        ]))
        if not text.strip():
            return []
        vec = embed_text(text, model)
        if not vec:
            return []
        results = pinecone_index.query(vector=vec, top_k=top_k * 4, include_metadata=True)
        seen, out = {exclude_idx}, []
        for match in results.get("matches", []):
            idx = int(match["metadata"].get("df_idx", -1))
            if idx < 0 or idx in seen:
                continue
            seen.add(idx)
            out.append({"df_idx": idx, "score": match["score"]})
            if len(out) >= top_k:
                break
        return out
    except Exception:
        return []

def find_similar_bm25(row: pd.Series, bm25_index, df_data: pd.DataFrame, exclude_idx: int, top_k: int = 6) -> list:
    query = " ".join(filter(None, [str(row.get("baslik", "") or ""), str(row.get("konu", "") or "")]))
    if not query.strip():
        return []
    scores = bm25_index.get_scores(tokenize(query))
    scores[exclude_idx] = 0
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    out = []
    for idx in top_idx:
        if scores[idx] <= 0 or idx == exclude_idx:
            continue
        out.append({"df_idx": idx, "score": round(float(scores[idx]), 1)})
        if len(out) >= top_k:
            break
    return out

def upload_to_pinecone(df: pd.DataFrame, model, pinecone_index):
    if not pinecone_index:
        return
    st.info("📤 Veri Pinecone'a yükleniyor…")
    vectors_to_upsert = []
    for idx, row in df.iterrows():
        text = " ".join(p for p in [
            str(row.get("baslik","") or "").strip(),
            str(row.get("konu","")   or "").strip(),
            str(row.get("icerik_metin","") or "").strip(),
        ] if p)[:2000]
        embedding = embed_text(text, model)
        if embedding:
            vectors_to_upsert.append({
                "id": f"doc_{idx}",
                "values": embedding,
                "metadata": {"df_idx": idx, "ozelge_no": str(row.get("ozelge_no","")), "baslik": str(row.get("baslik",""))[:200]}
            })
        if len(vectors_to_upsert) >= 100:
            pinecone_index.upsert(vectors=vectors_to_upsert)
            vectors_to_upsert = []
    if vectors_to_upsert:
        pinecone_index.upsert(vectors=vectors_to_upsert)
    st.success("✅ Veri Pinecone'a yüklendi!")


# ── Veri Yardımcıları ─────────────────────────────────────────────────────────

def load_notes() -> dict:
    try:
        if os.path.exists(NOTES_FILE):
            with open(NOTES_FILE, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def save_notes_file(notes: dict):
    try:
        with open(NOTES_FILE, "w", encoding="utf-8") as f:
            json.dump(notes, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"Not kaydedilemedi: {e}")

def load_saved() -> list:
    try:
        if os.path.exists(SAVED_FILE):
            with open(SAVED_FILE, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return []

def save_saved_file(saved: list):
    try:
        with open(SAVED_FILE, "w", encoding="utf-8") as f:
            json.dump(saved, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"Kayıt dosyası güncellenemedi: {e}")

def _safe_filename(name: str) -> str:
    bad = set(r'\/:*?"<>|') | set(range(32))
    result = "".join("_" if (ord(c) in bad or c in bad) else c for c in name)
    return result.strip("_ ") or "unnamed"

def get_full_text(row: pd.Series) -> str:
    try:
        name = str(row.get("ozelge_no", "")).strip()
        if not name or name == "nan":
            name = str(int(row["id"]))
        dirs = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*_txt")))
        if dirs:
            path = os.path.join(dirs[-1], _safe_filename(name) + ".txt")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    content = fh.read()
                lines = content.split("\n")
                for i, ln in enumerate(lines):
                    if "─" in ln:
                        return "\n".join(lines[i + 2:]).strip()
                return content.strip()
    except Exception:
        pass
    return str(row.get("icerik_metin", ""))

def parse_sections(text: str) -> dict:
    if not text:
        return {"talep": "", "mevzuat": "", "sonuc": "", "diger": ""}
    lines = [ln.rstrip() for ln in text.split("\n")]
    talep_start = None
    sonuc_start = None
    for i, ln in enumerate(lines):
        low = ln.lower()
        if talep_start is None and ("ilgide kayıtlı" in low or "özelge talep formu" in low
                                     or low.startswith("ilgi:") or "tarafımıza" in low and "başvuru" in low):
            talep_start = i
        if sonuc_start is None and (low.startswith("buna göre") or low.startswith("bu hüküm")
                                     or low.startswith("yukarıda yer alan")
                                     or low.startswith("bu açıklamalar") or "sonuç olarak" in low):
            sonuc_start = i
    sections = {"talep": "", "mevzuat": "", "sonuc": "", "diger": ""}
    if talep_start is None:
        sections["diger"] = text.strip()
        return sections
    if sonuc_start is None or sonuc_start <= talep_start:
        sections["talep"]   = "\n".join(lines[talep_start:talep_start + 1]).strip()
        sections["mevzuat"] = "\n".join(lines[talep_start + 1:]).strip()
    else:
        talep_end = talep_start + 1
        while talep_end < len(lines) and talep_end < sonuc_start:
            if not lines[talep_end].strip():
                break
            talep_end += 1
            if talep_end - talep_start >= 3:
                break
        sections["talep"]   = "\n".join(lines[talep_start:talep_end]).strip()
        sections["mevzuat"] = "\n".join(lines[talep_end:sonuc_start]).strip()
        sections["sonuc"]   = "\n".join(lines[sonuc_start:]).strip()
    if sections["sonuc"]:
        cleaned = []
        for ln in sections["sonuc"].split("\n"):
            if ln.strip().startswith("(") and len(ln.strip()) < 6:
                break
            if "bu özelge" in ln.lower() and "dayanılarak" in ln.lower():
                break
            cleaned.append(ln)
        sections["sonuc"] = "\n".join(cleaned).strip()
    return sections

def highlight_query(text: str, query: str) -> str:
    escaped = html_lib.escape(text)
    if not query:
        return escaped
    tokens = [t for t in re.split(r"\s+", query.strip()) if len(t) >= 3]
    if not tokens:
        return escaped
    pattern = "|".join(re.escape(t) for t in tokens)
    try:
        return re.sub(f"({pattern})", r"<mark>\1</mark>", escaped, flags=re.IGNORECASE)
    except re.error:
        return escaped

def ai_rewrite_query(query: str) -> str:
    import anthropic
    client = anthropic.Anthropic()
    sys_prompt = (
        "Sen Türk vergi hukuku özelge veritabanında BM25 + semantik arama yapan bir asistansın. "
        "Kullanıcının doğal dildeki sorgusunu, GİB özelgelerinde geçecek hukuki terim, "
        "kanun adı ve anahtar kelimelerle yeniden yaz. Sadece yeniden yazılmış sorguyu döndür — "
        "açıklama, başlık, tırnak veya etiket EKLEME. En fazla 15 kelime."
    )
    msg = client.messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-haiku-4-5"),
        max_tokens=120,
        system=sys_prompt,
        messages=[{"role": "user", "content": query}],
    )
    text = next((b.text for b in msg.content if b.type == "text"), "").strip()
    text = text.strip('"\'')
    for prefix in ["Yeniden yazılmış:", "Sorgu:", "Arama:"]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    return text or query

AI_CACHE_FILE = os.path.join(OUTPUT_DIR, "ai_summaries.json")

def load_ai_cache() -> dict:
    try:
        if os.path.exists(AI_CACHE_FILE):
            with open(AI_CACHE_FILE, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def save_ai_cache(cache: dict):
    try:
        with open(AI_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"AI özet cache'i yazılamadı: {e}")

def _smart_truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    for sep in [". ", "? ", "! ", "; "]:
        idx = cut.rfind(sep)
        if idx > max_len * 0.55:
            return cut[:idx + 1].strip()
    for sep in [".", "?", "!"]:
        idx = cut.rfind(sep)
        if idx > max_len * 0.55:
            return cut[:idx + 1].strip()
    last_space = cut.rfind(" ")
    if last_space > max_len * 0.6:
        return cut[:last_space].strip() + "…"
    return cut.strip() + "…"

def _norm(s: str) -> str:
    return re.sub(r"[^\w\s]", " ", s.lower()).strip()

def card_summary(row: pd.Series, max_len: int = 260) -> str:
    konu   = str(row.get("konu",        "") or "").strip()
    metin  = str(row.get("icerik_metin","") or "").strip()
    baslik = str(row.get("baslik",      "") or "").strip()
    norm_baslik = _norm(baslik)
    norm_konu   = _norm(konu)
    konu_same_as_baslik = (
        norm_konu == norm_baslik
        or (norm_konu and norm_konu in norm_baslik)
        or (norm_baslik and norm_baslik in norm_konu)
    )
    if konu and len(konu) >= 40 and not konu_same_as_baslik:
        return _smart_truncate(konu, max_len)
    if metin:
        skip_prefixes = ("t.c.", "gelir", "sayı", "konu", "tarih", "no", "ilgi",
                         "vergi dairesi", "mükellef hizmetleri", "büro müdür")
        norm_b = norm_baslik
        for ln in metin.split("\n"):
            s = ln.strip()
            if len(s) < 80:
                continue
            sl = s.lower()
            if any(sl.startswith(p) for p in skip_prefixes):
                continue
            if norm_b and _norm(s)[:80] == norm_b[:80]:
                continue
            return _smart_truncate(s, max_len)
    if konu and not konu_same_as_baslik:
        return _smart_truncate(konu, max_len)
    return ""

def ai_card_summary(row: pd.Series, ai_cache: dict, max_len: int = 240) -> str:
    oid    = str(int(row["id"]))
    cached = ai_cache.get(oid, {})
    olay   = cached.get("ozet_olay", "").strip()
    if olay:
        return _smart_truncate(olay, max_len)
    return card_summary(row, max_len=max_len)

@st.cache_resource(show_spinner="BM25 indeksi yükleniyor…")
def load_index() -> BM25Okapi:
    if not os.path.exists(INDEX_FILE):
        st.error(f"İndeks bulunamadı: `{INDEX_FILE}` — Önce `python search_ozelge.py --rebuild` çalıştırın.")
        st.stop()
    try:
        with open(INDEX_FILE, "rb") as fh:
            return pickle.load(fh)
    except Exception as e:
        st.error(f"İndeks yüklenemedi: {e}")
        st.stop()

@st.cache_data(show_spinner="Veri yükleniyor…")
def load_df() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_tam_*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_*.csv")))
    if not files:
        st.error("CSV bulunamadı. Önce `python scraper.py` çalıştırın.")
        st.stop()
    try:
        return pd.read_csv(files[-1], encoding="utf-8-sig").fillna("")
    except Exception as e:
        st.error(f"CSV okunamadı: {e}")
        st.stop()

@st.cache_resource(show_spinner="Kategori modeli hazırlanıyor…")
def load_or_train_cat_model():
    if not ML_AVAILABLE:
        return None
    model = ml_ranker.load_category_model()
    if model is None:
        try:
            model = ml_ranker.train_category_model(load_df())
        except Exception:
            pass
    return model

@st.cache_resource(show_spinner=False)
def load_ltr_bundle():
    if not ML_AVAILABLE:
        return None
    return ml_ranker.load_ltr()

def tokenize(text: str) -> list:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()

def do_search(bm25: BM25Okapi, df: pd.DataFrame, query: str, n: int = TOP_N_DEFAULT,
              pinecone_index=None, model=None) -> list:
    use_rrf = bool(pinecone_index and model)
    pool    = n * 3
    bm25_rank_of  = {}
    bm25_score_of = {}
    result_map    = {}
    try:
        scores  = bm25.get_scores(tokenize(query))
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:pool]
        for bm25_rank, idx in enumerate(top_idx, 1):
            s = scores[idx]
            if s == 0:
                break
            row = df.iloc[idx]
            bm25_rank_of[idx]  = bm25_rank
            bm25_score_of[idx] = s
            result_map[idx] = {
                "df_idx": idx, "source": "bm25",
                "id":        row["id"],
                "ozelge_no": str(row.get("ozelge_no", "") or ""),
                "tarih":     str(row.get("tarih",     "") or "")[:10],
                "baslik":    str(row.get("baslik",    "") or ""),
                "konu":      str(row.get("konu",      "") or ""),
                "kanun_adi": str(row.get("kanun_adi", "") or ""),
                "summary":   card_summary(row),
            }
    except Exception as e:
        st.warning(f"BM25 arama hatası: {e}")

    pine_rank_of = {}
    if use_rrf:
        try:
            pine_matches = search_pinecone(query, pinecone_index, model, top_k=pool)
            for pine_rank, match in enumerate(pine_matches, 1):
                idx = match["df_idx"]
                if 0 <= idx < len(df):
                    pine_rank_of[idx] = pine_rank
                    if idx not in result_map:
                        row = df.iloc[idx]
                        result_map[idx] = {
                            "df_idx": idx, "source": "pinecone",
                            "id":        row["id"],
                            "ozelge_no": str(row.get("ozelge_no", "") or ""),
                            "tarih":     str(row.get("tarih",     "") or "")[:10],
                            "baslik":    str(row.get("baslik",    "") or ""),
                            "konu":      str(row.get("konu",      "") or ""),
                            "kanun_adi": str(row.get("kanun_adi", "") or ""),
                            "summary":   card_summary(row),
                        }
                    else:
                        result_map[idx]["source"] = "hybrid"
        except Exception as e:
            st.warning(f"Pinecone arama hatası: {e}")

    if use_rrf:
        all_idx = set(bm25_rank_of) | set(pine_rank_of)
        def _rrf(idx: int) -> float:
            score = 0.0
            if idx in bm25_rank_of: score += 1.0 / (RRF_K + bm25_rank_of[idx])
            if idx in pine_rank_of: score += 1.0 / (RRF_K + pine_rank_of[idx])
            return score
        ranked = sorted(all_idx, key=_rrf, reverse=True)[:n]
        out = []
        for rank, idx in enumerate(ranked, 1):
            r = result_map[idx].copy()
            r["rank"]  = rank
            r["score"] = round(_rrf(idx) * 10000, 1)
            out.append(r)
    else:
        ranked = sorted(bm25_rank_of, key=lambda i: bm25_score_of[i], reverse=True)[:n]
        out = []
        for rank, idx in enumerate(ranked, 1):
            r = result_map[idx].copy()
            r["rank"]  = rank
            r["score"] = round(bm25_score_of[idx], 1)
            out.append(r)
    return out


# ── Session State ─────────────────────────────────────────────────────────────
for k, v in [
    ("results",  []),
    ("selected", None),
    ("query",    ""),
    ("notes",    load_notes()),
    ("saved",    load_saved()),
    ("ai_cache", load_ai_cache()),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Yükle ─────────────────────────────────────────────────────────────────────
bm25 = load_index()
df   = load_df()

pinecone_index  = None
embedding_model = None
if USE_PINECONE:
    pinecone_index  = init_pinecone()
    embedding_model = load_embedding_model()

cat_model  = load_or_train_cat_model()
ltr_bundle = load_ltr_bundle()
ltr_model  = ltr_bundle["model"] if ltr_bundle else None
has_ai_key = bool(os.getenv("ANTHROPIC_API_KEY"))
search_type = "BM25 + Pinecone" if USE_PINECONE else "BM25"


# ══════════════════════════════════════════════════════════════════════════════
# SİDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    saved_count = len(st.session_state.saved)

    st.markdown(f"""
    <div class="logo-section">
      <div class="logo-row">
        <div class="logo-icon">⚖️</div>
        <div>
          <div class="logo-text">GENÇ <em>ÖZELGE</em></div>
          <div class="logo-tagline">Hukuki Arama Motoru</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Derin Araştırma Section ────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom:14px">
      <div style="font-size:0.7rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:var(--ink-4);padding:0 0 8px 11px;margin-bottom:6px">Derin Araştırma</div>
    </div>
    """, unsafe_allow_html=True)

    derinc1, derinc2 = st.columns(2, gap="small")
    with derinc1:
        if st.button("🎯 Çok Boyutlu", key="btn_derin_cok", use_container_width=True):
            st.session_state.derinMode = "cok" if st.session_state.derinMode != "cok" else None
            st.rerun()

    with derinc2:
        if st.button("📅 Kronolojik", key="btn_derin_kron", use_container_width=True):
            st.session_state.derinMode = "kron" if st.session_state.derinMode != "kron" else None
            st.rerun()

    st.markdown("""<hr class="nav-divider">""", unsafe_allow_html=True)

    # ── Navigation Categories ──────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom:8px">
      <div style="font-size:0.7rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:var(--ink-4);padding:0 0 8px 11px">Kaynaklar</div>
    </div>
    """, unsafe_allow_html=True)

    nav_items = [
        ("ozelge", "📋 İçtihat / Özelge"),
        ("danistay", "⚖️ Danıştay VDDK"),
        ("mevzuat", "📚 Mevzuat"),
        ("akademik", "🎓 Akademik"),
    ]

    for nav_key, nav_label in nav_items:
        is_active = st.session_state.activeNav == nav_key
        if st.button(nav_label, key=f"btn_nav_{nav_key}", use_container_width=True):
            st.session_state.activeNav = nav_key
            st.rerun()

    st.markdown("""<hr class="nav-divider">""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="nav-bottom-item">🔖 Kaydedilenler
      <span class="nav-bottom-badge">{saved_count}</span>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📊 İstatistikler", expanded=False):
        try:
            year_counts = (
                df["tarih"].str[:4].replace("", pd.NA).dropna()
                .astype(str).loc[lambda s: s.str.match(r"^\d{4}$")]
                .value_counts().sort_index()
            )
            if not year_counts.empty:
                st.bar_chart(year_counts, height=140)
        except Exception:
            st.caption("Yıl verisi işlenemedi.")
        try:
            kanun_counts = (
                df["kanun_adi"].dropna()
                .loc[lambda s: s.str.strip().ne("")]
                .value_counts().head(10)
            )
            if not kanun_counts.empty:
                st.bar_chart(kanun_counts, height=180)
        except Exception:
            st.caption("Kanun istatistiği işlenemedi.")
        st.caption(f"Toplam: {len(df):,} özelge")

    if ML_AVAILABLE:
        with st.expander("🤖 ML Araçları", expanded=False):
            if cat_model:
                n_classes = len(cat_model.classes_) if hasattr(cat_model, "classes_") else "?"
                st.success(f"✅ Kategori modeli aktif ({n_classes} sınıf)")
            else:
                st.warning("⚠️ Kategori modeli bulunamadı.")
                if st.button("🔄 Modeli Eğit", key="train_cat"):
                    with st.spinner("Eğitiliyor…"):
                        try:
                            ml_ranker.train_category_model(df)
                            st.cache_resource.clear()
                            st.rerun()
                        except Exception as e:
                            st.error(f"Hata: {e}")
            st.divider()
            inter_n = ml_ranker.interaction_count()
            st.markdown(f"**Etkileşim:** {inter_n} adet")
            if ltr_bundle:
                st.success(f"✅ LTR aktif — {ltr_bundle.get('accuracy','?'):.1%}")
            elif inter_n >= 50:
                st.info(f"{inter_n} etkileşim — model eğitilebilir.")
            else:
                st.caption(f"LTR için {50 - inter_n} etkileşim daha gerekiyor.")
            if inter_n >= 50:
                if st.button("🚀 LTR Eğit", key="train_ltr"):
                    with st.spinner("Eğitiliyor…"):
                        try:
                            bundle = ml_ranker.train_ltr()
                            if bundle:
                                st.cache_resource.clear()
                                st.success(f"✅ Doğruluk: {bundle['accuracy']:.1%}")
                                st.rerun()
                            else:
                                st.warning("Yeterli veri yok.")
                        except Exception as e:
                            st.error(f"Hata: {e}")

    with st.expander("🟣 Obsidian'a Aktar", expanded=False):
        st.markdown("<div style='font-size:0.78rem;color:var(--ink-3);margin-bottom:10px;line-height:1.5'>Seçili kanuna ait özelgeleri Obsidian vault'una Markdown olarak aktarır.</div>", unsafe_allow_html=True)
        vault_path = st.text_input("Vault klasörü", value=os.getenv("OBSIDIAN_VAULT",""), placeholder="C:/Users/.../Obsidian/GİB", key="obs_vault")
        kanun_listesi_obs = sorted(df["kanun_adi"].dropna().loc[lambda s: s.str.strip().ne("") & (s != "nan")].unique().tolist())
        kanun_sec = st.selectbox("Kanun seç", [""] + kanun_listesi_obs, format_func=lambda x: "— seçiniz —" if x=="" else x, key="obs_kanun")
        if kanun_sec:
            cnt = int((df["kanun_adi"].str.strip() == kanun_sec).sum())
            st.caption(f"{cnt:,} özelge aktarılacak.")
        col_ob1, col_ob2 = st.columns(2)
        with col_ob1:
            if st.button("📥 Aktar", key="obs_export", disabled=not (vault_path.strip() and kanun_sec)):
                try:
                    import obsidian_export as oe
                    with st.spinner("Aktarılıyor…"):
                        ok, err = oe.export_kanun(vault_path.strip(), kanun_sec, df, st.session_state.ai_cache)
                    st.success(f"✅ {ok} not" + (f", {err} hata" if err else ""))
                except Exception as e:
                    st.error(f"Hata: {e}")
        with col_ob2:
            if st.button("📋 Liste", key="obs_list"):
                ks = df["kanun_adi"].dropna().loc[lambda s: s.str.strip().ne("")].value_counts().head(20)
                st.dataframe(ks.rename("Özelge").reset_index().rename(columns={"kanun_adi":"Kanun"}), hide_index=True, height=200)

    if USE_PINECONE and pinecone_index:
        st.divider()
        if st.button("📤 Pinecone'a Yükle", key="upload_pinecone"):
            upload_to_pinecone(df, embedding_model, pinecone_index)

    st.markdown(f"""
    <hr class="nav-divider">
    <div class="nav-bottom-item">📚 GİB Veritabanı
      <span class="nav-bottom-badge">{len(df):,}</span>
    </div>
    <div class="nav-bottom-item">🎓 Eğitim</div>
    <div class="nav-bottom-item">❓ Yardım & Destek</div>
    <hr class="nav-divider">
    <div class="user-row">
      <div class="user-av">HG</div>
      <div>
        <div class="user-name">Hasan Baran Genç</div>
        <div class="user-email">genchasanbaran@gmail.com</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ARAÇ ÇUBUĞU (Toolbar with interactive filter chips)
# ══════════════════════════════════════════════════════════════════════════════
ltr_badge = (
    ' <span style="font-size:0.62rem;background:#112218;color:#4ade80;padding:1px 7px;border-radius:999px;font-weight:700;margin-left:4px;border:1px solid rgba(74,222,128,.25)">🤖 LTR</span>'
    if ltr_model else ""
)

# Breadcrumb — show active category
nav_icons = {"ozelge": "⚖️", "danistay": "🏛️", "mevzuat": "📋", "akademik": "🎓"}
nav_labels = {"ozelge": "İçtihat / Özelge", "danistay": "Danıştay VDDK", "mevzuat": "Mevzuat", "akademik": "Akademik"}
active_icon = nav_icons.get(st.session_state.activeNav, "⚖️")
active_label = nav_labels.get(st.session_state.activeNav, "Özelge")
st.markdown(f"""
<div class="toolbar-row">
  <div class="tb-breadcrumb">
    <span>{active_icon}</span>
    <strong>{html_lib.escape(active_label)}</strong>
  </div>
</div>
""", unsafe_allow_html=True)

# Topbar chips layout
tp_c1, tp_c2, tp_c3, tp_c4, tp_c5, tp_c6 = st.columns([1, 1.2, 1.4, 1, 1.2, 1], gap="small")

with tp_c1:
    filter_active = st.session_state.topbar_filters
    btn_class = "active" if filter_active else ""
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:center;padding:6px 0">
      <div class="tpill {btn_class}" style="width:100%;text-align:center">⚙️ Filtreler</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("F", key="tp_filters", use_container_width=True):
        st.session_state.topbar_filters = not st.session_state.topbar_filters
        st.rerun()

with tp_c2:
    kelime_active = st.session_state.kelimeFiltre
    btn_class = "active" if kelime_active else ""
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:center;padding:6px 0">
      <div class="tpill {btn_class}" style="width:100%;text-align:center">🔤 Kelime</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("K", key="tp_kelime", use_container_width=True):
        st.session_state.kelimeFiltre = not st.session_state.kelimeFiltre
        st.rerun()

with tp_c3:
    bm25_active = st.session_state.bm25_mode and USE_PINECONE
    btn_class = "active" if bm25_active else ""
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:center;padding:6px 0">
      <div class="tpill {btn_class}" style="width:100%;text-align:center">
        {'🧠' if bm25_active else '🔎'} BM25
      </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("B", key="tp_bm25", use_container_width=True):
        st.session_state.bm25_mode = not st.session_state.bm25_mode
        st.rerun()

with tp_c4:
    ai_active = st.session_state.aiOzet_visible
    btn_class = "gold" if ai_active and has_ai_key else ""
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:center;padding:6px 0">
      <div class="tpill {btn_class}" style="width:100%;text-align:center">
        {'✨' if has_ai_key else '○'} AI
      </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("A", key="tp_ai", use_container_width=True):
        if has_ai_key:
            st.session_state.aiOzet_visible = not st.session_state.aiOzet_visible
            st.rerun()

with tp_c5:
    ollama_active = st.session_state.ollama_mode
    btn_class = "active" if ollama_active else ""
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:center;padding:6px 0">
      <div class="tpill {btn_class}" style="width:100%;text-align:center">🤖 Ollama</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("O", key="tp_ollama", use_container_width=True):
        st.session_state.ollama_mode = not st.session_state.ollama_mode
        st.rerun()

with tp_c6:
    status_on = "on" if USE_PINECONE else ""
    status_label = "Pinecone" if USE_PINECONE else "BM25"
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:center;padding:6px 0">
      <div class="tstatus {status_on}" style="width:100%;text-align:center;justify-content:center">
        <span class="tstatus-dot"></span>
        <span>{status_label}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ANA İKİ SÜTUN
# ══════════════════════════════════════════════════════════════════════════════
col_left, col_right = st.columns([2, 3], gap="large")


# ════════════════ SOL PANEL ════════════════
with col_left:

    # ── Hero title (when no results) ──────────────────────────────────────
    if not st.session_state.results:
        mode_text = "BM25 + Pinecone semantik arama aktif" if USE_PINECONE else "Kelime tabanlı arama aktif"
        derin_text = "Kronolojik mod" if st.session_state.derinMode == "kron" else "Çok boyutlu mod"
        st.markdown(f"""
        <div style="text-align:center;padding:24px 0 12px">
          <div class="home-eyebrow">Hukuki Araştırma</div>
          <div class="home-title-big">Vergi <em>Özelge</em> ve İçtihat<br/>Arama Motoru</div>
          <div style="font-size:0.88rem;color:var(--ink3);margin-bottom:20px">{mode_text} · {derin_text}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Arama alanı ────────────────────────────────────────────────────────
    query_raw = st.text_area(
        label="",
        placeholder="Özelge no, konu, mevzuat maddesi, anahtar kelime…",
        value=st.session_state.query,
        key="search_area",
        height=90,
        label_visibility="collapsed",
    )
    query = query_raw.strip().replace("\n", " ")

    # ── İkon çubuğu ────────────────────────────────────────────────────────
    ic1, ic2, ic3, ic4 = st.columns([1, 1.8, 1.4, 1])
    with ic1:
        clear_clicked = st.button("↺  Temizle", key="btn_clear")
    with ic2:
        rewrite_clicked = st.button(
            "✨  AI Yeniden Yaz",
            key="ai_rewrite_btn",
            disabled=not (has_ai_key and query.strip()),
        )
    with ic3:
        show_filters = st.button("⚙️  Filtreler", key="btn_filters")
    with ic4:
        n_results_disp = st.session_state.get("n_slider_v", TOP_N_DEFAULT)
        engine_badge = "BM25" if not USE_PINECONE else "Hybrid"
        st.markdown(
            f'<div style="font-size:0.66rem;padding:6px 8px;border-radius:999px;background:{"var(--gold)" if not USE_PINECONE else "var(--navy)"};color:#fff;font-weight:700;text-align:center;text-transform:uppercase;letter-spacing:.06em">{engine_badge}</div>',
            unsafe_allow_html=True,
        )

    # ── Hint pills (shown when no query) ───────────────────────────────────
    if not st.session_state.results:
        hints = ["KDV iadesi", "iştirak kazancı istisnası", "Ar-Ge indirimi",
                 "transfer fiyatlandırması", "e-defter beratı"]
        hint_html = " ".join(
            f'<span class="search-hint-pill">{h}</span>' for h in hints
        )
        st.markdown(f'<div style="display:flex;align-items:center;justify-content:center;gap:8px;flex-wrap:wrap;margin:8px 0 16px">{hint_html}</div>', unsafe_allow_html=True)

    # ── Category cards (shown when no query) ─────────────────────────────
    if not st.session_state.results:
        cat_cards = [
            {"id": "ozelge", "icon": "⚖️", "label": "İçtihat (Özelge)", "color": "#1e4b87", "bg": "#eef4fb", "count": f"{len(df):,}"},
            {"id": "danistay", "icon": "🏛️", "label": "Danıştay VDDK", "color": "#5a2d8a", "bg": "#f0e9f7", "count": "—"},
            {"id": "mevzuat", "icon": "📋", "label": "Mevzuat", "color": "#1d6f3a", "bg": "#e8f4ec", "count": "—"},
            {"id": "akademik", "icon": "🎓", "label": "Akademik", "color": "#8a4318", "bg": "#fbecde", "count": "—"},
        ]
        cards_html = ""
        for c in cat_cards:
            cards_html += f"""
            <div class="cat-card">
              <div style="width:32px;height:32px;border-radius:var(--r);background:{c['bg']};color:{c['color']};display:flex;align-items:center;justify-content:center;margin-bottom:10px;font-size:1rem">{c['icon']}</div>
              <div class="cat-card-label">{c['label']}</div>
              <div class="cat-card-count">{c['count']} belge</div>
            </div>
            """
        st.markdown(f"""
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;max-width:640px;margin:24px auto 0">
          {cards_html}
        </div>
        """, unsafe_allow_html=True)

    # ── Kelime vurgulama girişi ─────────────────────────────────────────────
    highlight_extra = st.text_input(
        label="",
        placeholder="Vurgulamak için kelime ekleyin…",
        key="highlight_input",
        label_visibility="collapsed",
    )

    # ── Filtre paneli (toggle) ──────────────────────────────────────────────
    if "filter_open" not in st.session_state:
        st.session_state.filter_open = False
    if show_filters:
        st.session_state.filter_open = not st.session_state.filter_open

    n_results    = TOP_N_DEFAULT
    kanun_filter = ""
    yil_filter   = ""

    if st.session_state.filter_open:
        with st.container():
            st.markdown('<div style="background:var(--surface);border:1px solid var(--border);border-radius:var(--r-2);padding:14px 16px;margin:8px 0 10px">', unsafe_allow_html=True)
            fa, fb, fc = st.columns([1, 1, 1])
            with fa:
                n_results = st.slider("Sonuç sayısı", 5, TOP_N_MAX, TOP_N_DEFAULT, 5, key="n_slider_v")
            with fb:
                kanun_opts = sorted(df["kanun_adi"].dropna().loc[lambda s: s.str.strip().ne("") & (s != "nan")].unique().tolist())
                kanun_filter = st.selectbox("Kanun", [""] + kanun_opts, format_func=lambda x: "Tüm kanunlar" if x=="" else x, key="kanun_filter")
            with fc:
                yil_opts = sorted(df["tarih"].str[:4].dropna().loc[lambda s: s.str.match(r"^\d{4}$")].unique().tolist(), reverse=True)
                yil_filter = st.selectbox("Yıl", [""] + yil_opts, format_func=lambda x: "Tüm yıllar" if x=="" else x, key="yil_filter")
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        n_results    = st.session_state.get("n_slider_v", TOP_N_DEFAULT)
        kanun_filter = st.session_state.get("kanun_filter", "")
        yil_filter   = st.session_state.get("yil_filter", "")

    # ── Arama mantığı ──────────────────────────────────────────────────────
    def _search_and_rank(q: str, n: int) -> list:
        res = do_search(bm25, df, q, n=n, pinecone_index=pinecone_index, model=embedding_model)
        if ltr_model and ML_AVAILABLE:
            res = ml_ranker.rerank(res, ltr_model)
        return res

    if clear_clicked:
        st.session_state.query    = ""
        st.session_state.selected = None
        st.session_state.results  = []
        st.rerun()

    if rewrite_clicked and query.strip():
        try:
            with st.spinner("Claude sorguyu yeniden yazıyor…"):
                new_query = ai_rewrite_query(query)
            st.session_state.query    = new_query
            st.session_state.selected = None
            st.session_state.results  = _search_and_rank(new_query, n_results)
            st.rerun()
        except Exception as e:
            st.error(f"AI yeniden yazma hatası: {e}")

    prev_n        = st.session_state.get("last_n", TOP_N_DEFAULT)
    query_changed = (query != st.session_state.query)
    n_changed     = (n_results != prev_n)

    if query_changed:
        st.session_state.query    = query
        st.session_state.selected = None
    if (query_changed or n_changed) and query.strip():
        st.session_state.results = _search_and_rank(query, n_results)
    elif query_changed and not query.strip():
        st.session_state.results = []
    st.session_state.last_n = n_results

    # Filtrele
    results = st.session_state.results
    if kanun_filter:
        results = [r for r in results if kanun_filter in r.get("kanun_adi", "")]
    if yil_filter:
        results = [r for r in results if r.get("tarih", "").startswith(yil_filter)]

    # Apply Derin Araştırma modes
    if st.session_state.derinMode == "kron":
        # Kronolojik: Sort by date descending (newest first)
        try:
            results = sorted(results, key=lambda r: r.get("tarih", "0000-00-00"), reverse=True)
        except Exception:
            pass  # If sorting fails, keep original order
    elif st.session_state.derinMode == "cok":
        # Çok Boyutlu: Keep score-based ranking but group by source where possible
        # This maintains the relevance-ranked ordering from the search
        pass

    # Kategori chipleri
    if cat_model and query.strip():
        cats = ml_ranker.predict_categories(query, cat_model, top_k=3)
        if cats:
            chips = " ".join(
                f'<span class="cat-chip">🏷️ {c} <span style="opacity:.7">{int(p*100)}%</span></span>'
                for c, p in cats
            )
            st.markdown(f'<div style="margin:8px 0 6px">{chips}</div>', unsafe_allow_html=True)

    # Sonuç sayısı
    if query.strip():
        if results:
            label = f'<b>{len(results)}</b> sonuç — "<i>{html_lib.escape(query[:55])}</i>"'
        else:
            label = "⚠️ Eşleşen sonuç bulunamadı."
        st.markdown(f'<div class="cnt">{label}</div>', unsafe_allow_html=True)

        if results and has_ai_key:
            uncached = [r for r in results if str(r["id"]) not in st.session_state.ai_cache]
            if uncached:
                if st.button(f"✨ {len(uncached)} sonucu AI ile özetle", key="batch_ai_btn"):
                    try:
                        from summarizer import summarize_one
                        prog = st.progress(0.0, text="AI özetler üretiliyor…")
                        for i, r in enumerate(uncached, 1):
                            oid_b = str(r["id"])
                            try:
                                row_b = df.iloc[r["df_idx"]]
                                txt   = get_full_text(row_b)
                                st.session_state.ai_cache[oid_b] = summarize_one(txt)
                            except Exception as e:
                                st.warning(f"ID {oid_b}: {e}")
                            prog.progress(i / len(uncached), text=f"AI özet {i}/{len(uncached)}")
                        save_ai_cache(st.session_state.ai_cache)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Batch özet hatası: {e}")
    else:
        st.markdown('<div class="cnt" style="color:var(--ink-4)">Arama yapmak için sorgu yazın veya yapıştırın</div>', unsafe_allow_html=True)

    # Vurgu kelimeleri birleştir
    all_highlight = (query + " " + highlight_extra).strip()

    # ── Sonuç kartları ──────────────────────────────────────────────────────
    for r in results:
        is_sel   = (st.session_state.selected == r["df_idx"])
        card_cls = "rcard sel" if is_sel else "rcard"
        no_full  = r["ozelge_no"] or f"ID:{r['id']}"
        kanun    = r["kanun_adi"] or ""
        baslik   = r["baslik"] or no_full

        oid_card = str(r["id"])
        ai_entry = st.session_state.ai_cache.get(oid_card, {})
        ai_olay  = ai_entry.get("ozet_olay", "").strip()
        if ai_olay:
            summary       = _smart_truncate(ai_olay, 250)
            summary_badge = '<span class="ai-badge">✨ AI</span>'
        else:
            row_card = df.iloc[r["df_idx"]]
            summary  = card_summary(row_card, max_len=250)
            summary_badge = ""

        _src_color = {"bm25": "#7c89a6", "pinecone": "#b794f6", "hybrid": "#4ade80"}.get(r["source"], "#7c89a6")
        source_badge = f'<span style="font-size:0.62rem;color:{_src_color};font-weight:700;letter-spacing:0.04em">{r["source"].upper()}</span>'

        st.markdown(f"""
        <div class="{card_cls}">
          <div style="display:flex;align-items:flex-start;gap:9px">
            <span class="rank-dot">{r['rank']}</span>
            <div style="flex:1;min-width:0">
              <div class="rcard-title">{highlight_query(baslik, all_highlight)}</div>
              <div class="rcard-meta">
                <span>📅 {r['tarih']}</span>
                <span class="rcard-meta-sep">·</span>
                <span>{html_lib.escape(no_full[:50])}</span>
                <span class="score-pill">{r['score']:.1f}</span>
                {source_badge}
              </div>
              {f'<div class="rcard-meta" style="color:#b794f6;margin-top:2px">📚 {html_lib.escape(kanun[:55])}</div>' if kanun else ""}
              {f'<div class="rcard-konu">{highlight_query(summary, all_highlight)} {summary_badge}</div>' if summary else ""}
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("📖 Tam Metni Aç", key=f"open_{r['df_idx']}"):
            st.session_state.selected = r["df_idx"]
            if ML_AVAILABLE:
                ml_ranker.log_interaction(
                    query=st.session_state.query,
                    df_idx=r["df_idx"],
                    rank=r["rank"],
                    action="open",
                    score=r.get("score", 0.0),
                )
            st.rerun()


# ════════════════ SAĞ PANEL ════════════════
with col_right:
    sel_idx = st.session_state.selected

    if sel_idx is None:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-state-icon">📄</div>
          <div class="empty-state-title">Özelge seçilmedi</div>
          <div class="empty-state-body">
            Soldaki arama sonuçlarından bir özelgeye tıklayarak
            tam metnini, yapılandırılmış görünümünü ve AI özetini
            burada görüntüleyebilirsiniz.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        try:
            row = df.iloc[sel_idx]
        except (IndexError, KeyError):
            st.error("Seçilen kayıt bulunamadı.")
            st.session_state.selected = None
            st.stop()

        oid      = str(int(row["id"]))
        no       = str(row.get("ozelge_no", "") or "")
        tarih    = str(row.get("tarih",     "") or "")[:10]
        baslik   = str(row.get("baslik",    "") or "")
        konu     = str(row.get("konu",      "") or "")
        kanun_no = str(row.get("kanun_no",  "") or "")
        kanun_ad = str(row.get("kanun_adi", "") or "")
        url      = str(row.get("url",       "") or "")
        maddeler = str(row.get("ilgili_maddeler", "") or "")
        is_saved = oid in st.session_state.saved

        url_link   = (f'<a href="{url}" target="_blank" style="color:var(--gold);font-size:0.75rem;text-decoration:none;font-weight:500">🔗 GİB\'de Gör</a>') if url and url != "nan" else ""
        madde_html = (f'<div style="margin-top:9px;font-size:0.74rem;color:var(--ink-3)">📌 {html_lib.escape(maddeler[:140])}</div>') if maddeler and maddeler != "nan" else ""

        st.markdown(f"""
        <div class="det-header">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <span class="det-badge">ÖZELGE</span>
            {url_link}
          </div>
          <div class="det-title">{html_lib.escape(baslik or no)}</div>
          <div class="det-meta">
            <span>📅 {tarih}</span>
            <span title="{html_lib.escape(no)}">🔢 {html_lib.escape(no[:52] if no else '—')}</span>
            {f'<span>📚 {html_lib.escape(kanun_ad[:36])}</span>' if kanun_ad and kanun_ad != "nan" else ""}
            {f'<span>⚖️ {kanun_no}</span>' if kanun_no and kanun_no != "nan" else ""}
          </div>
          {madde_html}
        </div>
        """, unsafe_allow_html=True)

        if konu and konu != "nan":
            st.markdown(f'<div class="konu-box"><b>Konu:</b> {html_lib.escape(konu)}</div>', unsafe_allow_html=True)

        tab_struct, tab_raw, tab_ai, tab_notes, tab_saved, tab_similar = st.tabs(
            ["📋 Yapılandırılmış", "📄 Ham Metin", "✨ AI Özet",
             "📝 Notlarım", "🔖 Kaydedilenler", "🔗 Benzer"]
        )

        save_label = "✅ Kaldır" if is_saved else "🔖 Favorilere Ekle"
        cact1, cact2, _ = st.columns([1, 1, 2])
        with cact1:
            if st.button(save_label, key="save_btn"):
                try:
                    if is_saved:
                        st.session_state.saved.remove(oid)
                    else:
                        if oid not in st.session_state.saved:
                            st.session_state.saved.append(oid)
                            if ML_AVAILABLE:
                                ml_ranker.log_interaction(query=st.session_state.get("query",""), df_idx=sel_idx, rank=0, action="save")
                    save_saved_file(st.session_state.saved)
                    st.rerun()
                except Exception as e:
                    st.warning(f"Kayıt hatası: {e}")

        try:
            full_text = get_full_text(row)
        except Exception as e:
            full_text = ""
            st.error(f"Metin yüklenemedi: {e}")

        query_now = st.session_state.get("query", "")

        with tab_struct:
            if not full_text:
                st.info("Bu özelge için metin verisi bulunamadı.")
            else:
                sections = parse_sections(full_text)
                rendered = False
                if sections["talep"]:
                    rendered = True
                    st.markdown(f'<div class="section-card section-talep"><div class="section-header">📨 Talep / Olay</div><div class="section-body">{highlight_query(sections["talep"], query_now)}</div></div>', unsafe_allow_html=True)
                if sections["mevzuat"]:
                    rendered = True
                    st.markdown(f'<div class="section-card section-mevzuat"><div class="section-header">📚 Mevzuat ve Değerlendirme</div><div class="section-body">{highlight_query(sections["mevzuat"], query_now)}</div></div>', unsafe_allow_html=True)
                if sections["sonuc"]:
                    rendered = True
                    st.markdown(f'<div class="section-card section-sonuc"><div class="section-header">✅ İdarenin Sonuç Görüşü</div><div class="section-body">{highlight_query(sections["sonuc"], query_now)}</div></div>', unsafe_allow_html=True)
                if not rendered:
                    st.info("Bölümlere ayrılamadı — Ham Metin sekmesini kullanın.")
                    st.markdown(f'<div class="body-container"><div class="body-text">{highlight_query(full_text, query_now)}</div></div>', unsafe_allow_html=True)

        with tab_raw:
            if not full_text:
                st.info("Bu özelge için metin verisi bulunamadı.")
            else:
                st.markdown(f'<div class="body-container"><div class="body-text">{highlight_query(full_text, query_now)}</div></div>', unsafe_allow_html=True)

        with tab_ai:
            ai_cache = st.session_state.ai_cache
            cached   = ai_cache.get(oid)
            has_key  = bool(os.getenv("ANTHROPIC_API_KEY"))
            if cached:
                st.markdown(f"""
                <div class="ai-summary-box">
                  <div class="ai-summary-header">✨ AI Özet (Claude)</div>
                  <div class="ai-row"><b>Olay:</b> {html_lib.escape(cached.get("ozet_olay",""))}</div>
                  <div class="ai-row"><b>GİB Görüşü:</b> {html_lib.escape(cached.get("ozet_gib",""))}</div>
                  <div class="ai-row"><b>Dayanaklar:</b> {html_lib.escape(cached.get("ozet_dayanak",""))}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("🔄 Yeniden Üret", key="ai_regen"):
                    ai_cache.pop(oid, None)
                    save_ai_cache(ai_cache)
                    st.rerun()
            else:
                if not has_key:
                    st.warning("ANTHROPIC_API_KEY tanımlı değil.")
                elif not full_text:
                    st.info("Özetlenecek metin yok.")
                else:
                    st.markdown('<div style="font-size:0.84rem;color:var(--ink-3);margin-bottom:12px;line-height:1.6">Claude bu özelgeyi yapılandırılmış olarak özetler (~5–10 sn).</div>', unsafe_allow_html=True)
                    if st.button("✨ AI Özet Üret", key="ai_gen"):
                        try:
                            with st.spinner("Claude özetliyor…"):
                                from summarizer import summarize_one
                                result = summarize_one(full_text)
                            ai_cache[oid] = result
                            save_ai_cache(ai_cache)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Özet üretilemedi: {e}")

        with tab_notes:
            st.markdown('<div style="font-size:0.8rem;color:var(--ink-3);margin-bottom:12px;line-height:1.6">Bu özelgeye özel notunuzu buraya yazabilirsiniz.</div>', unsafe_allow_html=True)
            current_note = st.session_state.notes.get(oid, "")
            new_note = st.text_area(label="", value=current_note, height=260, placeholder="Notunuzu buraya yazın…", key=f"note_{oid}")
            col_s, col_d, _ = st.columns([1, 1, 2])
            with col_s:
                if st.button("💾 Kaydet", key="note_save"):
                    try:
                        st.session_state.notes[oid] = new_note
                        save_notes_file(st.session_state.notes)
                        st.success("Not kaydedildi.")
                    except Exception as e:
                        st.error(f"Not kaydedilemedi: {e}")
            with col_d:
                if current_note and st.button("🗑️ Sil", key="note_del"):
                    try:
                        st.session_state.notes.pop(oid, None)
                        save_notes_file(st.session_state.notes)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Silinemedi: {e}")

        with tab_saved:
            saved_ids = st.session_state.saved
            if not saved_ids:
                st.markdown('<div style="color:var(--ink-3);font-size:0.85rem;padding:24px 0;line-height:1.8;text-align:center">Henüz kaydedilmiş özelge yok.<br><span style="color:var(--ink-4);font-size:0.78rem">Bir özelge açıp <b>🔖 Favorilere Ekle</b> butonunu kullanın.</span></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="font-size:0.78rem;color:var(--ink-3);margin-bottom:12px"><b style="color:var(--ink)">{len(saved_ids)}</b> özelge kaydedilmiş</div>', unsafe_allow_html=True)
                for sid in reversed(saved_ids):
                    try:
                        mask = df["id"].astype(str) == str(sid)
                        if not mask.any():
                            continue
                        srow    = df[mask].iloc[0]
                        s_no    = str(srow.get("ozelge_no","") or "")
                        s_tarih = str(srow.get("tarih","")    or "")[:10]
                        s_bas   = str(srow.get("baslik","")   or "")
                        s_sum   = ai_card_summary(srow, st.session_state.ai_cache, max_len=180)
                        s_note  = st.session_state.notes.get(str(sid), "")
                        st.markdown(f"""
                        <div class="saved-card">
                          <div class="saved-title">{html_lib.escape(s_bas or s_no)}</div>
                          <div class="saved-meta">📅 {s_tarih} · {html_lib.escape(s_no)}</div>
                          {f'<div class="saved-meta" style="margin-top:6px;color:var(--ink-2);line-height:1.55">{html_lib.escape(s_sum)}</div>' if s_sum else ""}
                          {f'<div class="saved-meta" style="margin-top:6px;background:var(--emerald-soft);padding:6px 10px;border-radius:5px;color:var(--emerald);border-left:2px solid var(--emerald)">📝 {html_lib.escape(s_note[:110])}{"…" if len(s_note)>110 else ""}</div>' if s_note else ""}
                        </div>
                        """, unsafe_allow_html=True)
                        c1, c2, _ = st.columns([1, 1, 2])
                        with c1:
                            if st.button("📖 Aç", key=f"sopen_{sid}"):
                                idx_list = df.index[mask].tolist()
                                if idx_list:
                                    st.session_state.selected = idx_list[0]
                                    st.rerun()
                        with c2:
                            if st.button("🗑️ Kaldır", key=f"srem_{sid}"):
                                try:
                                    st.session_state.saved.remove(sid)
                                    save_saved_file(st.session_state.saved)
                                    st.rerun()
                                except ValueError:
                                    st.rerun()
                    except Exception:
                        continue

        with tab_similar:
            similar_hits = []
            if pinecone_index and embedding_model:
                with st.spinner("Benzer özelgeler aranıyor…"):
                    similar_hits = find_similar_docs(row, pinecone_index, embedding_model, exclude_idx=sel_idx, top_k=6)
            else:
                similar_hits = find_similar_bm25(row, bm25, df, exclude_idx=sel_idx, top_k=6)

            if not similar_hits:
                st.markdown('<div style="color:var(--ink-3);font-size:0.85rem;padding:24px 0;text-align:center">Benzer özelge bulunamadı.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="font-size:0.78rem;color:var(--ink-3);margin-bottom:12px">En benzer <b style="color:var(--ink)">{len(similar_hits)}</b> özelge:</div>', unsafe_allow_html=True)
                for sim in similar_hits:
                    try:
                        sim_row    = df.iloc[sim["df_idx"]]
                        sim_baslik = str(sim_row.get("baslik",    "") or "")
                        sim_no     = str(sim_row.get("ozelge_no", "") or "")
                        sim_tarih  = str(sim_row.get("tarih",     "") or "")[:10]
                        sim_kanun  = str(sim_row.get("kanun_adi", "") or "")
                        sim_sum    = card_summary(sim_row, max_len=180)
                        sim_score  = sim.get("score", 0)
                        st.markdown(f"""
                        <div class="saved-card">
                          <div class="saved-title">{html_lib.escape(sim_baslik or sim_no)}</div>
                          <div class="saved-meta">
                            📅 {sim_tarih} · {html_lib.escape(sim_no[:50])}
                            <span class="score-pill">{sim_score:.2f}</span>
                          </div>
                          {f'<div class="saved-meta" style="color:var(--purple)">📚 {html_lib.escape(sim_kanun)}</div>' if sim_kanun else ""}
                          {f'<div class="saved-meta" style="margin-top:6px;color:var(--ink-2);line-height:1.55">{html_lib.escape(sim_sum)}</div>' if sim_sum else ""}
                        </div>
                        """, unsafe_allow_html=True)
                        if st.button("📖 Aç", key=f"sim_open_{sim['df_idx']}"):
                            st.session_state.selected = sim["df_idx"]
                            st.rerun()
                    except Exception:
                        continue
