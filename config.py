"""
GİB Özelge Arama Sistemi — Merkezi Yapılandırma Modülü
"""

import os
from dotenv import load_dotenv

load_dotenv(override=True)

# ── Dosya ve Dizin Yolları ────────────────────────────────────────────────────
OUTPUT_DIR          = os.getenv("OUTPUT_DIR", "./output")
INDEX_FILE          = os.path.join(OUTPUT_DIR, "bm25_index.pkl")
NOTES_FILE          = os.path.join(OUTPUT_DIR, "notes.json")
SAVED_FILE          = os.path.join(OUTPUT_DIR, "saved.json")
MEVZUAT_MAP_FILE    = os.path.join(OUTPUT_DIR, "mevzuat_map.json")
AI_CACHE_FILE       = os.path.join(OUTPUT_DIR, "ai_summaries.json")

# ── ML ve LTR Modelleri Dosya Yolları ──────────────────────────────────────────
CAT_PKL             = os.path.join(OUTPUT_DIR, "cat_model.pkl")
RANKER_PKL          = os.path.join(OUTPUT_DIR, "ltr_model.pkl")
INTER_FILE          = os.path.join(OUTPUT_DIR, "interactions.jsonl")
LTR_MIN_N           = 50  # LTR eğitimi için gereken minimum etkileşim sayısı

# ── Arama Parametreleri ────────────────────────────────────────────────────────
TOP_N_DEFAULT       = 25
TOP_N_MAX           = 100
RRF_K               = 60   # Reciprocal Rank Fusion sabiti

# ── Pinecone Vektör Veritabanı Ayarları ────────────────────────────────────────
PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ozelge")
PINECONE_HOST       = os.getenv("PINECONE_HOST", "")
USE_PINECONE        = bool(PINECONE_API_KEY)

# ── NLP ve Model Ayarları ──────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"

# ── Anthropic Claude AI Ayarları ──────────────────────────────────────────────
ANTHROPIC_API_KEY     = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL          = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
MAX_TEXT_CHARS        = int(os.getenv("MAX_TEXT_CHARS", "15000"))
CLAUDE_MAX_RETRIES    = int(os.getenv("CLAUDE_MAX_RETRIES", "5"))
CLAUDE_RETRY_BASE_SEC = float(os.getenv("CLAUDE_RETRY_BASE_SEC", "15.0"))
