"""
GENÇ ÖZELGE — FastAPI Backend
==============================
React arayüzünü besleyen API sunucusu.

Endpoints:
  GET  /                          → React UI (index.html)
  GET  /api/categories            → Kategori sayıları (özelge, danıştay, mevzuat, akademik)
  GET  /api/search                → BM25 + Pinecone arama
  GET  /api/detail/{type}/{id}    → Tam metin + tüm meta
  POST /api/summary/{type}/{id}   → AI özet (Gemini)
  POST /api/save                  → Özelgeyi favorilere ekle
  GET  /api/saved                 → Kayıtlı özelgeler listesi

Çalıştırma:
  python web/server.py
  → http://localhost:8000
"""
from __future__ import annotations

import os
import sys
import re
import json
import logging
from pathlib import Path
from typing import Any

# Proje kökü
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# ── Mevcut backend modülleri ──────────────────────────────────────────────────
import search_ozelge as so
import search_danistay as sd
import summarizer as sumz

# Global engine state
_state: dict[str, Any] = {}

log = logging.getLogger("genc_ozelge")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _load_state() -> dict[str, Any]:
    """BM25 + Pinecone + DataFrame'i bir kez yükler, cache'ler."""
    if _state.get("loaded"):
        return _state

    log.info("Backend yükleniyor… (BM25 + Pinecone)")
    csv_path = so._latest_csv()
    txt_dir = so._txt_dir_for(csv_path)
    df = so.pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
    pinecone_index, embedding_model = so.init_pinecone()
    bm25 = so.load_or_build(df, rebuild=False)

    _state.update({
        "loaded": True,
        "csv_path": csv_path,
        "txt_dir": txt_dir,
        "df": df,
        "bm25": bm25,
        "pinecone_index": pinecone_index,
        "embedding_model": embedding_model,
        "mode": "BM25 + Pinecone Hybrid" if pinecone_index else "BM25",
        "count": len(df),
        "saved_ids": [],
    })
    log.info(f"Yüklendi: {len(df):,} özelge, mod: {_state['mode']}")
    return _state


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI uygulaması
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="GENÇ ÖZELGE",
    description="Hukuki Arama Motoru — BM25 + Pinecone + AI",
    version="1.0.0",
)

# CORS — geliştirme için açık, prodüksiyonda kısıtla
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════════
# Yardımcı fonksiyonlar
# ═══════════════════════════════════════════════════════════════════════════════

_BADGE_MAP = {
    "ozelge":   ("Özelge",         "badge-ozelge"),
    "danistay": ("Danıştay VDDK",  "badge-danistay"),
    "mevzuat":  ("Mevzuat",        "badge-mevzuat"),
    "akademik": ("Akademik",       "badge-akademik"),
}


def _highlight_snippet(text: str, query: str, max_len: int = 280) -> str:
    """Sorgu kelimelerini <mark> ile vurgular, snippet döndürür."""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) > max_len:
        # Sorguya yakın bir noktayı bul
        q_words = [w for w in re.split(r"\W+", query.lower()) if len(w) > 2]
        idx = -1
        for w in q_words:
            i = text.lower().find(w)
            if i >= 0:
                idx = i
                break
        if idx > 80:
            start = max(0, idx - 80)
            text = "…" + text[start:start + max_len]
        else:
            text = text[:max_len] + "…"

    # Highlight
    q_words = sorted(
        {w for w in re.split(r"\W+", query) if len(w) > 2},
        key=len, reverse=True
    )
    for w in q_words:
        text = re.sub(
            rf"\b({re.escape(w)}\w*)\b",
            r"<mark>\1</mark>",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _format_ozelge_result(hit: dict, df, rank: int) -> dict:
    """search_ozelge hit'ini React UI formatına çevirir."""
    idx = hit.get("df_idx")
    row = df.iloc[idx] if idx is not None and 0 <= idx < len(df) else {}
    row_get = lambda k, d="": str(row.get(k, d) or d)

    return {
        "id":        f"ozelge-{idx}",
        "type":      "Özelge",
        "badge":     "badge-ozelge",
        "tarih":     row_get("tarih")[:10],
        "source":    row_get("vdb") or row_get("kaynak") or "Gelir İdaresi Başkanlığı",
        "no":        row_get("ozelge_no"),
        "baslik":    row_get("baslik"),
        "snippet":   "",  # Set by caller
        "etiketler": [t.strip() for t in row_get("etiketler").split(",") if t.strip()][:5],
        "mevzuat":   [m.strip() for m in row_get("kanun_adi").split(",") if m.strip()][:4],
        "score":     f"{hit.get('score', 0):.2f}",
        "soru":      row_get("konu") or None,
        "cevap":     "",  # Set on detail fetch
        "kaydedildi": False,
        "df_idx":    int(idx) if idx is not None else -1,
        "_source":   hit.get("source", ""),
    }


def _format_danistay_result(hit: dict, rank: int) -> dict:
    return {
        "id":        f"danistay-{rank}",
        "type":      "Danıştay VDDK",
        "badge":     "badge-danistay",
        "tarih":     hit.get("tarih", "")[:10],
        "source":    "Danıştay VDDK",
        "no":        f"E. {hit.get('esas_no','')} K. {hit.get('karar_no','')}".strip(),
        "baslik":    hit.get("baslik") or hit.get("konu", "")[:120],
        "snippet":   "",
        "etiketler": [],
        "mevzuat":   [],
        "score":     f"{hit.get('score', 0):.2f}",
        "soru":      hit.get("konu") or None,
        "cevap":     "",
        "kaydedildi": False,
        "df_idx":    rank - 1,
        "url":       hit.get("url", ""),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# API ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/categories")
def categories():
    """Kategori sayıları."""
    st = _load_state()
    ozelge_count = st["count"]

    # Danıştay sayısı
    danistay_count = 0
    try:
        if os.path.exists(sd.CSV_PATH):
            danistay_count = len(so.pd.read_csv(sd.CSV_PATH, encoding="utf-8-sig"))
    except Exception:
        pass

    return [
        {"id": "ozelge",   "label": "İçtihat (Özelge)", "icon": "⚖️", "color": "#1e4b87", "bg": "#eef4fb", "count": f"{ozelge_count // 1000}K" if ozelge_count >= 1000 else str(ozelge_count)},
        {"id": "danistay", "label": "Danıştay VDDK",     "icon": "🏛️", "color": "#5a2d8a", "bg": "#f0e9f7", "count": f"{danistay_count // 1000}K" if danistay_count >= 1000 else str(danistay_count)},
        {"id": "mevzuat",  "label": "Mevzuat",           "icon": "📋", "color": "#1d6f3a", "bg": "#e8f4ec", "count": "—"},
        {"id": "akademik", "label": "Akademik",          "icon": "🎓", "color": "#8a4318", "bg": "#fbecde", "count": "—"},
    ]


@app.get("/api/search")
def search(
    q: str = Query(..., description="Arama sorgusu"),
    type: str = Query("ozelge", description="ozelge | danistay | mevzuat | akademik"),
    top_n: int = Query(15, ge=1, le=50),
    bm25: bool = Query(True, description="BM25+Pinecone hibrit (false = sadece BM25)"),
    exact_match: bool = Query(False),
):
    """Hibrit arama — BM25 + Pinecone RRF."""
    q = (q or "").strip()
    if not q or q == "*":
        return {"query": q, "type": type, "results": [], "total": 0, "mode": "—"}

    st = _load_state()

    if type == "ozelge":
        pinecone = st["pinecone_index"] if bm25 else None
        model = st["embedding_model"] if bm25 else None
        hits = so.search_top(
            st["bm25"], st["df"], q,
            n=top_n,
            pinecone_index=pinecone,
            model=model,
            exact_match=exact_match,
        )
        out = []
        for rank, h in enumerate(hits, 1):
            item = _format_ozelge_result(h, st["df"], rank)
            # Snippet: konu + baslik birleştir, sorguyu highlight
            raw_snippet = (
                str(st["df"].iloc[h["df_idx"]].get("konu", ""))
                or str(st["df"].iloc[h["df_idx"]].get("baslik", ""))
            )
            item["snippet"] = _highlight_snippet(raw_snippet, q)
            item["kaydedildi"] = item["id"] in st["saved_ids"]
            out.append(item)
        return {
            "query": q, "type": type,
            "results": out, "total": len(out),
            "mode": st["mode"] if bm25 else "BM25",
        }

    elif type == "danistay":
        hits = sd.search_danistay_top(query=q, n=top_n)
        out = []
        for rank, h in enumerate(hits, 1):
            item = _format_danistay_result(h, rank)
            raw_snippet = h.get("karar_metni", "") or h.get("konu", "")
            item["snippet"] = _highlight_snippet(raw_snippet[:600], q)
            item["kaydedildi"] = item["id"] in st["saved_ids"]
            out.append(item)
        return {
            "query": q, "type": type,
            "results": out, "total": len(out),
            "mode": "BM25 (Danıştay)",
        }

    elif type == "mevzuat":
        return {
            "query": q, "type": type,
            "results": [], "total": 0,
            "mode": "Mevzuat indeksi yakında",
        }

    elif type == "akademik":
        # Pinecone academic filter
        st2 = _load_state()
        if not st2.get("pinecone_index") or not st2.get("embedding_model"):
            return {"query": q, "type": type, "results": [], "total": 0, "mode": "Pinecone bağlantısı yok"}
        try:
            vec = st2["embedding_model"].encode(q, convert_to_tensor=False).tolist()
            results = st2["pinecone_index"].query(
                vector=vec, top_k=top_n, include_metadata=True,
                filter={"is_academic": True},
            )
            out = []
            for rank, match in enumerate(results.get("matches", []), 1):
                meta = match.get("metadata", {})
                out.append({
                    "id":        f"akademik-{rank}",
                    "type":      "Akademik",
                    "badge":     "badge-akademik",
                    "tarih":     str(meta.get("year", "")),
                    "source":    meta.get("source", "Akademik"),
                    "no":        meta.get("doi") or meta.get("tez_no") or "",
                    "baslik":    meta.get("title", ""),
                    "snippet":   _highlight_snippet(meta.get("abstract", ""), q),
                    "etiketler": [],
                    "mevzuat":   [],
                    "score":     f"{match.get('score', 0):.2f}",
                    "soru":      meta.get("authors") or None,
                    "cevap":     "",
                    "kaydedildi": False,
                    "df_idx":    -1,
                    "url":       meta.get("url", ""),
                })
            return {"query": q, "type": type, "results": out, "total": len(out), "mode": "Pinecone (Akademik)"}
        except Exception as e:
            return {"query": q, "type": type, "results": [], "total": 0, "mode": f"Hata: {e}"}

    raise HTTPException(400, f"Geçersiz tip: {type}")


@app.get("/api/detail/{type}/{idx}")
def detail(type: str, idx: str):
    """Tam metin + meta veri."""
    st = _load_state()

    if type == "ozelge":
        try:
            df_idx = int(idx)
        except ValueError:
            raise HTTPException(400, "Geçersiz idx")
        if not 0 <= df_idx < len(st["df"]):
            raise HTTPException(404, "Özelge bulunamadı")
        row = st["df"].iloc[df_idx]

        name = str(row.get("ozelge_no", "")).strip() or str(int(row["id"]))
        path = os.path.join(st["txt_dir"], so._safe_filename(name) + ".txt")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                full_text = f.read()
        else:
            full_text = str(row.get("icerik_metin", "") or "")

        # "Soru" ve "Cevap" bölümlerini ayır
        soru, cevap = full_text, ""
        if "Bu hususta Başkanlığımız görüşü" in full_text:
            parts = full_text.split("Bu hususta Başkanlığımız görüşü", 1)
            soru = parts[0].strip()
            cevap = "Bu hususta Başkanlığımız görüşü" + parts[1]
        elif "İdarenin görüşü" in full_text:
            parts = full_text.split("İdarenin görüşü", 1)
            soru = parts[0].strip()
            cevap = "İdarenin görüşü" + parts[1]
        else:
            cevap = full_text
            soru = str(row.get("konu", "")) or None

        return {
            "id":        f"ozelge-{df_idx}",
            "type":      "Özelge",
            "badge":     "badge-ozelge",
            "tarih":     str(row.get("tarih", ""))[:10],
            "source":    str(row.get("vdb", "")) or "Gelir İdaresi Başkanlığı",
            "no":        str(row.get("ozelge_no", "")),
            "baslik":    str(row.get("baslik", "")),
            "soru":      soru[:5000] if soru else None,
            "cevap":     cevap[:30000],
            "etiketler": [t.strip() for t in str(row.get("etiketler", "")).split(",") if t.strip()][:8],
            "mevzuat":   [m.strip() for m in str(row.get("kanun_adi", "")).split(",") if m.strip()][:6],
            "df_idx":    df_idx,
            "kaydedildi": f"ozelge-{df_idx}" in st["saved_ids"],
        }

    elif type == "danistay":
        try:
            rank = int(idx)
        except ValueError:
            raise HTTPException(400, "Geçersiz idx")
        # Re-query (Danıştay doesn't have stable IDs)
        raise HTTPException(501, "Danıştay tam metin için sorgu state gerekli — frontend tam objeyi cache'lemeli")

    raise HTTPException(400, f"Geçersiz tip: {type}")


@app.post("/api/summary/{type}/{idx}")
def summary(type: str, idx: str):
    """AI özet (Gemini)."""
    if not sumz.is_ai_available():
        raise HTTPException(503, "GEMINI_API_KEY tanımlı değil")

    st = _load_state()
    if type == "ozelge":
        try:
            df_idx = int(idx)
        except ValueError:
            raise HTTPException(400, "Geçersiz idx")
        row = st["df"].iloc[df_idx]
        name = str(row.get("ozelge_no", "")).strip() or str(int(row["id"]))
        path = os.path.join(st["txt_dir"], so._safe_filename(name) + ".txt")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                metin = f.read()
        else:
            metin = str(row.get("icerik_metin", "") or "")
        try:
            ozet = sumz.summarize_one(metin)
            return {"ozet": ozet, "engine": "Gemini"}
        except Exception as e:
            raise HTTPException(500, f"Özetleme hatası: {e}")

    raise HTTPException(400, f"Geçersiz tip: {type}")


@app.post("/api/save")
def save_item(payload: dict = Body(...)):
    """Favorilere ekle / çıkar."""
    st = _load_state()
    item_id = payload.get("id", "")
    if not item_id:
        raise HTTPException(400, "id gerekli")
    saved = st["saved_ids"]
    if item_id in saved:
        saved.remove(item_id)
        return {"id": item_id, "saved": False}
    else:
        saved.append(item_id)
        return {"id": item_id, "saved": True}


@app.get("/api/saved")
def get_saved():
    st = _load_state()
    return {"ids": st["saved_ids"]}


@app.get("/api/status")
def status():
    st = _load_state()
    return {
        "mode": st["mode"],
        "count": st["count"],
        "pinecone": bool(st["pinecone_index"]),
        "ai_available": sumz.is_ai_available(),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Frontend (statik)
# ═══════════════════════════════════════════════════════════════════════════════

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", response_class=HTMLResponse)
def root():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        return HTMLResponse(
            "<h1>UI dosyası eksik</h1><p>web/static/index.html oluşturulmalı</p>",
            status_code=500,
        )
    return FileResponse(index)


# Statik dosyalar (fonts, css, vs.)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ═══════════════════════════════════════════════════════════════════════════════
# Sunucu başlat
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    print("=" * 70)
    print("  GENÇ ÖZELGE — Hukuki Arama Motoru (React + FastAPI)")
    print("=" * 70)
    print("  http://localhost:8000")
    print("=" * 70)
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
