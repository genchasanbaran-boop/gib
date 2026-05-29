"""
GENÇ ÖZELGE — FastAPI Backend
==============================
React arayüzünü besleyen API sunucusu.

Endpoints:
  GET  /                          → React UI (index.html)
  GET  /api/categories            → Kategori sayıları (özelge, danıştay, mevzuat, akademik)
  GET  /api/search                → BM25 + Pinecone arama
  GET  /api/newest                → Tarihe göre en yeni özelgeler (sorgusuz)
  GET  /api/detail/{type}/{id}    → Tam metin + tüm meta
  POST /api/summary/{type}/{id}   → AI özet (Claude)
  POST /api/ask/{type}/{id}       → Özelge hakkında AI'ya soru sor
  POST /api/save                  → Özelgeyi favorilere ekle
  GET  /api/saved                 → Kayıtlı özelgeler (tam obje)

Çalıştırma:
  python web/server.py
  → http://localhost:8000
"""
from __future__ import annotations

import os
import sys
import re
import html
import json
import time
import logging
import threading
from collections import deque, defaultdict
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
# Eşzamanlı ilk isteklerde (SEC-04) embedding modelini birden çok kez yüklemeyi
# önler — kilitsiz check-then-act, paralel cold-start'ta belleği şişirip süreci
# çökertiyordu. Çift kontrollü kilit: yalnızca bir iş parçacığı yükler.
_state_lock = threading.Lock()

log = logging.getLogger("genc_ozelge")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Favoriler — yeniden başlatmalar arasında kalıcı (BUG-01)
SAVED_PATH = BASE_DIR / "output" / "saved_web.json"


def _load_saved_ids() -> list[str]:
    """Favori özelge id'lerini diskten okur; dosya yok/bozuksa boş liste döner."""
    try:
        if SAVED_PATH.exists():
            data = json.loads(SAVED_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data]
    except Exception as e:
        log.warning(f"saved_web.json okunamadı: {e}")
    return []


def _persist_saved_ids(ids: list[str]) -> None:
    """Favori id listesini diske yazar."""
    try:
        SAVED_PATH.parent.mkdir(parents=True, exist_ok=True)
        SAVED_PATH.write_text(json.dumps(ids, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        log.warning(f"saved_web.json yazılamadı: {e}")


def _load_state() -> dict[str, Any]:
    """BM25 + Pinecone + DataFrame'i bir kez yükler, cache'ler.
    Çift kontrollü kilit (SEC-04): eşzamanlı ilk isteklerde tek yükleme garanti.
    Pinecone/embedding yüklemesi atlanır (BM25 yeterli); ilk arama sırasında yapılabilir."""
    if _state.get("loaded"):
        return _state

    with _state_lock:
        # Kilidi beklerken başka bir iş parçacığı yüklemiş olabilir.
        if _state.get("loaded"):
            return _state

        log.info("Backend yükleniyor… (BM25-only, Pinecone lazy)")
        csv_path = so._latest_csv()
        txt_dir = so._txt_dir_for(csv_path)
        df = so.pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
        bm25 = so.load_or_build(df, rebuild=False)

        # Pinecone'u şimdilik atla — ilk search sırasında lazy-load yapılabilir
        pinecone_index = None
        embedding_model = None

        # Danıştay sayısını burada bir kez hesapla (PERF-01)
        danistay_count = 0
        try:
            if os.path.exists(sd.CSV_PATH):
                danistay_count = len(so.pd.read_csv(sd.CSV_PATH, encoding="utf-8-sig"))
        except Exception as e:
            log.warning(f"Danıştay sayısı okunamadı: {e}")

        _state.update({
            "loaded": True,
            "csv_path": csv_path,
            "txt_dir": txt_dir,
            "df": df,
            "bm25": bm25,
            "pinecone_index": pinecone_index,
            "embedding_model": embedding_model,
            "mode": "BM25",
            "count": len(df),
            "danistay_count": danistay_count,
            "saved_ids": _load_saved_ids(),
        })
        log.info(f"Yüklendi: {len(df):,} özelge, {danistay_count:,} Danıştay, mod: BM25")
        return _state


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI uygulaması
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="GENÇ ÖZELGE",
    description="Hukuki Arama Motoru — BM25 + Pinecone + AI",
    version="1.0.0",
)

# CORS — yalnızca yerel arayüz origin'lerine izin ver (SEC-01).
# Not: allow_credentials=True ile "*" origin'i CORS spesifikasyonuna göre
# zaten geçersizdi; açık origin listesi hem güvenli hem doğru.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8002",
        "http://127.0.0.1:8002",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Bellek-içi hız sınırlama (SEC-02) ─────────────────────────────────────────
# Ek bağımlılık yok (slowapi kurulu değil); IP + kova bazında kayan pencere.
# AI uçları (summary+ask) maliyet kontrolü için ortak "ai" kovasını paylaşır.
_rate_lock = threading.Lock()
_rate_hits: dict[tuple[str, str], deque] = defaultdict(deque)

# (yol öneki, kova adı, limit, pencere_sn)
_RATE_RULES: tuple[tuple[str, str, int, int], ...] = (
    ("/api/search",  "search", 30, 60),
    ("/api/summary", "ai",      5, 60),
    ("/api/ask",     "ai",      5, 60),
)


@app.middleware("http")
async def _http_mw(request, call_next):
    """SEC-02: belirli uçlarda hız sınırı (aşımda 429).
    PERF-02: statik varlıklara Cache-Control ekle."""
    path = request.url.path
    rule = next((r for r in _RATE_RULES if path.startswith(r[0])), None)
    if rule is not None:
        _, bucket, limit, window = rule
        ip = request.client.host if request.client else "?"
        now = time.monotonic()
        key = (ip, bucket)
        with _rate_lock:
            dq = _rate_hits[key]
            cutoff = now - window
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry = max(1, int(window - (now - dq[0])) + 1)
                return JSONResponse(
                    {"detail": f"Çok fazla istek — lütfen {retry} sn sonra tekrar deneyin."},
                    status_code=429,
                    headers={"Retry-After": str(retry)},
                )
            dq.append(now)

    response = await call_next(request)
    # PERF-02: statik varlıkları tarayıcıda 1 saat cache'le.
    if path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "public, max-age=3600")
    return response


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

    # Önce metni HTML-escape et (SEC-03: XSS savunması) — <mark> etiketleri
    # bu adımdan SONRA eklendiğinden gerçek HTML olarak kalır; kaynaktan gelen
    # her türlü işaretleme zararsızlaştırılır.
    text = html.escape(text, quote=False)

    # Highlight — sorgu kelimeleri de escape'lenip eşleştirilir.
    q_words = sorted(
        {w for w in re.split(r"\W+", query) if len(w) > 2},
        key=len, reverse=True
    )
    for w in q_words:
        text = re.sub(
            rf"\b({re.escape(html.escape(w, quote=False))}\w*)\b",
            r"<mark>\1</mark>",
            text,
            flags=re.IGNORECASE,
        )
    return text


# ── Prototip (GENÇ ÖZELGE arayüzü) şema dönüşümü ──────────────────────────────
# CSV'de daire/il/vergiTuru/etiketler kolonu yok; mevcut kolonlardan türetilir.

# Eski format özelge no'sundaki plaka kodundan il (B.07.1.GİB.4.34… → 34=İstanbul)
_PLATE_IL = {
    "01": "Adana", "06": "Ankara", "07": "Antalya", "09": "Aydın",
    "10": "Balıkesir", "16": "Bursa", "20": "Denizli", "21": "Diyarbakır",
    "25": "Erzurum", "26": "Eskişehir", "27": "Gaziantep", "31": "Hatay",
    "33": "Mersin", "34": "İstanbul", "35": "İzmir", "38": "Kayseri",
    "41": "Kocaeli", "42": "Konya", "45": "Manisa", "48": "Muğla",
    "52": "Ordu", "54": "Sakarya", "55": "Samsun", "61": "Trabzon",
    "63": "Şanlıurfa", "65": "Van",
}

# Sidebar "Konu / Kavram" filtresiyle birebir aynı kavram listesi
_KAVRAMLAR = [
    "iştirak kazancı istisnası", "KDV iadesi", "ihracat", "Ar-Ge indirimi",
    "transfer fiyatlandırması", "şüpheli alacak", "e-defter", "serbest meslek",
    "damga vergisi", "amortisman",
]

# vergiTuru → mevzuat kısa kodu (sidebar "Mevzuat Dayanağı" ile uyumlu)
_KOD_MAP = {
    "Kurumlar": "KVK", "Gelir": "GVK", "KDV": "KDVK",
    "ÖTV": "ÖTVK", "Damga": "DVK", "VUK": "VUK",
}


def _to_ddmmyyyy(tarih: str) -> str:
    """YYYY-MM-DD → DD.MM.YYYY — arayüz '.' ile parse edip sıralıyor."""
    s = str(tarih or "")[:10]
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
    return f"{m.group(3)}.{m.group(2)}.{m.group(1)}" if m else s


def _vergi_turu(row) -> str:
    """Kanun adı/numarasından vergi türü (renk kodu + filtre için)."""
    blob = (f"{str(row.get('kanun_adi','')).lower()} "
            f"{str(row.get('baslik','')).lower()} {str(row.get('konu','')).lower()}")
    kn = str(row.get("kanun_no", "")).strip()
    if "kurumlar" in blob or kn == "5520": return "Kurumlar"
    if "katma değer" in blob or kn == "3065": return "KDV"
    if "özel tüketim" in blob or kn == "4760": return "ÖTV"
    if "damga" in blob or kn == "488": return "Damga"
    if "gelir vergisi" in blob or kn == "193": return "Gelir"
    if "vergi usul" in blob or kn == "213": return "VUK"
    return "Diğer"


def _il_daire_from_no(ozelge_no: str):
    """Özelge no'sundan (eski B.07.1.GİB.4.XX formatı) il + daire."""
    il = ""
    m = re.search(r"\.4\.(\d{2})\b", str(ozelge_no or ""))
    if m:
        il = _PLATE_IL.get(m.group(1), "")
    daire = f"{il} Vergi Dairesi Başkanlığı" if il else "Gelir İdaresi Başkanlığı"
    return il, daire


def _mevzuat_list(row) -> list:
    """kanun + ilgili maddelerden mevzuat etiketleri ('KVK md.5')."""
    kod = _KOD_MAP.get(_vergi_turu(row), "")
    maddeler = re.findall(r"\d+", str(row.get("ilgili_maddeler", "")))
    if kod and maddeler:
        return [f"{kod} md.{m}" for m in maddeler[:4]]
    if kod:
        return [kod]
    ka = str(row.get("kanun_adi", "")).strip()
    return [ka] if ka else []


def _etiketler(row) -> list:
    """Başlık/konuda geçen kavramları etiketler (kavram filtresi çalışsın)."""
    blob = f"{str(row.get('baslik',''))} {str(row.get('konu',''))}".lower()
    return [k for k in _KAVRAMLAR if k.lower() in blob][:5]


def _plain_snippet(text: str, max_len: int = 220) -> str:
    """HTML/işaret içermeyen düz metin özet (arayüz ozet'i metin gösteriyor)."""
    t = re.sub(r"\s+", " ", str(text or "")[:2000]).strip()
    return (t[:max_len].rstrip() + "…") if len(t) > max_len else t


def _read_full_text(row, st) -> str:
    """Tam metni txt dosyasından, yoksa CSV icerik_metin'den okur."""
    name = str(row.get("ozelge_no", "")).strip() or str(int(row["id"]))
    path = os.path.join(st["txt_dir"], so._safe_filename(name) + ".txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return str(row.get("icerik_metin", "") or "")


def _format_ozelge_result(hit: dict, df, rank: int) -> dict:
    """search_ozelge hit'ini GENÇ ÖZELGE arayüz şemasına çevirir."""
    idx = hit.get("df_idx")
    row = df.iloc[idx] if idx is not None and 0 <= idx < len(df) else {}
    row_get = lambda k, d="": str(row.get(k, d) or d)

    no = row_get("ozelge_no")
    baslik = row_get("baslik")
    konu_col = row_get("konu")
    konu_text = baslik or konu_col or "(Başlıksız özelge)"
    ozet_src = konu_col if (konu_col and konu_col != konu_text) else row_get("icerik_metin")
    il, daire = _il_daire_from_no(no)

    return {
        "id":         f"ozelge-{idx}",
        # ── Prototip (GENÇ ÖZELGE) şeması ──
        "no":         no,
        "tarih":      _to_ddmmyyyy(row_get("tarih")),
        "daire":      daire,
        "il":         il,
        "vergiTuru":  _vergi_turu(row),
        "konu":       konu_text,
        "ozet":       _plain_snippet(ozet_src),
        "etiketler":  _etiketler(row),
        "mevzuat":    _mevzuat_list(row),
        "ilgili":     [],
        "soru":       "",
        "cevap":      "",
        "kaydedildi": False,
        "df_idx":     int(idx) if idx is not None else -1,
        # ── Geriye dönük alanlar (eski UI uyumu) ──
        "type":       "Özelge",
        "badge":      "badge-ozelge",
        "baslik":     baslik,
        "source":     "Gelir İdaresi Başkanlığı",
        "score":      f"{hit.get('score', 0):.2f}",
    }


def _format_danistay_result(hit: dict, rank: int) -> dict:
    df_idx = hit.get("df_idx", rank - 1)
    return {
        "id":        f"danistay-{df_idx}",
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
        "df_idx":    df_idx,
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
    danistay_count = st.get("danistay_count", 0)  # PERF-01: yüklemede cache'lendi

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
            item["kaydedildi"] = item["id"] in st["saved_ids"]
            out.append(item)
        return {
            "query": q, "type": type,
            "results": out, "total": len(out),
            "mode": st["mode"] if bm25 else "BM25",
        }

    elif type == "danistay":
        pinecone = st["pinecone_index"] if bm25 else None
        model = st["embedding_model"] if bm25 else None
        hits = sd.search_danistay_top(query=q, n=top_n, pinecone_index=pinecone, model=model)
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
            "mode": "BM25 + Pinecone Hybrid (Danıştay)" if (pinecone and model) else "BM25 (Danıştay)",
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


@app.get("/api/newest")
def newest(top_n: int = Query(20, ge=1, le=50)):
    """Sorgusuz liste — tarihe göre en yeni özelgeler (açılış ekranı)."""
    st = _load_state()
    df = st["df"]
    tarih_norm = df["tarih"].astype(str).str.slice(0, 10)
    order = tarih_norm.sort_values(ascending=False, kind="mergesort").index[:top_n]
    out = []
    for rank, idx in enumerate(order, 1):
        item = _format_ozelge_result({"df_idx": int(idx), "score": 0.0}, df, rank)
        item["kaydedildi"] = item["id"] in st["saved_ids"]
        out.append(item)
    return {
        "query": "", "type": "ozelge",
        "results": out, "total": len(out),
        "mode": st["mode"],
    }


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

        full_text = _read_full_text(row, st)

        # "Talep" ve "Görüş" bölümlerini ayır
        baslik = str(row.get("baslik", "") or "")
        konu_col = str(row.get("konu", "") or "")
        if "Bu hususta Başkanlığımız görüşü" in full_text:
            parts = full_text.split("Bu hususta Başkanlığımız görüşü", 1)
            soru = parts[0].strip()
            cevap = ("Bu hususta Başkanlığımız görüşü" + parts[1]).strip()
        elif "İdarenin görüşü" in full_text:
            parts = full_text.split("İdarenin görüşü", 1)
            soru = parts[0].strip()
            cevap = ("İdarenin görüşü" + parts[1]).strip()
        else:
            cevap = full_text.strip()
            soru = (konu_col or baslik).strip()

        # Çoklu boş satırları paragraf ayracına indirge (arayüz \n\n ile böler)
        soru = re.sub(r"\n{3,}", "\n\n", soru or "")
        cevap = re.sub(r"\n{3,}", "\n\n", cevap or "")

        no = str(row.get("ozelge_no", "") or "")
        konu_text = baslik or konu_col or "(Başlıksız özelge)"
        il, daire = _il_daire_from_no(no)
        return {
            "id":         f"ozelge-{df_idx}",
            "no":         no,
            "tarih":      _to_ddmmyyyy(str(row.get("tarih", ""))),
            "daire":      daire,
            "il":         il,
            "vergiTuru":  _vergi_turu(row),
            "konu":       konu_text,
            "ozet":       _plain_snippet(konu_col or baslik, 240),
            "etiketler":  _etiketler(row),
            "mevzuat":    _mevzuat_list(row),
            "ilgili":     [],
            "soru":       (soru[:6000] if soru else ""),
            "cevap":      cevap[:30000],
            "kaydedildi": f"ozelge-{df_idx}" in st["saved_ids"],
            "df_idx":     df_idx,
            "url":        str(row.get("url", "") or ""),
            "baslik":     baslik,
        }

    elif type == "danistay":
        try:
            df_idx = int(idx)
        except ValueError:
            raise HTTPException(400, "Geçersiz idx")
        row = sd.get_danistay_row(df_idx)
        if row is None:
            raise HTTPException(404, "Danıştay kararı bulunamadı")

        full_text = re.sub(r"\n{3,}", "\n\n", str(row.get("karar_metni", "") or "")).strip()
        konu = str(row.get("konu", "") or "")
        baslik = str(row.get("baslik", "") or "")
        return {
            "id":         f"danistay-{df_idx}",
            "no":         f"E. {row.get('esas_no','')} K. {row.get('karar_no','')}".strip(),
            "tarih":      str(row.get("tarih", "") or "")[:10],
            "daire":      str(row.get("daire_kurul", "") or ""),
            "il":         "",
            "vergiTuru":  "",
            "konu":       baslik or konu or "(Danıştay VDDK kararı)",
            "ozet":       _plain_snippet(konu or full_text, 240),
            "etiketler":  [],
            "mevzuat":    [],
            "ilgili":     [],
            "soru":       (konu[:6000] if konu else ""),
            "cevap":      full_text[:30000],
            "kaydedildi": f"danistay-{df_idx}" in st["saved_ids"],
            "df_idx":     df_idx,
            "url":        str(row.get("url", "") or ""),
            "baslik":     baslik,
        }

    raise HTTPException(400, f"Geçersiz tip: {type}")


@app.get("/api/similar/{type}/{idx}")
def similar(type: str, idx: str, top_n: int = Query(5, ge=1, le=10)):
    """İlgili özelgeler — seçili kaydın başlık/konusuna anlamca en yakın diğer özelgeler.
    AI (Claude) çağrısı içermez; yalnızca BM25 + Pinecone benzerliği kullanır."""
    if type != "ozelge":
        return {"results": []}
    try:
        df_idx = int(idx)
    except ValueError:
        raise HTTPException(400, "Geçersiz idx")
    st = _load_state()
    if not 0 <= df_idx < len(st["df"]):
        raise HTTPException(404, "Özelge bulunamadı")

    row = st["df"].iloc[df_idx]
    q = str(row.get("baslik", "") or row.get("konu", "") or "").strip()
    if not q:
        return {"results": []}

    hits = so.search_top(
        st["bm25"], st["df"], q,
        n=top_n + 1,
        pinecone_index=st["pinecone_index"],
        model=st["embedding_model"],
        exact_match=False,
    )
    out = []
    for rank, h in enumerate(hits, 1):
        if h.get("df_idx") == df_idx:
            continue
        item = _format_ozelge_result(h, st["df"], rank)
        out.append({
            "id": item["id"], "no": item["no"], "konu": item["konu"],
            "tarih": item["tarih"], "df_idx": item["df_idx"],
        })
        if len(out) >= top_n:
            break
    return {"results": out}


@app.post("/api/summary/{type}/{idx}")
def summary(type: str, idx: str):
    """AI özet (Claude)."""
    if not sumz.is_ai_available():
        raise HTTPException(503, "ANTHROPIC_API_KEY tanımlı değil")

    st = _load_state()
    if type == "ozelge":
        try:
            df_idx = int(idx)
        except ValueError:
            raise HTTPException(400, "Geçersiz idx")
        if not 0 <= df_idx < len(st["df"]):
            raise HTTPException(404, "Özelge bulunamadı")
        metin = _read_full_text(st["df"].iloc[df_idx], st)
        try:
            ozet = sumz.summarize_one(metin)
        except Exception as e:
            raise HTTPException(500, f"Özetleme hatası: {e}")

        # summarize_one bir dict döndürür → arayüzde okunur düz metne çevir
        lehine = ""
        if isinstance(ozet, dict):
            lehine = ozet.get("mukellef_lehine", "")
            bolumler = []
            if ozet.get("ozet_olay"):    bolumler.append(f"Olayın Özeti: {ozet['ozet_olay']}")
            if ozet.get("ozet_gib"):     bolumler.append(f"İdarenin Görüşü: {ozet['ozet_gib']}")
            if ozet.get("ozet_dayanak"): bolumler.append(f"Dayanak Maddeler: {ozet['ozet_dayanak']}")
            text = "\n\n".join(bolumler) if bolumler else (ozet.get("error") or "Özet üretilemedi.")
        else:
            text = str(ozet)
        return {"ozet": text, "mukellef_lehine": lehine, "engine": "Claude"}

    raise HTTPException(400, f"Geçersiz tip: {type}")


@app.post("/api/ask/{type}/{idx}")
def ask(type: str, idx: str, payload: dict = Body(...)):
    """Belirli bir özelge hakkında AI'ya serbest soru sor."""
    question = (payload.get("question") or "").strip()
    if not question:
        raise HTTPException(400, "Soru gerekli")
    if not sumz.is_ai_available():
        raise HTTPException(503, "AI hizmeti (Claude/Ollama) aktif değil")
    if type != "ozelge":
        raise HTTPException(400, f"Geçersiz tip: {type}")

    st = _load_state()
    try:
        df_idx = int(idx)
    except ValueError:
        raise HTTPException(400, "Geçersiz idx")
    if not 0 <= df_idx < len(st["df"]):
        raise HTTPException(404, "Özelge bulunamadı")

    metin = _read_full_text(st["df"].iloc[df_idx], st)
    try:
        return {"answer": sumz.ask_ruling_question(metin, question)}
    except Exception as e:
        raise HTTPException(500, f"Yanıt hatası: {e}")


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
        _persist_saved_ids(saved)
        return {"id": item_id, "saved": False}
    else:
        saved.append(item_id)
        _persist_saved_ids(saved)
        return {"id": item_id, "saved": True}


@app.get("/api/saved")
def get_saved():
    """Kayıtlı özelgeleri tam obje olarak döndür (yeniden yükleme kalıcılığı)."""
    st = _load_state()
    df = st["df"]
    items = []
    for sid in st["saved_ids"]:
        if not sid.startswith("ozelge-"):
            continue
        try:
            df_idx = int(sid.split("-", 1)[1])
        except (ValueError, IndexError):
            continue
        if not 0 <= df_idx < len(df):
            continue
        item = _format_ozelge_result({"df_idx": df_idx, "score": 0.0}, df, 0)
        item["kaydedildi"] = True
        items.append(item)
    return {"ids": st["saved_ids"], "items": items}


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


@app.get("/legacy", response_class=HTMLResponse)
def legacy():
    """Önceki tasarım (lacivert kenar çubuğu) — aynı backend'i kullanır."""
    legacy_file = STATIC_DIR / "index.legacy.html"
    if not legacy_file.exists():
        raise HTTPException(404, "Eski arayüz bulunamadı")
    return FileResponse(legacy_file)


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
