"""
GİB Özelge Arama — MCP Sunucusu (stdio)
BM25 + Pinecone hibrit arama; search_ozelge.py üzerinden çalışır.
Claude Desktop ve diğer MCP uyumlu istemcilerle çalışır.
"""

from __future__ import annotations

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import json
import os
from typing import Any

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

# Proje kökünden import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search_ozelge as so  # noqa: E402

load_dotenv(override=True)

mcp = FastMCP(
    "GİB Özelge Arama",
    instructions=(
        "Gelir İdaresi Başkanlığı (GİB) özelgelerinde hibrit arama (BM25 + Pinecone). "
        "Önce search_gib_ozelge ile sorgula; tam metin için get_gib_ozelge_text kullan."
    ),
)

_engine: dict[str, Any] | None = None
_last_hits: list[dict[str, Any]] = []


def _load_engine() -> dict[str, Any]:
    global _engine
    if _engine is not None:
        return _engine

    csv_path = so._latest_csv()
    txt_dir = so._txt_dir_for(csv_path)
    df = so.pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
    pinecone_index, embedding_model = so.init_pinecone()
    bm25 = so.load_or_build(df, rebuild=False)

    _engine = {
        "csv_path": csv_path,
        "txt_dir": txt_dir,
        "df": df,
        "bm25": bm25,
        "pinecone_index": pinecone_index,
        "model": embedding_model,
        "mode": "BM25 + Pinecone Hybrid" if pinecone_index else "BM25",
        "count": len(df),
    }
    return _engine


def _format_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in hits:
        if r.get("score", 0) <= 0:
            continue
        out.append(
            {
                "rank": r["rank"],
                "score": r["score"],
                "ozelge_no": r.get("ozelge_no", ""),
                "tarih": r.get("tarih", ""),
                "baslik": r.get("baslik", ""),
                "konu": r.get("konu", ""),
                "source": r.get("source", ""),
                "df_idx": r.get("df_idx"),
            }
        )
    return out


@mcp.tool()
def gib_ozelge_status() -> str:
    """İndeks durumu: kayıt sayısı, CSV yolu, arama modu (BM25 / hibrit)."""
    eng = _load_engine()
    return json.dumps(
        {
            "kayit_sayisi": eng["count"],
            "csv": eng["csv_path"],
            "mod": eng["mode"],
            "pinecone": bool(eng["pinecone_index"]),
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def search_gib_ozelge(query: str, top_n: int = 10) -> str:
    """
    GİB özelgelerinde hukuki arama yapar (BM25 + isteğe bağlı Pinecone RRF).

    Args:
        query: Arama ifadesi (ör. 'kira stopaj', 'emsal değer')
        top_n: Döndürülecek sonuç sayısı (1–25, varsayılan 10)
    """
    global _last_hits
    query = (query or "").strip()
    if not query:
        return json.dumps({"hata": "Sorgu boş olamaz."}, ensure_ascii=False)

    top_n = max(1, min(int(top_n), 25))
    eng = _load_engine()
    raw = so.search_top(
        eng["bm25"],
        eng["df"],
        query,
        n=top_n,
        pinecone_index=eng["pinecone_index"],
        model=eng["model"],
    )
    _last_hits = _format_hits(raw)
    return json.dumps(
        {"sorgu": query, "mod": eng["mode"], "sonuc_sayisi": len(_last_hits), "sonuclar": _last_hits},
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def get_gib_ozelge_text(
    rank: int | None = None,
    ozelge_no: str | None = None,
    max_chars: int = 12000,
) -> str:
    """
    Özelge tam metnini döndürür.

    Args:
        rank: Son aramadaki sıra numarası (1 = en alakalı)
        ozelge_no: Özelge numarası (rank yerine kullanılabilir)
        max_chars: Metin üst sınırı (varsayılan 12000)
    """
    eng = _load_engine()
    df = eng["df"]
    txt_dir = eng["txt_dir"]
    max_chars = max(500, min(int(max_chars), 50000))

    df_idx: int | None = None
    meta: dict[str, Any] = {}

    if rank is not None:
        hit = next((h for h in _last_hits if h["rank"] == int(rank)), None)
        if not hit:
            return json.dumps(
                {"hata": f"Sıra {rank} bulunamadı. Önce search_gib_ozelge çalıştırın."},
                ensure_ascii=False,
            )
        df_idx = hit["df_idx"]
        meta = hit
    elif ozelge_no:
        key = str(ozelge_no).strip()
        mask = df["ozelge_no"].astype(str).str.strip() == key
        if not mask.any():
            return json.dumps({"hata": f"Özelge bulunamadı: {key}"}, ensure_ascii=False)
        df_idx = int(df[mask].index[0])
        row = df.iloc[df_idx]
        meta = {
            "ozelge_no": str(row.get("ozelge_no", "")),
            "tarih": str(row.get("tarih", ""))[:10],
            "baslik": str(row.get("baslik", "")),
            "konu": str(row.get("konu", "")),
        }
    else:
        return json.dumps(
            {"hata": "rank veya ozelge_no belirtin."},
            ensure_ascii=False,
        )

    row = df.iloc[df_idx]
    name = str(row.get("ozelge_no", "")).strip()
    if not name or name == "nan":
        name = str(int(row["id"]))
    path = os.path.join(txt_dir, so._safe_filename(name) + ".txt")

    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            metin = fh.read()
    else:
        metin = str(row.get("icerik_metin", "") or "")

    if len(metin) > max_chars:
        metin = metin[:max_chars] + "\n\n[... metin kısaltıldı ...]"

    return json.dumps(
        {**meta, "df_idx": df_idx, "metin": metin},
        ensure_ascii=False,
        indent=2,
    )


# ── Yeni Gelişmiş Araçlar (Advanced Tools) ───────────────────────────────────

_mevzuat_map: dict[str, Any] | None = None


def _load_mevzuat_map() -> dict[str, Any]:
    global _mevzuat_map
    if _mevzuat_map is not None:
        return _mevzuat_map

    import mevzuat_mapper as mm
    map_path = mm.MAP_FILE
    if os.path.exists(map_path):
        try:
            with open(map_path, encoding="utf-8") as f:
                _mevzuat_map = json.load(f)
        except Exception:
            _mevzuat_map = None
    
    if _mevzuat_map is None:
        _mevzuat_map = {
            "kanunlar": {},
            "maddeler": {},
            "ozelge_ref": {},
            "meta": {
                "toplam_ozelge": 0,
                "haritalanan_ozelge": 0,
                "kanun_sayisi": 0,
                "madde_sayisi": 0,
            }
        }
    return _mevzuat_map


@mcp.tool()
def ai_rewrite_query(query: str) -> str:
    """
    Kullanıcının doğal dildeki arama sorgusunu, vergi hukuku terimleriyle zenginleştirerek
    BM25 ve Pinecone aramasında daha yüksek isabet oranı sağlayacak şekilde yeniden yazar.

    Args:
        query: Doğal dilde arama ifadesi (örn. 'evimi satınca vergi öder miyim')
    """
    import summarizer as sumz
    if not sumz.is_ai_available():
        return json.dumps({
            "hata": "GEMINI_API_KEY tanımlanmamış. Bu aracı kullanmak için .env dosyasına geçerli bir API anahtarı ekleyin.",
            "orjinal_sorgu": query
        }, ensure_ascii=False)

    rewritten = sumz.ai_rewrite_query(query)
    return json.dumps({
        "orjinal_sorgu": query,
        "yeniden_yazilan_sorgu": rewritten
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def search_newest_gib_ozelge(query: str, pool: int = 20, top: int = 3) -> str:
    """
    Özelgelerde en alakalı sonuçları bulur ve bunları kronolojik olarak (en yeni tarih önce) sıralar.

    Args:
        query: Arama sorgusu (örn. 'kira stopajı', 'emsal bedel')
        pool: BM25/semantik arama ile çekilecek başlangıç havuz boyutu (varsayılan 20)
        top: Döndürülecek en yeni ve en alakalı sonuç sayısı (varsayılan 3)
    """
    import pandas as pd

    pool = max(5, int(pool))
    top = max(1, min(int(top), 25))
    eng = _load_engine()

    raw = so.search_top(
        eng["bm25"], eng["df"], query, n=pool,
        pinecone_index=eng["pinecone_index"], model=eng["model"],
    )

    for r in raw:
        idx = r.get("df_idx")
        if idx is not None and 0 <= idx < len(eng["df"]):
            r["_tarih"] = str(eng["df"].iloc[idx].get("tarih", "") or "")[:10]
        else:
            r["_tarih"] = ""

    raw.sort(key=lambda r: r.get("_tarih", ""), reverse=True)
    selected = raw[:top]

    global _last_hits
    _last_hits = []
    sonuclar = []
    for r_idx, r in enumerate(selected, 1):
        entry = {
            "rank": r_idx,
            "score": r.get("score", 0),
            "ozelge_no": r.get("ozelge_no", ""),
            "tarih": r.get("_tarih", ""),
            "baslik": r.get("baslik", ""),
            "konu": r.get("konu", ""),
            "source": r.get("source", ""),
            "df_idx": r.get("df_idx"),
        }
        _last_hits.append(entry)
        sonuclar.append(entry)

    return json.dumps({
        "sorgu": query,
        "mod": eng["mode"],
        "havuz": pool,
        "sonuc_sayisi": len(sonuclar),
        "sonuclar": sonuclar,
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def search_gib_ozelge_by_law(kanun_no: str, madde: str | None = None, top_n: int = 10) -> str:
    """
    Belirli bir Kanun numarasına (örn. '213', '3065') veya kanun adına (örn. 'VUK', 'KDV', 'GVK') 
    ve madde numarasına (örn. '11', 'mükerrer 257') göre özelgeleri arar.

    Args:
        kanun_no: Kanun no veya adı (örn. 'VUK', '213', 'KDV', '3065')
        madde: Madde numarası (örn. '11', 'mükerrer 257', 'geçici 1')
        top_n: Döndürülecek en fazla sonuç sayısı (varsayılan 10, kronolojik sıralı)
    """
    import pandas as pd
    import mevzuat_mapper as mm
    
    mv_map = _load_mevzuat_map()
    maddeler = mv_map.get("maddeler", {})
    
    k_clean = str(kanun_no).strip().upper()
    resolved_k_no = mm.KANUN_ALIASES.get(k_clean, k_clean)
    
    matched_idx: list[int] = []
    
    if madde:
        madde_clean = mm._normalize_madde(madde)
        exact_key = f"{resolved_k_no}-{madde_clean}"
        if exact_key in maddeler:
            matched_idx = maddeler[exact_key].get("ozelge_idx", [])
        else:
            # Kısmi eşleşme ile tarama
            prefix = f"{resolved_k_no}-"
            for k_key, v_val in maddeler.items():
                if k_key.startswith(prefix) and madde_clean in k_key:
                    matched_idx.extend(v_val.get("ozelge_idx", []))
            seen_idx = set()
            matched_idx = [x for x in matched_idx if not (x in seen_idx or seen_idx.add(x))]
    else:
        # Belirli madde yoksa bu kanunun geçtiği tüm maddelerin indekslerini topla
        prefix = f"{resolved_k_no}-"
        for k_key, v_val in maddeler.items():
            if k_key.startswith(prefix):
                matched_idx.extend(v_val.get("ozelge_idx", []))
        seen_idx = set()
        matched_idx = [x for x in matched_idx if not (x in seen_idx or seen_idx.add(x))]

    eng = _load_engine()
    df = eng["df"]
    
    valid_idx = [int(i) for i in matched_idx if 0 <= int(i) < len(df)]
    if not valid_idx:
        return json.dumps({
            "hata": f"Mevzuat referansına uygun özelge bulunamadı: Kanun {kanun_no} ({resolved_k_no}), Madde {madde or ''}"
        }, ensure_ascii=False)

    subset = df.iloc[valid_idx].copy()
    subset["tarih_dt"] = pd.to_datetime(subset["tarih"], errors="coerce")
    subset = subset.sort_values(by="tarih_dt", ascending=False)
    
    top_n = max(1, min(int(top_n), 50))
    selected_subset = subset.head(top_n)
    
    sonuclar = []
    for r_idx, (idx, row) in enumerate(selected_subset.iterrows(), 1):
        sonuclar.append({
            "rank": r_idx,
            "df_idx": int(idx),
            "ozelge_no": str(row.get("ozelge_no", "") or "").strip(),
            "tarih": str(row.get("tarih", "") or "")[:10],
            "baslik": str(row.get("baslik", "") or "").strip(),
            "konu": str(row.get("konu", "") or "").strip(),
            "source": "mevzuat_map"
        })

    # Son aramayı _last_hits olarak sakla (rank ile erişim için)
    global _last_hits
    _last_hits = []
    for r in sonuclar:
        _last_hits.append({
            "rank": r["rank"],
            "score": 100.0,
            "ozelge_no": r["ozelge_no"],
            "tarih": r["tarih"],
            "baslik": r["baslik"],
            "konu": r["konu"],
            "source": "mevzuat_map",
            "df_idx": r["df_idx"]
        })
        
    return json.dumps({
        "kanun_no": resolved_k_no,
        "madde": madde or "tümü",
        "toplam_eslesme": len(valid_idx),
        "dondurulen_sayi": len(sonuclar),
        "sonuclar": sonuclar
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def summarize_gib_ozelge(rank: int | None = None, ozelge_no: str | None = None) -> str:
    """
    Belirli bir özelgeyi Gemini AI kullanarak hukuki açıdan özetler (Olay, GİB Görüşü, Dayanaklar, Mükellef Lehine).

    Args:
        rank: Son aramadaki sıra numarası (örn. 1)
        ozelge_no: Özelge numarası (rank yoksa doğrudan numara ile arama için)
    """
    eng = _load_engine()
    df = eng["df"]
    txt_dir = eng["txt_dir"]

    df_idx: int | None = None
    meta: dict[str, Any] = {}

    if rank is not None:
        hit = next((h for h in _last_hits if h["rank"] == int(rank)), None)
        if not hit:
            return json.dumps(
                {"hata": f"Sıra {rank} bulunamadı. Önce arama yapın."},
                ensure_ascii=False,
            )
        df_idx = hit["df_idx"]
        meta = hit
    elif ozelge_no:
        key = str(ozelge_no).strip()
        mask = df["ozelge_no"].astype(str).str.strip() == key
        if not mask.any():
            return json.dumps({"hata": f"Özelge bulunamadı: {key}"}, ensure_ascii=False)
        df_idx = int(df[mask].index[0])
        row = df.iloc[df_idx]
        meta = {
            "ozelge_no": str(row.get("ozelge_no", "")),
            "tarih": str(row.get("tarih", ""))[:10],
            "baslik": str(row.get("baslik", "")),
            "konu": str(row.get("konu", "")),
        }
    else:
        return json.dumps(
            {"hata": "rank veya ozelge_no belirtin."},
            ensure_ascii=False,
        )

    row = df.iloc[df_idx]
    name = str(row.get("ozelge_no", "")).strip()
    if not name or name == "nan":
        name = str(int(row["id"]))
    path = os.path.join(txt_dir, so._safe_filename(name) + ".txt")

    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            metin = fh.read()
    else:
        metin = str(row.get("icerik_metin", "") or "")

    import summarizer as sumz
    if not sumz.is_ai_available():
        return json.dumps({
            "hata": "GEMINI_API_KEY tanımlanmamış. Özetleme için .env dosyasına geçerli bir API anahtarı ekleyin."
        }, ensure_ascii=False)

    ozet = sumz.summarize_one(metin)
    return json.dumps({**meta, "df_idx": df_idx, "ozet": ozet}, ensure_ascii=False, indent=2)


@mcp.tool()
def generate_gib_ozelge_report(question: str, query: str | None = None, top_n: int = 5) -> str:
    """
    Kullanıcının sorduğu hukuki soruya yönelik, en alakalı özelgeleri analiz ederek kapsamlı bir 
    Vergi Hukuku Araştırma Raporu (Hukuki Özet, Mevzuat, Emsaller, Kronoloji, Risk Analizi) hazırlar.

    Args:
        question: Detaylı hukuki araştırma sorusu (örn. 'kentsel dönüşümde tapu harcı istisnası nasıl uygulanır?')
        query: Emsal özelge bulmak için kullanılacak anahtar kelimeler (boş bırakılırsa sorudan türetilir)
        top_n: Rapor analizinde kullanılacak emsal özelge sayısı (varsayılan 5)
    """
    search_q = (query or question or "").strip()
    if not search_q:
        return "Hata: Soru veya arama sorgusu boş olamaz."

    import summarizer as sumz
    if not sumz.is_ai_available():
        return "Hata: GEMINI_API_KEY tanımlanmamış. Raporlama için .env dosyasına geçerli bir API anahtarı ekleyin."

    top_n = max(1, min(int(top_n), 10))
    eng = _load_engine()
    
    raw = so.search_top(
        eng["bm25"],
        eng["df"],
        search_q,
        n=top_n,
        pinecone_index=eng["pinecone_index"],
        model=eng["model"],
    )

    if not raw:
        return f"Sorgu için emsal özelge bulunamadı: {search_q}"

    context_lines = []
    for hit in raw:
        idx = hit.get("df_idx")
        if idx is None:
            continue
        row = eng["df"].iloc[int(idx)]
        
        name = str(row.get("ozelge_no", "")).strip()
        if not name or name == "nan":
            name = str(int(row["id"]))
        path = os.path.join(eng["txt_dir"], so._safe_filename(name) + ".txt")

        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                metin = fh.read()
        else:
            metin = str(row.get("icerik_metin", "") or "")
            
        context_lines.append(
            f"=== ÖZELGE NO: {row.get('ozelge_no', '')} ===\n"
            f"Tarih: {row.get('tarih', '')}\n"
            f"Konu: {row.get('konu', '')}\n"
            f"İçerik:\n{metin[:8000]}\n"
        )
        
    context_block = "\n\n".join(context_lines)
    report = sumz.generate_report(question, context_block, len(raw))
    return report


@mcp.tool()
def ask_question_on_ruling(question: str, ozelge_no: str | None = None, rank: int | None = None) -> str:
    """
    Belirli bir özelge hakkında (konusu, idarenin gerekçesi, şartları vb.) spesifik sorular sorulmasını sağlar.

    Args:
        question: Özelgeye sorulacak soru (örn. 'Gayrimenkulün 2 yıl aktifte kalma şartı aranmış mı?')
        ozelge_no: Özelge numarası
        rank: Son aramadaki sıra numarası
    """
    eng = _load_engine()
    df = eng["df"]
    txt_dir = eng["txt_dir"]

    df_idx: int | None = None

    if rank is not None:
        hit = next((h for h in _last_hits if h["rank"] == int(rank)), None)
        if not hit:
            return f"Hata: Sıra {rank} bulunamadı. Önce arama yapın."
        df_idx = hit["df_idx"]
    elif ozelge_no:
        key = str(ozelge_no).strip()
        mask = df["ozelge_no"].astype(str).str.strip() == key
        if not mask.any():
            return f"Hata: Özelge bulunamadı: {key}"
        df_idx = int(df[mask].index[0])
    else:
        return "Hata: rank veya ozelge_no belirtin."

    row = df.iloc[df_idx]
    name = str(row.get("ozelge_no", "")).strip()
    if not name or name == "nan":
        name = str(int(row["id"]))
    path = os.path.join(txt_dir, so._safe_filename(name) + ".txt")

    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            metin = fh.read()
    else:
        metin = str(row.get("icerik_metin", "") or "")

    import summarizer as sumz
    if not sumz.is_ai_available():
        return "Hata: GEMINI_API_KEY tanımlanmamış. .env dosyasına geçerli bir API anahtarı ekleyin."

    return sumz.ask_ruling_question(metin, question)


@mcp.tool()
def generate_legal_document(doc_type: str, ozelge_no: str | None = None, rank: int | None = None) -> str:
    """
    Belirli bir özelgeyi yasal emsal alarak dilekçe veya mütalaa taslağı hazırlar.

    Args:
        doc_type: Belge türü: 'duzeltme' (VUK 116 düzeltme dilekçesi), 'dava' (Mahkeme dava dilekçesi), 'mutalaa' (Hukuki mütalaa)
        ozelge_no: Özelge numarası
        rank: Son aramadaki sıra numarası
    """
    doc_type = str(doc_type).strip().lower()
    if doc_type not in ("duzeltme", "dava", "mutalaa"):
        return "Hata: Geçersiz doc_type. Şunlardan biri olmalı: 'duzeltme', 'dava', 'mutalaa'."

    eng = _load_engine()
    df = eng["df"]
    txt_dir = eng["txt_dir"]

    df_idx: int | None = None

    if rank is not None:
        hit = next((h for h in _last_hits if h["rank"] == int(rank)), None)
        if not hit:
            return f"Hata: Sıra {rank} bulunamadı. Önce arama yapın."
        df_idx = hit["df_idx"]
    elif ozelge_no:
        key = str(ozelge_no).strip()
        mask = df["ozelge_no"].astype(str).str.strip() == key
        if not mask.any():
            return f"Hata: Özelge bulunamadı: {key}"
        df_idx = int(df[mask].index[0])
    else:
        return "Hata: rank veya ozelge_no belirtin."

    row = df.iloc[df_idx]
    name = str(row.get("ozelge_no", "")).strip()
    if not name or name == "nan":
        name = str(int(row["id"]))
    path = os.path.join(txt_dir, so._safe_filename(name) + ".txt")

    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            metin = fh.read()
    else:
        metin = str(row.get("icerik_metin", "") or "")

    import summarizer as sumz
    if not sumz.is_ai_available():
        return "Hata: GEMINI_API_KEY tanımlanmamış. .env dosyasına geçerli bir API anahtarı ekleyin."

    return sumz.generate_legal_document(metin, doc_type)


# ── Yeni Gelişmiş Kaynaklar ve Yönetim Araçları (Resources & Saved Tools) ─────

NOTES_FILE = os.path.join(so.OUTPUT_DIR, "notes.json")
SAVED_FILE = os.path.join(so.OUTPUT_DIR, "saved.json")
HISTORY_FILE = os.path.join(so.OUTPUT_DIR, "interactions.jsonl")


def _load_notes() -> dict[str, str]:
    try:
        if os.path.exists(NOTES_FILE):
            with open(NOTES_FILE, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def _save_notes(notes: dict[str, str]) -> None:
    os.makedirs(so.OUTPUT_DIR, exist_ok=True)
    with open(NOTES_FILE, "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=2)


def _load_saved() -> list[str]:
    try:
        if os.path.exists(SAVED_FILE):
            with open(SAVED_FILE, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return []


def _save_saved(saved: list[str]) -> None:
    os.makedirs(so.OUTPUT_DIR, exist_ok=True)
    with open(SAVED_FILE, "w", encoding="utf-8") as f:
        json.dump(saved, f, ensure_ascii=False, indent=2)


def _log_history(query: str, df_idx: int, rank: int, score: float, action: str) -> None:
    import time
    os.makedirs(so.OUTPUT_DIR, exist_ok=True)
    entry = {
        "ts": time.time(),
        "query": query,
        "df_idx": int(df_idx),
        "rank": int(rank),
        "action": action,
        "score": float(score),
    }
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@mcp.resource("gib-ozelge://ruling/{ozelge_no}")
def get_ruling_resource(ozelge_no: str) -> str:
    """Belirli bir özelgenin tam metnini ve meta verilerini döndürür."""
    return get_gib_ozelge_text(ozelge_no=ozelge_no)


@mcp.resource("saved://rulings")
def get_saved_rulings_resource() -> str:
    """Kaydedilen özelgelerin ve notların listesini döndürür."""
    saved_ids = _load_saved()
    notes = _load_notes()
    
    eng = _load_engine()
    df = eng["df"]
    
    out = []
    for sid in saved_ids:
        try:
            val = int(sid)
            mask = df["id"] == val
        except ValueError:
            mask = df["ozelge_no"].astype(str).str.strip() == str(sid).strip()
            
        if mask.any():
            row = df[mask].iloc[0]
            out.append({
                "id": str(row.get("id", "")),
                "ozelge_no": str(row.get("ozelge_no", "")).strip(),
                "tarih": str(row.get("tarih", ""))[:10],
                "baslik": str(row.get("baslik", "")).strip(),
                "konu": str(row.get("konu", "")).strip(),
                "not": notes.get(str(row.get("id")), notes.get(str(row.get("ozelge_no")), ""))
            })
    return json.dumps(out, ensure_ascii=False, indent=2)


@mcp.resource("saved://search_history")
def get_search_history_resource() -> str:
    """Kullanıcının geçmiş arama ve etkileşim geçmişini (interactions.jsonl) döndürür."""
    out = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        out.append(json.loads(line))
        except Exception:
            pass
    return json.dumps(out[::-1][:100], ensure_ascii=False, indent=2)


@mcp.resource("mevzuat://laws")
def get_mevzuat_laws_resource() -> str:
    """Sistemdeki haritalanmış tüm vergi kanunlarının listesini döndürür."""
    mv_map = _load_mevzuat_map()
    kanunlar = mv_map.get("kanunlar", {})
    out = sorted(
        kanunlar.values(),
        key=lambda x: x.get("ozelge_sayisi", 0),
        reverse=True
    )
    return json.dumps(out, ensure_ascii=False, indent=2)


@mcp.resource("mevzuat://law/{kanun_no}")
def get_mevzuat_law_resource(kanun_no: str) -> str:
    """Belirli bir kanuna ait maddeleri ve referans özelge özetlerini döndürür."""
    mv_map = _load_mevzuat_map()
    kanunlar = mv_map.get("kanunlar", {})
    maddeler = mv_map.get("maddeler", {})
    
    k_clean = str(kanun_no).strip().upper()
    import mevzuat_mapper as mm
    resolved_k_no = mm.KANUN_ALIASES.get(k_clean, k_clean)
    
    kanun_info = kanunlar.get(resolved_k_no, {"no": resolved_k_no, "ad": "Bilinmeyen Kanun", "ozelge_sayisi": 0, "ornek_ozelgeler": []})
    
    law_maddeler = []
    prefix = f"{resolved_k_no}-"
    for mkey, minfo in maddeler.items():
        if mkey.startswith(prefix):
            law_maddeler.append(minfo)
            
    law_maddeler.sort(key=lambda x: x.get("ozelge_sayisi", 0), reverse=True)
    
    return json.dumps({
        "kanun": kanun_info,
        "maddeler": law_maddeler
    }, ensure_ascii=False, indent=2)


@mcp.resource("mevzuat://law/{kanun_no}/article/{madde}")
def get_mevzuat_article_resource(kanun_no: str, madde: str) -> str:
    """Belirli bir kanun maddesi altındaki en alakalı özelgeleri döndürür."""
    return search_gib_ozelge_by_law(kanun_no=kanun_no, madde=madde, top_n=25)


@mcp.tool()
def list_saved_gib_ozelges() -> str:
    """
    Kullanıcının kaydettiği tüm GİB özelgelerini ve bu özelgelere eklediği özel notları listeler.
    """
    return get_saved_rulings_resource()


@mcp.tool()
def save_gib_ozelge(ozelge_no: str, note: str = "") -> str:
    """
    Belirli bir özelgeyi (numarası veya ID'si ile) kaydedilenler listesine ekler ve isteğe bağlı not yazar.

    Args:
        ozelge_no: Özelge numarası (örn: 'VUK-213-45') veya özelge veritabanı ID'si.
        note: Özelgeye iliştirilmek istenen açıklama veya not.
    """
    key = str(ozelge_no).strip()
    if not key:
        return json.dumps({"hata": "Özelge numarası boş olamaz."}, ensure_ascii=False)
        
    eng = _load_engine()
    df = eng["df"]
    
    try:
        val = int(key)
        mask = (df["id"] == val) | (df["ozelge_no"].astype(str).str.strip() == key)
    except ValueError:
        mask = df["ozelge_no"].astype(str).str.strip() == key
        
    if not mask.any():
        return json.dumps({"hata": f"Özelge veritabanında bulunamadı: {key}"}, ensure_ascii=False)
        
    row = df[mask].iloc[0]
    oid = str(row["id"])
    
    saved_ids = _load_saved()
    if oid not in saved_ids:
        saved_ids.append(oid)
        _save_saved(saved_ids)
        
    if note:
        notes = _load_notes()
        notes[oid] = note.strip()
        _save_notes(notes)
        
    return json.dumps({
        "durum": "başarılı",
        "mesaj": f"Özelge {row.get('ozelge_no', oid)} kaydedildi.",
        "id": oid,
        "not": note
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def delete_saved_gib_ozelge(ozelge_no: str) -> str:
    """
    Belirli bir özelgeyi kaydedilenler listesinden ve ilişkili notlarından siler.

    Args:
        ozelge_no: Silinecek özelge numarası veya ID'si.
    """
    key = str(ozelge_no).strip()
    if not key:
        return json.dumps({"hata": "Özelge numarası boş olamaz."}, ensure_ascii=False)
        
    eng = _load_engine()
    df = eng["df"]
    
    try:
        val = int(key)
        mask = (df["id"] == val) | (df["ozelge_no"].astype(str).str.strip() == key)
    except ValueError:
        mask = df["ozelge_no"].astype(str).str.strip() == key
        
    if not mask.any():
        return json.dumps({"hata": f"Özelge veritabanında bulunamadı: {key}"}, ensure_ascii=False)
        
    row = df[mask].iloc[0]
    oid = str(row["id"])
    
    saved_ids = _load_saved()
    notes = _load_notes()
    
    updated = False
    if oid in saved_ids:
        saved_ids.remove(oid)
        _save_saved(saved_ids)
        updated = True
        
    if oid in notes:
        del notes[oid]
        _save_notes(notes)
        updated = True
        
    if updated:
        return json.dumps({
            "durum": "başarılı",
            "mesaj": f"Özelge {row.get('ozelge_no', oid)} kaydedilenlerden silindi."
        }, ensure_ascii=False, indent=2)
    else:
        return json.dumps({
            "durum": "bilgi",
            "mesaj": "Özelge zaten kayıtlılar listesinde bulunmuyordu."
        }, ensure_ascii=False, indent=2)


@mcp.tool()
def log_gib_ozelge_action(query: str, df_idx: int, rank: int, score: float, action: str) -> str:
    """
    AI modelinin yaptığı özelge açma (open) veya kaydetme (save) gibi işlemlerin logunu 
    Streamlit arayüzü ile senkronize etmek için interactions.jsonl dosyasına kaydeder.

    Args:
        query: Aramada kullanılan anahtar kelimeler / sorgu
        df_idx: Özelgenin veri setindeki satır indeksi (df_idx)
        rank: Aramadaki sıra derecesi (1-based, 0 ise doğrudan eylem)
        score: Arama alaka skoru
        action: Eylem türü ('open' veya 'save')
    """
    action = str(action).strip().lower()
    if action not in ("open", "save"):
        return json.dumps({"hata": "Eylem 'open' veya 'save' olmalıdır."}, ensure_ascii=False)
        
    try:
        _log_history(query=query, df_idx=df_idx, rank=rank, score=score, action=action)
        return json.dumps({
            "durum": "başarılı",
            "mesaj": f"'{action}' eylemi başarıyla kaydedildi."
        }, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"hata": f"Eylem kaydedilemedi: {e}"}, ensure_ascii=False)


@mcp.tool()
def search_academic_literature(query: str, top_n: int = 10) -> str:
    """
    Pinecone üzerindeki akademik veritabanında (DergiPark makaleleri ve YÖKTez tezleri) 
    vergi hukuku konularını semantik olarak arar.

    Args:
        query: Akademik arama sorgusu (örn: 'peçeleme sözleşmesi', 'transfer fiyatlandırması')
        top_n: Döndürülecek en fazla makale/tez sayısı (varsayılan 10)
    """
    query = (query or "").strip()
    if not query:
        return json.dumps({"hata": "Sorgu boş olamaz."}, ensure_ascii=False)
        
    top_n = max(1, min(int(top_n), 25))
    eng = _load_engine()
    
    pinecone_index = eng["pinecone_index"]
    model = eng["model"]
    
    if not pinecone_index or not model:
        return json.dumps({
            "hata": "Pinecone veya Embedding modeli yüklenemedi. Bu aracı kullanmak için .env dosyasında PINECONE_API_KEY tanımlı olmalıdır."
        }, ensure_ascii=False)
        
    try:
        vec = model.encode(query, convert_to_tensor=False).tolist()
        results = pinecone_index.query(
            vector=vec, top_k=top_n, include_metadata=True,
            filter={"is_academic": True}
        )
        
        out = []
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            out.append({
                "id": match.get("id", ""),
                "score": match.get("score", 0),
                "source": meta.get("source", ""),
                "title": meta.get("title", ""),
                "abstract": meta.get("abstract", ""),
                "authors": meta.get("authors", ""),
                "year": meta.get("year", ""),
                "journal": meta.get("journal", ""),
                "doi": meta.get("doi", ""),
                "url": meta.get("url", ""),
                "university": meta.get("university", ""),
                "department": meta.get("department", ""),
                "advisor": meta.get("advisor", ""),
                "tez_no": meta.get("tez_no", ""),
                "tez_type": meta.get("tez_type", ""),
            })
            
        return json.dumps({
            "sorgu": query,
            "sonuc_sayisi": len(out),
            "sonuclar": out
        }, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"hata": f"Akademik arama hatası: {e}"}, ensure_ascii=False)


@mcp.tool()
def search_danistay_decisions(query: str, top_n: int = 10) -> str:
    """
    Yerel veritabanında taranmış Danıştay kararlarında BM25 araması yapar.

    Args:
        query: Hukuki sorgu (örn: 'devamlılık unsuru', 'Gayrimenkul satış kazancı')
        top_n: En fazla kaç karar getirilsin (varsayılan 10)
    """
    import search_danistay as sd
    query = (query or "").strip()
    if not query:
        return json.dumps({"hata": "Sorgu boş olamaz."}, ensure_ascii=False)
        
    top_n = max(1, min(int(top_n), 25))
    results = sd.search_danistay_top(query=query, n=top_n)
    
    # Karar metinlerini kısaltarak gönder (bağlam sınırına takılmamak için)
    clean_results = []
    for r in results:
        metin = r.pop("karar_metni", "")
        r["karar_metni_ozet"] = metin[:2500] + "\n[... devamı var ...]" if len(metin) > 2500 else metin
        clean_results.append(r)
        
    return json.dumps({
        "sorgu": query,
        "sonuc_sayisi": len(clean_results),
        "sonuclar": clean_results
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def rewrite_danistay_query(query: str, use_claude: bool = False) -> str:
    """
    Günlük Türkçe arama sorgusunu Danıştay VDDK kararlarında kullanılan hukuki terminolojiye
    dönüştürür. Kural tabanlı (hızlı, yerel) veya isteğe bağlı Claude AI ile çalışır.

    Örnek: 'inşaatçıyım ev sattım vergi istiyorlar' → 'Müteahhitlik faaliyeti kapsamında
    taşınmaz satışının ticari kazanç yönünden vergilendirilmesi'

    Args:
        query: Dönüştürülecek doğal dil arama sorgusu
        use_claude: True ise Claude API kullanılır (daha detaylı ama yavaş); False ise kural tabanlı (hızlı)
    """
    query = (query or "").strip()
    if not query:
        return json.dumps({"hata": "Sorgu boş olamaz."}, ensure_ascii=False)

    import danistay_query_rewriter as dqr
    result = dqr.rewrite_query_detailed(query, use_claude=use_claude)
    return json.dumps({
        "orijinal_sorgu": result.original,
        "donusturulmus_sorgu": result.rewritten,
        "yontem": result.method,
        "degisti": result.changed,
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def crawl_and_index_danistay(query: str, limit: int = 10) -> str:
    """
    Belirtilen sorguyu canlı olarak Danıştay Karar Arama Portalından Selenium ile tarar,
    yerel CSV veritabanına ekler ve BM25 indeksini günceller.
    
    Not: Bu işlem sırasında tarayıcı açılacak ve varsa CAPTCHA doğrulamasını çözmeniz beklenecektir!

    Args:
        query: Danıştay'da aranacak uyuşmazlık konusu veya kelime grubu
        limit: Çekilecek maksimum karar sayısı (varsayılan 10)
    """
    import danistay_scraper as ds
    import search_danistay as sd
    
    query = (query or "").strip()
    if not query:
        return json.dumps({"hata": "Arama sorgusu boş olamaz."}, ensure_ascii=False)
        
    limit = max(1, min(int(limit), 20))
    YELLOW = "\033[93m"
    RESET = "\033[0m"
    print(f"\n{YELLOW}🌐 [MCP] Canlı Danıştay taraması başlatılıyor: '{query}'...{RESET}")
    
    try:
        df = ds.scrape_danistay(query=query, limit=limit)
        if not df.empty:
            # BM25 İndeksini güncelle
            sd.build_index(df)
            return json.dumps({
                "durum": "başarılı",
                "mesaj": f"'{query}' sorgusuna ait {len(df)} karar başarıyla kazındı ve indekslendi."
            }, ensure_ascii=False, indent=2)
        else:
            return json.dumps({"durum": "hata", "mesaj": "Karar kazınamadı veya kaydedilemedi."}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"durum": "hata", "mesaj": f"Tarama sırasında hata oluştu: {str(e)}"}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
