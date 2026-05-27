"""
GENÇ-ÖZELGE — GİB Özelge Hukuki Arama Motoru — Pinecone + BM25 Hybrid
"""

import glob
import html as html_lib
import json
import os
import pickle
import re
import logging

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

import config
import turkish_stem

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
    initial_sidebar_state="collapsed",
)

OUTPUT_DIR = config.OUTPUT_DIR
INDEX_FILE = config.INDEX_FILE
NOTES_FILE = config.NOTES_FILE
SAVED_FILE = config.SAVED_FILE
TOP_N_DEFAULT = config.TOP_N_DEFAULT
TOP_N_MAX     = config.TOP_N_MAX
RRF_K         = config.RRF_K

PINECONE_API_KEY    = config.PINECONE_API_KEY
PINECONE_INDEX_NAME = config.PINECONE_INDEX_NAME
PINECONE_HOST       = config.PINECONE_HOST
USE_PINECONE        = config.USE_PINECONE

# ── CSS — De Jure Tarzı Koyu Tema ────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_external_css() -> str:
    css_path = os.path.join(os.path.dirname(__file__), "styles.css")
    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            return f"<style>{f.read()}</style>"
    return ""

st.markdown(load_external_css(), unsafe_allow_html=True)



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
    """Sadece özelge vektörlerini ara (is_academic=True olanları hariç tut)."""
    if not pinecone_index:
        return []
    try:
        query_vector = embed_text(query, model)
        if not query_vector:
            return []
        # is_academic = True olanları HARİÇ tut (özelge araması)
        results = pinecone_index.query(
            vector=query_vector, top_k=top_k * 4, include_metadata=True,
            filter={"is_academic": {"$ne": True}},
        )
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


def search_academic(query: str, pinecone_index, model, top_k: int = 15) -> list:
    """Akademik içerikleri (DergiPark + YÖKTez) ara — metadata zaten Pinecone'da."""
    if not pinecone_index:
        return []
    try:
        qv = embed_text(query, model)
        if not qv:
            return []
        results = pinecone_index.query(
            vector=qv, top_k=top_k, include_metadata=True,
            filter={"is_academic": True},
        )
        out = []
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            out.append({
                "id":         match.get("id", ""),
                "score":      match.get("score", 0),
                "source":     meta.get("source", ""),
                "title":      meta.get("title", ""),
                "abstract":   meta.get("abstract", ""),
                "authors":    meta.get("authors", ""),
                "year":       meta.get("year", ""),
                # DergiPark
                "journal":    meta.get("journal", ""),
                "doi":        meta.get("doi", ""),
                "url":        meta.get("url", ""),
                # YÖKTez
                "university": meta.get("university", ""),
                "department": meta.get("department", ""),
                "advisor":    meta.get("advisor", ""),
                "tez_no":     meta.get("tez_no", ""),
                "tez_type":   meta.get("tez_type", ""),
            })
        return out
    except Exception as e:
        st.warning(f"Akademik arama hatası: {e}")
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
    except Exception as e:
        logging.getLogger(__name__).warning(f"Notlar yüklenirken hata oluştu: {e}")
    return {}

def save_notes_file(notes: dict):
    try:
        with open(NOTES_FILE, "w", encoding="utf-8") as f:
            json.dump(notes, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.getLogger(__name__).error(f"Not kaydedilemedi: {e}")
        st.warning(f"Not kaydedilemedi: {e}")

def load_saved() -> list:
    try:
        if os.path.exists(SAVED_FILE):
            with open(SAVED_FILE, encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        logging.getLogger(__name__).warning(f"Kayıtlı özelgeler yüklenirken hata oluştu: {e}")
    return []

def save_saved_file(saved: list):
    try:
        with open(SAVED_FILE, "w", encoding="utf-8") as f:
            json.dump(saved, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.getLogger(__name__).error(f"Kayıt dosyası güncellenemedi: {e}")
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

_MEVZUAT_RE = re.compile(r"\d+\s*sayılı", re.IGNORECASE)
_SECTION_HDR_RE = re.compile(
    r"KANUNU?\s+YÖNÜNDEN|VERGİ\w*\s+KANUNU|USUL\s+KANUNU|ÇİFTE\s+VERGİLENDİRME",
    re.IGNORECASE,
)
_SONUC_STARTERS = (
    "buna göre", "bu hüküm", "yukarıda yer alan", "bu açıklamalar",
    "sonuç olarak", "bu itibarla", "yukarıda yapılan",
)

def parse_sections(text: str) -> dict:
    empty = {"talep": "", "mevzuat": "", "sonuc": "", "diger": ""}
    if not text:
        return empty
    lines = [ln.rstrip() for ln in text.split("\n")]
    talep_start = None
    mevzuat_start = None
    sonuc_start = None

    for i, ln in enumerate(lines):
        low = ln.lower().strip()

        if talep_start is None and (
            "ilgide kayıtlı" in low or "özelge talep formu" in low
            or low.startswith("ilgi:") or ("tarafımıza" in low and "başvuru" in low)
        ):
            talep_start = i
            continue

        if talep_start is not None and mevzuat_start is None and i > talep_start:
            if _MEVZUAT_RE.search(low) or _SECTION_HDR_RE.search(ln):
                mevzuat_start = i

        if mevzuat_start is not None and i > mevzuat_start:
            if any(low.startswith(p) for p in _SONUC_STARTERS):
                sonuc_start = i

    s = dict(empty)
    if talep_start is None:
        s["diger"] = text.strip()
        return s

    if mevzuat_start is None:
        if sonuc_start and sonuc_start > talep_start:
            s["talep"] = "\n".join(lines[talep_start:sonuc_start]).strip()
            s["sonuc"] = "\n".join(lines[sonuc_start:]).strip()
        else:
            s["talep"] = "\n".join(lines[talep_start:]).strip()
        return s

    s["talep"] = "\n".join(lines[talep_start:mevzuat_start]).strip()
    if sonuc_start and sonuc_start > mevzuat_start:
        s["mevzuat"] = "\n".join(lines[mevzuat_start:sonuc_start]).strip()
        s["sonuc"]   = "\n".join(lines[sonuc_start:]).strip()
    else:
        s["mevzuat"] = "\n".join(lines[mevzuat_start:]).strip()

    if s["sonuc"]:
        cleaned = []
        for ln in s["sonuc"].split("\n"):
            stripped = ln.strip()
            if stripped.startswith("(") and len(stripped) < 6:
                break
            if "bu özelge" in ln.lower() and "dayanılarak" in ln.lower():
                break
            if "bilgi edinilmesini" in ln.lower() and "arz" in ln.lower():
                break
            cleaned.append(ln)
        s["sonuc"] = "\n".join(cleaned).strip()
    return s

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
    from summarizer import ai_rewrite_query as _rewrite
    return _rewrite(query)

def ollama_rewrite(query: str, results: list | None = None, dataframe=None) -> str:
    """Ollama ile sorguyu sonuç bağlamına göre düzelt."""
    from summarizer import ollama_rewrite_query
    context = ""
    if results and dataframe is not None:
        titles = []
        for r in results[:8]:
            try:
                row = dataframe.iloc[r["df_idx"]]
                t = str(row.get("baslik", "") or "")
                if t and t != "nan":
                    titles.append(t[:120])
            except Exception:
                pass
        if titles:
            context = "\n".join(f"- {t}" for t in titles)
    return ollama_rewrite_query(query, context)

def ollama_fix(text: str) -> str:
    """Ollama ile yazım/imla düzeltmesi."""
    from summarizer import ollama_fix_text
    return ollama_fix_text(text)

def deep_research(question: str, df: pd.DataFrame, bm25, pinecone_index, model) -> dict:
    """
    Derin Araştırma Modu — çok adımlı Gemini destekli analiz:
      1. Sorgu genişletme (Gemini)
      2. Çok yönlü arama (BM25 + Pinecone, birden fazla sorgu)
      3. Sonuçları toplama ve sıralama
      4. Yapılandırılmış rapor oluşturma (Gemini)
    """
    from summarizer import expand_query, generate_report

    # ── Adım 1: Sorgu analizi ve genişletme ──
    analysis = expand_query(question)

    kavramlar = analysis.get("kavramlar", [])
    kanunlar = analysis.get("kanunlar", [])
    extra_queries = analysis.get("genisletilmis_sorgular", [])

    # ── Adım 2: Çok yönlü arama ──
    all_queries = [question] + extra_queries[:3]
    seen_idx = set()
    collected = []

    for q in all_queries:
        hits = do_search(bm25, df, q, n=TOP_N_DEFAULT, pinecone_index=pinecone_index, model=model)
        for h in hits:
            idx = h["df_idx"]
            if idx not in seen_idx:
                seen_idx.add(idx)
                collected.append(h)

    collected.sort(key=lambda r: r.get("score", 0), reverse=True)
    top_results = collected[:20]

    # ── Adım 3: Sonuçlardan context hazırla ──
    context_parts = []
    for i, r in enumerate(top_results[:12], 1):
        row = df.iloc[r["df_idx"]]
        tarih = str(row.get("tarih", ""))[:10]
        no = str(row.get("ozelge_no", ""))
        baslik = str(row.get("baslik", ""))
        kanun = str(row.get("kanun_adi", ""))
        metin = str(row.get("icerik_metin", ""))[:1500]
        context_parts.append(
            f"[{i}] Tarih:{tarih} | No:{no} | Kanun:{kanun}\n"
            f"Başlık: {baslik}\n"
            f"Metin: {metin}\n"
        )
    context_block = "\n---\n".join(context_parts)

    # ── Adım 4: Yapılandırılmış rapor oluşturma ──
    report_text = generate_report(question, context_block, len(top_results[:12]))

    return {
        "question": question,
        "kavramlar": kavramlar,
        "kanunlar": kanunlar,
        "extra_queries": extra_queries,
        "results": top_results,
        "report": report_text,
    }


MEVZUAT_MAP_FILE = os.path.join(OUTPUT_DIR, "mevzuat_map.json")

def load_mevzuat_map() -> dict | None:
    try:
        if os.path.exists(MEVZUAT_MAP_FILE):
            with open(MEVZUAT_MAP_FILE, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None

def search_mevzuat(mmap: dict, query: str, df: pd.DataFrame) -> dict:
    if not mmap or not query.strip():
        return {"kanunlar": [], "maddeler": [], "ozelgeler": []}
    q = query.lower().strip()
    tokens = re.split(r"\s+", q)

    matched_kanunlar = []
    for kno, kinfo in mmap.get("kanunlar", {}).items():
        ad = kinfo.get("ad", "").lower()
        if q in ad or q in kno or any(t in ad for t in tokens if len(t) >= 3):
            matched_kanunlar.append(kinfo)
    matched_kanunlar.sort(key=lambda x: x.get("ozelge_sayisi", 0), reverse=True)

    matched_maddeler = []
    for mkey, minfo in mmap.get("maddeler", {}).items():
        madde = minfo.get("madde", "").lower()
        kanun_no = minfo.get("kanun_no", "")
        kanun_ad = mmap.get("kanunlar", {}).get(kanun_no, {}).get("ad", "").lower()
        if any(t in madde for t in tokens) or any(t in kanun_ad for t in tokens if len(t) >= 3):
            matched_maddeler.append({**minfo, "key": mkey, "kanun_ad": kanun_ad})
    matched_maddeler.sort(key=lambda x: x.get("ozelge_sayisi", 0), reverse=True)

    ozelge_idx_set = set()
    for k in matched_kanunlar[:5]:
        for idx in k.get("ornek_ozelgeler", []):
            ozelge_idx_set.add(idx)
    for m in matched_maddeler[:10]:
        for idx in m.get("ozelge_idx", [])[:10]:
            ozelge_idx_set.add(idx)

    ozelgeler = []
    for idx in sorted(ozelge_idx_set):
        if 0 <= idx < len(df):
            row = df.iloc[idx]
            ozelgeler.append({
                "df_idx": idx,
                "ozelge_no": str(row.get("ozelge_no", "") or ""),
                "tarih": str(row.get("tarih", "") or "")[:10],
                "baslik": str(row.get("baslik", "") or ""),
                "kanun_adi": str(row.get("kanun_adi", "") or ""),
                "ilgili_maddeler": str(row.get("ilgili_maddeler", "") or ""),
            })
    ozelgeler.sort(key=lambda x: x.get("tarih", ""), reverse=True)

    return {
        "kanunlar": matched_kanunlar[:10],
        "maddeler": matched_maddeler[:20],
        "ozelgeler": ozelgeler[:30],
    }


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
    """Noktalama işaretlerini ayırır, küçük harfe çevirir ve Türkçe eklerinden arındırılmış kökleri ekler."""
    raw_tokens = re.sub(r"[^\w\s]", " ", text.lower()).split()
    stems = []
    for t in raw_tokens:
        if len(t) >= 3:
            root = turkish_stem.get_root(t)
            if root and len(root) >= 2 and root != t:
                stems.append(root)
    return raw_tokens + stems

def check_exact_match(query: str, row: pd.Series) -> bool:
    """
    Sorgudaki tüm anlamlı kelimelerin (en az 2 karakterli) belgede geçmesini doğrular.
    Türkçe NLP stemming modülünü entegre ederek, kelimelerin köklerinin geçmesini yeterli görür (fuzzy/soft match).
    """
    def _normalize(s: str) -> str:
        return turkish_stem._normalize_tr(s)

    # Bağlaç ve yaygın stop word'leri filtrele
    stopwords = {"ve", "de", "da", "ki", "mu", "mü", "ile", "veya", "en", "bir", "cok", "ise", "icin", "gore"}
    words = re.sub(r"[^\w\s]", " ", query).split()
    terms = []
    for w in words:
        w_norm = _normalize(w)
        if len(w_norm) >= 2 and w_norm not in stopwords:
            # Hem orijinal hem de Türkçe kök halini ekle
            root = turkish_stem.get_root(w)
            root_norm = _normalize(root) if root else ""
            terms.append((w_norm, root_norm))

    if not terms:
        return True

    # Dokümanın tam metnini al ve normalize et
    baslik = str(row.get("baslik", "") or "")
    konu = str(row.get("konu", "") or "")
    metin = str(row.get("icerik_metin", "") or "")
    full_text = " ".join([baslik, konu, metin])
    norm_doc = _normalize(full_text)

    # Hukuki kısaltma eş anlamlıları
    abbreviation_maps = {
        "kdv": ["kdv", "katma", "deger", "verg"],
        "otv": ["otv", "ozel", "tuketim", "verg"],
        "vuk": ["vuk", "vergi", "usul", "kanun"],
        "mtv": ["mtv", "motorlu", "tasit", "verg"],
        "gvk": ["gvk", "gelir", "vergisi"],
        "kvk": ["kvk", "kurumlar", "vergisi"],
    }

    # Tüm terimlerin (veya yasal eşleniklerinin) varlığını kontrol et
    for w_norm, root_norm in terms:
        term_variations = {w_norm}
        if root_norm and len(root_norm) >= 2:
            term_variations.add(root_norm)

        # Kısaltma eş anlamlılarını ekle
        if w_norm in abbreviation_maps:
            term_variations.update(abbreviation_maps[w_norm])
        if root_norm in abbreviation_maps:
            term_variations.update(abbreviation_maps[root_norm])
        
        matched = False
        for var in term_variations:
            if var in norm_doc:
                matched = True
                break
        if not matched:
            return False

    return True



def get_favorability_distribution(results: list, df: pd.DataFrame, ai_cache: dict) -> tuple[int, int, int]:
    """Her özelgenin mükellef lehine/aleyhine/görüş dağılımını hızlı bir sezgisel yöntemle hesaplar."""
    lehine = 0
    aleyhine = 0
    gorus = 0
    for r in results:
        oid = str(r["id"])
        if oid in ai_cache:
            val = ai_cache[oid].get("mukellef_lehine", "belirsiz")
        else:
            try:
                row = df.iloc[r["df_idx"]]
                text = " ".join([
                    str(row.get("baslik", "") or ""),
                    str(row.get("konu", "") or ""),
                    str(row.get("icerik_metin", "") or "")
                ]).lower()
                
                # Sık kullanılan olumsuz ve olumlu kalıplar
                neg_indicators = [
                    "mümkün bulunmamaktadır",
                    "mümkün değildir",
                    "gider yazılamaz",
                    "kdv hesaplanması gerekmektedir",
                    "indirim konusu yapılamaz",
                    "vergilendirilmesi gerekmektedir",
                ]
                pos_indicators = [
                    "mümkündür",
                    "istisna edilmektedir",
                    "kdv hesaplanmayacaktır",
                    "gider olarak yazılması mümkündür",
                    "indirim konusu yapılması mümkündür",
                    "muaf tutulacaktır",
                ]
                
                neg_count = sum(text.count(ind) for ind in neg_indicators)
                pos_count = sum(text.count(ind) for ind in pos_indicators)
                
                if neg_count > pos_count:
                    val = "aleyhine"
                elif pos_count > neg_count:
                    val = "lehine"
                else:
                    val = "belirsiz"
            except Exception:
                val = "belirsiz"
        
        if val == "lehine":
            lehine += 1
        elif val == "aleyhine":
            aleyhine += 1
        else:
            gorus += 1
            
    total = lehine + aleyhine + gorus
    if total == 0:
        return 0, 0, 0
    return round(lehine / total * 100), round(aleyhine / total * 100), round(gorus / total * 100)


def do_search(bm25: BM25Okapi, df: pd.DataFrame, query: str, n: int = TOP_N_DEFAULT,
              pinecone_index=None, model=None, exact_match: bool = True) -> list:
    use_rrf = bool(pinecone_index and model)
    pool    = max(n * 8, 200) if exact_match else n * 3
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
            
            # Sıkı Eşleşme filtresi
            if exact_match and not check_exact_match(query, row):
                continue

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
            # Sorguyu anlamsal/bağlamsal olarak genişlet (Query Expansion)
            # NOT: Yalnızca GEMINI_API_KEY varsa çalışır — Ollama HTTP kontrolü atlanır (yavaştı)
            semantic_query = query
            if os.getenv("GEMINI_API_KEY"):
                try:
                    import summarizer
                    semantic_query = summarizer.ai_rewrite_query(query)
                except Exception:
                    pass

            pine_matches = search_pinecone(semantic_query, pinecone_index, model, top_k=pool)
            for pine_rank, match in enumerate(pine_matches, 1):
                idx = match["df_idx"]
                if 0 <= idx < len(df):
                    row = df.iloc[idx]
                    
                    # Sıkı Eşleşme filtresi
                    if exact_match and not check_exact_match(query, row):
                        continue

                    pine_rank_of[idx] = pine_rank
                    if idx not in result_map:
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
            if idx in pine_rank_of: score += 1.25 / (RRF_K + pine_rank_of[idx])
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

    # ── LTR (Learning-To-Rank) Yeniden Sıralama ──
    if ML_AVAILABLE and ltr_model and out:
        try:
            out = ml_ranker.rerank(out, ltr_model)
        except Exception:
            pass

    return out



# ── Session State ─────────────────────────────────────────────────────────────
_qp_mode = st.query_params.get("mode", "")
_default_mode = _qp_mode if _qp_mode in ("search", "deep_research", "mevzuat", "academic", "danistay") else "search"

for k, v in [
    ("results",  []),
    ("selected", None),
    ("query",    ""),
    ("search_area", ""),
    ("notes",    load_notes()),
    ("saved",    load_saved()),
    ("ai_cache", load_ai_cache()),
    ("app_mode", _default_mode),
    ("deep_report", None),
    ("mevzuat_map", None),
    ("exact_match", True),
]:
    if k not in st.session_state:
        st.session_state[k] = v

if _qp_mode and _qp_mode in ("search", "deep_research", "mevzuat", "academic", "danistay"):
    st.session_state.app_mode = _qp_mode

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
has_ai_key = bool(os.getenv("GEMINI_API_KEY"))
search_type = "BM25 + Pinecone" if USE_PINECONE else "BM25"

# Ollama durumu (sorgu düzeltme butonu için)
@st.cache_data(ttl=60, show_spinner=False)
def _check_ollama() -> bool:
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False

_ollama_ok = _check_ollama()


# ══════════════════════════════════════════════════════════════════════════════
# SİDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    saved_count = len(st.session_state.saved)
    _mode = st.session_state.app_mode

    # ── Logo ──
    st.markdown("""
    <div class="logo-section">
      <div class="logo-row">
        <span class="logo-text">GENÇ<br>ÖZELGE</span>
        <div class="logo-sub">Hukuki Arama Motoru</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Derin Araştırma ──
    st.markdown(f"""
    <div class="nav-item-main {'open' if _mode == 'deep_research' else ''}">🔬 Derin Araştırma</div>
    """, unsafe_allow_html=True)
    dr_col1, dr_col2 = st.columns(2)
    with dr_col1:
        if st.button("📊 Çok Boyutlu", key="nav_deep_multi",
                      type="primary" if _mode == "deep_research" else "secondary"):
            st.session_state.app_mode = "deep_research"
            st.rerun()
    with dr_col2:
        if st.button("📜 Kronolojik", key="nav_deep_chrono",
                      type="primary" if _mode == "deep_research" else "secondary"):
            st.session_state.app_mode = "deep_research"
            st.rerun()

    st.markdown('<hr class="nav-divider">', unsafe_allow_html=True)

    # ── Arama ──
    st.markdown(f"""
    <div class="nav-item-main {'open' if _mode in ('search', 'mevzuat', 'academic', 'danistay') else ''}">🔍 Arama</div>
    <div class="nav-sub-list">
      <div class="nav-sub-item {'active' if _mode == 'search' else ''}">⚖️ İçtihat (Özelge)</div>
      <div class="nav-sub-item {'active' if _mode == 'danistay' else ''}">🏛️ Danıştay VDDK</div>
      <div class="nav-sub-item {'active' if _mode == 'mevzuat' else ''}">📚 Mevzuat</div>
      <div class="nav-sub-item {'active' if _mode == 'academic' else ''}">🎓 Akademik</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("⚖️ Özelge Ara", key="nav_search", use_container_width=True,
                  type="primary" if _mode == "search" else "secondary"):
        st.session_state.app_mode = "search"
        st.rerun()
    if st.button("🏛️ Danıştay VDDK", key="nav_danistay", use_container_width=True,
                  type="primary" if _mode == "danistay" else "secondary"):
        st.session_state.app_mode = "danistay"
        st.rerun()
    if st.button("📚 Mevzuat Ara", key="nav_mevzuat", use_container_width=True,
                  type="primary" if _mode == "mevzuat" else "secondary"):
        st.session_state.app_mode = "mevzuat"
        st.rerun()
    if st.button("🎓 Akademik", key="nav_academic", use_container_width=True,
                  type="primary" if _mode == "academic" else "secondary"):
        st.session_state.app_mode = "academic"
        st.rerun()

    st.markdown('<hr class="nav-divider">', unsafe_allow_html=True)

    # ── İstatistikler ──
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

    # ── ML Araçları ──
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

    # ── Obsidian ──
    with st.expander("🟣 Obsidian'a Aktar", expanded=False):
        st.markdown("<div style='font-size:0.77rem;color:#6b7280;margin-bottom:8px'>Seçili kanuna ait özelgeleri Obsidian vault'una Markdown olarak aktarır.</div>", unsafe_allow_html=True)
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

    # ── Alt kısım: Kullanıcı ──
    st.markdown(f"""
    <hr class="nav-divider">
    <div class="nav-bottom-item">📚 GİB Veritabanı
      <span class="nav-bottom-badge">{len(df):,}</span>
    </div>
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
# DERİN ARAŞTIRMA MODU
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.app_mode == "deep_research":
    st.markdown("""
    <div class="toolbar-row">
      <div class="tpill active">🔬 Derin Araştırma Modu</div>
      <div class="tpill">📊 Çok Boyutlu Analiz</div>
      <div class="tpill">📜 Kronolojik Gelişim</div>
    </div>
    """, unsafe_allow_html=True)

    deep_q = st.text_area(
        label="",
        placeholder="Derin araştırma sorunuzu yazın…\n\nÖrnek: Yurt dışı mukimi firmadan alınan dijital hizmetlerde KDV ve stopaj uygulaması nasıl yapılır?",
        height=120, key="deep_query", label_visibility="collapsed",
    )
    dcol1, dcol2, dcol3 = st.columns([1.5, 1.5, 1])
    with dcol1:
        dr_start = st.button("▶ Araştırmayı Başlat", key="dr_start",
                             disabled=not (has_ai_key and deep_q and deep_q.strip()))
    with dcol2:
        dr_clear = st.button("↺ Temizle", key="dr_clear")
    with dcol3:
        if not has_ai_key:
            st.caption("⚠️ GEMINI_API_KEY gerekli")

    if dr_clear:
        st.session_state.deep_report = None
        st.rerun()

    if dr_start and deep_q.strip():
        with st.spinner("🔬 Derin araştırma yürütülüyor… (sorgu analizi → çok yönlü tarama → rapor oluşturma)"):
            report = deep_research(deep_q.strip(), df, bm25, pinecone_index, embedding_model)
            st.session_state.deep_report = report
        st.rerun()

    report = st.session_state.deep_report
    if report:
        st.markdown(f"""
        <div style="background:#1a1428;border:1px solid #2d1f48;border-radius:10px;padding:12px 16px;margin:10px 0">
          <div style="font-size:0.72rem;font-weight:700;color:#c084fc;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:8px">🔬 Araştırma Analizi</div>
          <div style="font-size:0.82rem;color:#cbd5e1;margin-bottom:6px"><b>Soru:</b> {html_lib.escape(report['question'])}</div>
          <div style="font-size:0.78rem;color:#94a3b8;margin-bottom:4px"><b>Kavramlar:</b> {', '.join(report.get('kavramlar', []))}</div>
          <div style="font-size:0.78rem;color:#94a3b8;margin-bottom:4px"><b>İlgili Kanunlar:</b> {', '.join(report.get('kanunlar', []))}</div>
          <div style="font-size:0.78rem;color:#94a3b8"><b>Bulunan Özelge:</b> {len(report.get('results', []))} adet</div>
        </div>
        """, unsafe_allow_html=True)

        report_text = report.get("report", "")
        sections_map = [
            ("### HUKUKİ ÖZET", "section-talep", "⚖️ Hukuki Özet"),
            ("### DAYANAK MEVZUAT", "section-mevzuat", "📚 Dayanak Mevzuat"),
            ("### EMSAL ÖZELGELER", "section-sonuc", "📋 Emsal Özelgeler"),
            ("### KRONOLOJİK GELİŞİM", "section-mevzuat", "📈 Kronolojik Gelişim"),
            ("### SONUÇ VE RİSK ANALİZİ", "section-talep", "⚠️ Sonuç ve Risk Analizi"),
        ]
        section_texts = []
        for idx_s, (marker, css_class, label) in enumerate(sections_map):
            start = report_text.find(marker)
            if start == -1:
                continue
            start += len(marker)
            end = len(report_text)
            for _, (next_marker, _, _) in enumerate(sections_map):
                np = report_text.find(next_marker, start)
                if np != -1 and np < end and next_marker != marker:
                    end = np
            body = report_text[start:end].strip()
            if body:
                section_texts.append((css_class, label, body))

        if section_texts:
            for css_class, label, body in section_texts:
                st.markdown(
                    f'<div class="section-card {css_class}">'
                    f'<div class="section-header">{label}</div>'
                    f'<div class="section-body">{html_lib.escape(body)}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(f'<div class="body-container"><div class="body-text">{html_lib.escape(report_text)}</div></div>', unsafe_allow_html=True)

        with st.expander("📄 Kaynak Özelgeler", expanded=False):
            for r in report.get("results", [])[:12]:
                row_r = df.iloc[r["df_idx"]]
                st.markdown(
                    f'<div class="saved-card"><div class="saved-title">{html_lib.escape(str(row_r.get("baslik","")) or str(row_r.get("ozelge_no","")))}</div>'
                    f'<div class="saved-meta">📅 {str(row_r.get("tarih",""))[:10]} · {html_lib.escape(str(row_r.get("ozelge_no",""))[:50])}'
                    f' · <span style="color:#7c3aed">{html_lib.escape(str(row_r.get("kanun_adi","")))}</span></div></div>',
                    unsafe_allow_html=True,
                )
    elif not report and not dr_start:
        st.markdown("""
        <div class="empty-state">
          <div style="font-size:2.2rem;margin-bottom:12px">🔬</div>
          <div style="font-size:0.92rem;color:#64748b;margin-bottom:8px">Derin Araştırma Modu</div>
          <div style="font-size:0.78rem;color:#4b5563;max-width:450px;line-height:1.7">
            Karmaşık hukuki ve vergisel sorularınızı yazın.<br>
            Claude, sorgunuzu analiz edip çok boyutlu tarama yaparak<br>
            yapılandırılmış bir araştırma raporu oluşturacak.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# MEVZUAT ARAMA MODU
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.app_mode == "mevzuat":
    st.markdown("""
    <div class="toolbar-row">
      <div class="tpill active">📚 Mevzuat Arama</div>
      <div class="tpill">⚖️ Kanun-Özelge Eşleştirmesi</div>
      <div class="tpill">📌 Madde Referansları</div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.mevzuat_map is None:
        st.session_state.mevzuat_map = load_mevzuat_map()

    mmap = st.session_state.mevzuat_map

    if mmap is None:
        st.warning("Mevzuat haritası bulunamadı. Oluşturmak için terminalde çalıştırın:")
        st.code("python mevzuat_mapper.py", language="bash")

        if st.button("🔄 Mevzuat Haritası Oluştur", key="build_mevzuat"):
            with st.spinner("Mevzuat haritası oluşturuluyor…"):
                try:
                    import mevzuat_mapper
                    mdata = mevzuat_mapper.build_map(df)
                    mevzuat_mapper.save_map(mdata)
                    st.session_state.mevzuat_map = mdata
                    st.rerun()
                except Exception as e:
                    st.error(f"Hata: {e}")
        st.stop()

    meta = mmap.get("meta", {})
    st.markdown(f"""
    <div style="background:#1a1428;border:1px solid #2d1f48;border-radius:10px;padding:12px 16px;margin:0 0 14px">
      <div style="font-size:0.72rem;font-weight:700;color:#c084fc;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:8px">📚 Mevzuat Veritabanı</div>
      <div style="display:flex;gap:20px;font-size:0.8rem;color:#94a3b8">
        <span><b>{meta.get('kanun_sayisi', 0)}</b> kanun</span>
        <span><b>{meta.get('madde_sayisi', 0):,}</b> madde referansı</span>
        <span><b>{meta.get('haritalanan_ozelge', 0):,}</b> / {meta.get('toplam_ozelge', 0):,} özelge haritalandı</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    mev_col_left, mev_col_right = st.columns([2, 3], gap="large")

    with mev_col_left:
        mev_query = st.text_input(
            label="",
            placeholder="Kanun adı, numarası veya madde arayın… (örn: KDV, 213, gelir vergisi)",
            key="mev_search_input",
            label_visibility="collapsed",
        )

        if mev_query and mev_query.strip():
            mev_results = search_mevzuat(mmap, mev_query, df)

            if mev_results["kanunlar"]:
                st.markdown(f'<div class="cnt"><b>{len(mev_results["kanunlar"])}</b> kanun bulundu</div>', unsafe_allow_html=True)
                for k in mev_results["kanunlar"]:
                    st.markdown(f"""
                    <div class="rcard">
                      <div class="rcard-title">📚 {html_lib.escape(k.get('ad', ''))}</div>
                      <div class="rcard-meta">
                        Kanun No: <b>{html_lib.escape(str(k.get('no', '')))}</b>
                        &nbsp;·&nbsp; <b>{k.get('ozelge_sayisi', 0):,}</b> özelge referansı
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if st.button(f"📖 {k.get('no','')} özelgelerini göster", key=f"mev_k_{k.get('no','')}"):
                        kno = k.get("no", "")
                        filtered = df[df["kanun_no"].astype(str).str.strip() == kno]
                        st.session_state["_mev_kanun_detail"] = kno
                        st.rerun()

            if mev_results["maddeler"]:
                st.markdown(f'<div class="cnt" style="margin-top:12px"><b>{len(mev_results["maddeler"])}</b> madde referansı</div>', unsafe_allow_html=True)
                for m in mev_results["maddeler"][:10]:
                    kanun_ad = mmap.get("kanunlar", {}).get(m["kanun_no"], {}).get("ad", "")
                    st.markdown(f"""
                    <div class="rcard">
                      <div class="rcard-meta" style="color:#7c3aed">📚 {html_lib.escape(kanun_ad)}</div>
                      <div class="rcard-title">Madde {html_lib.escape(m.get('madde', ''))}</div>
                      <div class="rcard-meta"><b>{m.get('ozelge_sayisi', 0)}</b> özelge</div>
                    </div>
                    """, unsafe_allow_html=True)

            if not mev_results["kanunlar"] and not mev_results["maddeler"]:
                st.markdown('<div class="cnt" style="color:#64748b">Eşleşen mevzuat bulunamadı.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="cnt" style="color:#3a3a52">Mevzuat aramak için kanun adı veya numarası yazın</div>', unsafe_allow_html=True)

            sorted_kanunlar = sorted(
                mmap.get("kanunlar", {}).values(),
                key=lambda x: x.get("ozelge_sayisi", 0),
                reverse=True,
            )
            st.markdown('<div class="cnt"><b>En çok referans edilen kanunlar:</b></div>', unsafe_allow_html=True)
            for k in sorted_kanunlar[:12]:
                st.markdown(f"""
                <div class="rcard">
                  <div style="display:flex;align-items:center;gap:8px">
                    <span class="rank-dot" style="background:#1a1428;color:#c084fc">{html_lib.escape(str(k.get('no', '')))}</span>
                    <div style="flex:1">
                      <div class="rcard-title" style="font-size:0.8rem">{html_lib.escape(k.get('ad', ''))}</div>
                      <div class="rcard-meta"><b>{k.get('ozelge_sayisi', 0):,}</b> özelge</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    with mev_col_right:
        mev_detail_kanun = st.session_state.get("_mev_kanun_detail")

        if mev_query and mev_query.strip():
            mev_results = search_mevzuat(mmap, mev_query, df)
            if mev_results["ozelgeler"]:
                st.markdown(f'<div class="cnt"><b>{len(mev_results["ozelgeler"])}</b> ilgili özelge</div>', unsafe_allow_html=True)
                for oz in mev_results["ozelgeler"]:
                    st.markdown(f"""
                    <div class="saved-card">
                      <div class="saved-title">{html_lib.escape(oz.get('baslik', '') or oz.get('ozelge_no', ''))}</div>
                      <div class="saved-meta">
                        📅 {oz.get('tarih', '')} &nbsp;·&nbsp; {html_lib.escape(oz.get('ozelge_no', '')[:50])}
                        {f' · <span style="color:#7c3aed">{html_lib.escape(oz.get("kanun_adi", ""))}</span>' if oz.get("kanun_adi") else ''}
                      </div>
                      {f'<div class="saved-meta" style="margin-top:3px;color:#d4a843">📌 {html_lib.escape(oz.get("ilgili_maddeler", "")[:80])}</div>' if oz.get("ilgili_maddeler") else ''}
                    </div>
                    """, unsafe_allow_html=True)

                    if st.button("📖 Aç", key=f"mev_oz_{oz['df_idx']}"):
                        st.session_state.selected = oz["df_idx"]
                        st.session_state.app_mode = "search"
                        st.rerun()
            else:
                st.markdown("""
                <div class="empty-state" style="height:40vh">
                  <div style="font-size:1.8rem;margin-bottom:10px;opacity:0.3">📄</div>
                  <div style="font-size:0.84rem;color:#4b5563">Bu aramaya ait özelge bulunamadı</div>
                </div>
                """, unsafe_allow_html=True)
        elif mev_detail_kanun:
            kinfo = mmap.get("kanunlar", {}).get(mev_detail_kanun, {})
            kanun_ad = kinfo.get("ad", mev_detail_kanun)
            filtered = df[df["kanun_no"].astype(str).str.strip() == mev_detail_kanun].sort_values("tarih", ascending=False)
            st.markdown(f'<div class="cnt"><b>{kanun_ad}</b> — {len(filtered):,} özelge</div>', unsafe_allow_html=True)
            for idx, row in filtered.head(25).iterrows():
                st.markdown(f"""
                <div class="saved-card">
                  <div class="saved-title">{html_lib.escape(str(row.get('baslik', '') or row.get('ozelge_no', '')))}</div>
                  <div class="saved-meta">📅 {str(row.get('tarih', ''))[:10]} · {html_lib.escape(str(row.get('ozelge_no', ''))[:50])}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("📖 Aç", key=f"mev_detail_{idx}"):
                    st.session_state.selected = idx
                    st.session_state.app_mode = "search"
                    st.rerun()
        else:
            st.markdown("""
            <div class="empty-state" style="height:50vh">
              <div style="font-size:2.2rem;margin-bottom:12px;opacity:0.3">📚</div>
              <div style="font-size:0.92rem;color:#64748b;margin-bottom:8px">Mevzuat Arama</div>
              <div style="font-size:0.78rem;color:#4b5563;max-width:450px;line-height:1.7">
                Kanun adı veya numarasıyla arayarak<br>
                ilgili özelgelere ve madde referanslarına ulaşabilirsiniz.<br><br>
                Soldaki listeden popüler kanunlara göz atabilirsiniz.
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# AKADEMİK ARAMA MODU (DergiPark + YÖKTez)
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.app_mode == "academic":
    st.markdown("""
    <div class="toolbar-row">
      <div class="tpill active">🎓 Akademik Arama</div>
      <div class="tpill">📰 DergiPark Makaleler</div>
      <div class="tpill">🎓 YÖKTez Tezler</div>
    </div>
    """, unsafe_allow_html=True)

    if not USE_PINECONE or pinecone_index is None or embedding_model is None:
        st.warning("Akademik arama Pinecone gerektirir.")
        st.stop()

    # Yan menü filtre seçenekleri
    fcol1, fcol2, fcol3 = st.columns([2, 1, 1])
    with fcol1:
        academic_q = st.text_area(
            label="",
            placeholder="Akademik arama sorgunuzu yazın (örn. transfer fiyatlandırması belgelendirme yükümlülüğü)",
            height=90, key="academic_query", label_visibility="collapsed",
        )
    with fcol2:
        source_filter = st.selectbox(
            "Kaynak", ["Tümü", "Sadece Makale", "Sadece Tez"], key="academic_source"
        )
    with fcol3:
        top_k_academic = st.number_input("Sonuç sayısı", min_value=5, max_value=50, value=20, step=5, key="academic_topk")

    btn_col1, btn_col2 = st.columns([1, 5])
    with btn_col1:
        run_academic = st.button("🔍 Ara", key="academic_run", type="primary",
                                 disabled=not (academic_q and academic_q.strip()))
    with btn_col2:
        if st.button("↺ Temizle", key="academic_clear"):
            st.session_state.pop("academic_results", None)
            st.rerun()

    if run_academic and academic_q.strip():
        with st.spinner("🔍 Akademik veritabanı taranıyor…"):
            results = search_academic(academic_q.strip(), pinecone_index, embedding_model, top_k=top_k_academic * 2)
            if source_filter == "Sadece Makale":
                results = [r for r in results if r["source"] == "dergipark"]
            elif source_filter == "Sadece Tez":
                results = [r for r in results if r["source"] == "yoktez"]
            st.session_state.academic_results = results[:top_k_academic]

    results = st.session_state.get("academic_results", [])
    if results:
        n_dergi = sum(1 for r in results if r["source"] == "dergipark")
        n_tez   = sum(1 for r in results if r["source"] == "yoktez")
        st.markdown(f'<div style="background:#0e1c2b;border:1px solid #1e3a5f;border-radius:10px;padding:10px 14px;margin:14px 0;font-size:0.85rem;color:#94a3b8"><b style="color:#60a5fa">{len(results)} sonuç</b> · 📰 {n_dergi} makale · 🎓 {n_tez} tez</div>', unsafe_allow_html=True)

        for i, r in enumerate(results, 1):
            score_pct = int(r["score"] * 100)
            icon  = "📰" if r["source"] == "dergipark" else "🎓"
            label = "DergiPark" if r["source"] == "dergipark" else "YÖKTez"
            title = html_lib.escape(r.get("title", "—"))
            year  = html_lib.escape(str(r.get("year", "")))
            auth  = html_lib.escape(r.get("authors", "")[:200])
            abst  = html_lib.escape(r.get("abstract", "")[:600])

            if r["source"] == "dergipark":
                src_info = f"<b>{html_lib.escape(r.get('journal',''))}</b>"
                if r.get("doi"):
                    src_info += f' · <a href="https://doi.org/{html_lib.escape(r["doi"])}" target="_blank" style="color:#60a5fa">DOI</a>'
                if r.get("url"):
                    src_info += f' · <a href="{html_lib.escape(r["url"])}" target="_blank" style="color:#60a5fa">Sayfa</a>'
            else:
                src_info = f"{html_lib.escape(r.get('university',''))} · {html_lib.escape(r.get('department',''))}"
                if r.get("tez_type"):
                    src_info += f' · <span style="color:#a78bfa">{html_lib.escape(r["tez_type"])}</span>'
                if r.get("tez_no"):
                    src_info += f' · <a href="https://tez.yok.gov.tr/UlusalTezMerkezi/tezSorguSonucYeni.jsp" target="_blank" style="color:#60a5fa">Tez No: {html_lib.escape(r["tez_no"])}</a>'
                if r.get("advisor"):
                    src_info += f' · Danışman: {html_lib.escape(r["advisor"])}'

            _card = f"""
            <div style="background:#14111f;border:1px solid #2a1f48;border-radius:12px;padding:16px 20px;margin:10px 0">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">
                <div style="flex:1">
                  <div style="font-size:0.7rem;color:#94a3b8;letter-spacing:0.05em;text-transform:uppercase;margin-bottom:6px">
                    {icon} {label} · {year} · benzerlik %{score_pct}
                  </div>
                  <div style="font-size:1.0rem;font-weight:600;color:#e2e8f0;line-height:1.4;margin-bottom:8px">
                    {i}. {title}
                  </div>
                  <div style="font-size:0.78rem;color:#94a3b8;margin-bottom:8px">
                    {auth}
                  </div>
                  <div style="font-size:0.78rem;color:#cbd5e1;margin-bottom:10px">
                    {src_info}
                  </div>
                  <div style="font-size:0.82rem;color:#94a3b8;line-height:1.55;background:#0a0716;padding:10px 14px;border-radius:8px;border-left:3px solid #6366f1">
                    {abst}{'…' if len(r.get('abstract','')) > 600 else ''}
                  </div>
                </div>
              </div>
            </div>
            """
            st.markdown(re.sub(r"^\s+", "", _card, flags=re.MULTILINE), unsafe_allow_html=True)
    elif "academic_results" in st.session_state:
        st.info("Bu sorguya uygun akademik kaynak bulunamadı.")
    else:
        st.markdown("""
        <div style="background:#0a0716;border:1px solid #2a1f48;border-radius:12px;padding:40px;margin-top:30px;text-align:center">
          <div style="font-size:3rem;opacity:0.3;margin-bottom:14px">🎓</div>
          <div style="font-size:1.1rem;color:#cbd5e1;margin-bottom:8px">Akademik Veri Tabanında Arama</div>
          <div style="font-size:0.85rem;color:#64748b;max-width:520px;margin:0 auto;line-height:1.6">
            DergiPark makaleleri ve YÖKTez tezlerinden vergi hukuku ile ilgili kaynakları semantik olarak arayın.<br>
            Soru veya konu cümlesi yazıp "Ara" butonuna basın.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# DANIŞTAY VERGİ DAVA DAİRELERİ KURULU ARAMA
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.app_mode == "danistay":
    st.markdown("""
    <div class="toolbar-row">
      <div class="tpill active">🏛️ Danıştay VDDK Karar Arama</div>
      <div class="tpill">Vergi Dava Daireleri Kurulu</div>
    </div>
    """, unsafe_allow_html=True)

    import search_danistay as sd
    from turkish_stem import highlight_with_stems
    from danistay_query_rewriter import rewrite_query as _rewrite_danistay_q

    # ── State başlat ──
    if "danistay_results" not in st.session_state:
        st.session_state.danistay_results = None
    if "danistay_texts" not in st.session_state:
        st.session_state.danistay_texts = {}
    if "danistay_last_query" not in st.session_state:
        st.session_state.danistay_last_query = ""

    fcol1, fcol2 = st.columns([3, 1])
    with fcol1:
        dan_q = st.text_input(
            label="Danıştay Arama",
            placeholder="Danıştay kararlarında arayın (örn. transfer fiyatlandırması, KDV iadesi, vergi ziyaı cezası)",
            key="danistay_query", label_visibility="collapsed",
        )
    with fcol2:
        dan_topn = st.number_input("Sonuç", min_value=5, max_value=50, value=15, step=5, key="danistay_topn")

    btn1, btn2, btn3 = st.columns([1, 1, 4])
    with btn1:
        dan_run = st.button("🔍 Ara", key="danistay_run", type="primary",
                            disabled=not (dan_q and dan_q.strip()))
    with btn2:
        if st.button("✨ Hukuki Dönüştür", key="danistay_optimize",
                      disabled=not (dan_q and dan_q.strip()),
                      help="Günlük dili Danıştay VDDK hukuki terminolojisine dönüştürür"):
            with st.spinner("Sorgu hukuki terminolojiye dönüştürülüyor…"):
                optimized = _rewrite_danistay_q(dan_q.strip())
            if optimized and optimized != dan_q.strip():
                st.session_state.danistay_query = optimized
                st.toast(f"🏛️ Dönüştürüldü", icon="✨")
                st.rerun()
    with btn3:
        if st.button("↺ Temizle", key="danistay_clear"):
            st.session_state.danistay_results = None
            st.session_state.danistay_texts = {}
            st.rerun()

    if dan_run and dan_q.strip():
        with st.spinner("Danıştay API + Pinecone'dan sonuçlar getiriliyor…"):
            try:
                hits = sd.search_danistay_top(dan_q.strip(), n=dan_topn)
                st.session_state.danistay_results = hits
                st.session_state.danistay_last_query = dan_q.strip()
            except Exception as e:
                st.error(f"Arama hatası: {e}")

    dan_results = st.session_state.danistay_results
    if dan_results:
        total = dan_results[0].get("total", 0) if dan_results else 0
        total_str = f" · Toplam {total:,} sonuç" if total else ""

        # Sorgu köklerini göster
        from turkish_stem import get_query_roots
        _dan_roots = get_query_roots(st.session_state.danistay_last_query)
        roots_html = ""
        if _dan_roots and len(_dan_roots) >= 1:
            root_pills = " ".join(
                f'<span style="background:rgba(250,204,21,0.15);color:#fef08a;'
                f'font-size:0.7rem;padding:2px 8px;border-radius:6px;margin:0 2px">{r}</span>'
                for r in _dan_roots
            )
            roots_html = f' · Kökler: {root_pills}'

        st.markdown(
            f'<div style="background:#0e1c2b;border:1px solid #1e3a5f;border-radius:10px;'
            f'padding:10px 14px;margin:14px 0;font-size:0.85rem;color:#94a3b8">'
            f'<b style="color:#60a5fa">{len(dan_results)} gösterilen</b>{total_str}'
            f' · Danıştay Vergi Dava Daireleri Kurulu{roots_html}</div>',
            unsafe_allow_html=True,
        )

        for i, h in enumerate(dan_results, 1):
            esas = html_lib.escape(h.get("esas_no", "—"))
            karar = html_lib.escape(h.get("karar_no", "—"))
            tarih = html_lib.escape(h.get("karar_tarihi", "—"))
            doc_id = h.get("id", "")

            _dan_q = st.session_state.danistay_last_query
            raw_snippet = h.get("snippet", "")[:250]
            snippet_hl = highlight_with_stems(raw_snippet, _dan_q) if raw_snippet else ""
            source_badge = ""
            if h.get("source") == "pinecone":
                score_val = h.get("score", 0)
                source_badge = (f'<span style="background:rgba(168,85,247,0.15);color:#c084fc;'
                                f'font-size:0.65rem;padding:2px 8px;border-radius:6px;margin-left:8px">'
                                f'Pinecone {score_val}</span>')

            snippet_html = ""
            if snippet_hl:
                snippet_html = (f'<div class="danistay-snippet" style="font-size:0.8rem;color:#94a3b8;margin-top:8px;'
                                f'line-height:1.5;border-left:2px solid #1e3a5f;padding-left:10px">'
                                f'{snippet_hl}…</div>')

            _card = f"""
            <div style="background:#0c1220;border:1px solid #1e3a5f;border-radius:12px;padding:16px 20px;margin:10px 0">
              <div style="display:flex;justify-content:space-between;align-items:flex-start">
                <div style="flex:1">
                  <div style="font-size:0.7rem;color:#94a3b8;letter-spacing:0.05em;text-transform:uppercase;margin-bottom:6px">
                    🏛️ Danıştay VDDK · {tarih}{source_badge}
                  </div>
                  <div style="font-size:1.0rem;font-weight:600;color:#e2e8f0;line-height:1.4;margin-bottom:4px">
                    {i}. Esas: {esas} — Karar: {karar}
                  </div>
                  {snippet_html}
                </div>
              </div>
            </div>
            """
            st.markdown(re.sub(r"^\s+", "", _card, flags=re.MULTILINE), unsafe_allow_html=True)

            # On-demand metin çekme — butona basınca yüklenir
            _txt_key = f"dan_txt_{doc_id}"
            with st.expander(f"📄 Karar İçeriği — E:{esas} K:{karar}", expanded=False):
                if doc_id:
                    if doc_id in st.session_state.danistay_texts:
                        full = st.session_state.danistay_texts[doc_id]
                        if full and not full.startswith("["):
                            highlighted_text = highlight_with_stems(full, st.session_state.danistay_last_query)
                            st.markdown(
                                f'<div class="danistay-text" style="font-size:0.82rem;line-height:1.7;color:#cbd5e1;'
                                f'white-space:pre-wrap;max-height:500px;overflow-y:auto;'
                                f'padding:12px;background:#0a0f1a;border-radius:8px">{highlighted_text}</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.caption(full or "Karar metni mevcut değil.")
                    else:
                        if st.button("📥 Karar Metnini Yükle", key=_txt_key):
                            with st.spinner("Karar metni yükleniyor (parse ediliyor)…"):
                                full = sd.fetch_karar_text(doc_id)
                                st.session_state.danistay_texts[doc_id] = full
                            st.rerun()
                else:
                    st.caption("Karar ID bulunamadı.")

    elif dan_results is not None and len(dan_results) == 0:
        st.info("Bu sorguya uygun Danıştay VDDK kararı bulunamadı.")
    else:
        st.markdown("""
        <div style="background:#0c1220;border:1px solid #1e3a5f;border-radius:12px;padding:40px;margin-top:30px;text-align:center">
          <div style="font-size:3rem;opacity:0.3;margin-bottom:14px">🏛️</div>
          <div style="font-size:1.1rem;color:#cbd5e1;margin-bottom:8px">Danıştay Vergi Dava Daireleri Kurulu Kararları</div>
          <div style="font-size:0.85rem;color:#64748b;max-width:520px;margin:0 auto;line-height:1.6">
            Danıştay VDDK kararlarında anahtar kelime araması yapabilirsiniz.<br>
            Sorgunuzu yazıp "Ara" butonuna basın.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# ARAÇ ÇUBUĞU (Normal Arama Modu)
# ══════════════════════════════════════════════════════════════════════════════
ltr_badge = (
    ' <span style="font-size:0.63rem;background:#1a2a1a;color:#34d399;padding:1px 6px;border-radius:8px;font-weight:600">🤖 LTR</span>'
    if ltr_model else ""
)
status_dot = "on" if USE_PINECONE else ""
st.markdown(f"""
<div class="toolbar-row">
  <div class="tpill">⚙️ Filtreler</div>
  <div class="tpill">🔤 Kelime Filtresi</div>
  <div class="tpill {'active' if USE_PINECONE else ''}">
    {'🧠' if USE_PINECONE else '🔎'} {html_lib.escape(search_type)}{ltr_badge}
  </div>
  <div class="tpill {'active' if has_ai_key else ''}">{'✨' if has_ai_key else '○'} AI Özet</div>
  <div class="tpill {'active' if _ollama_ok else ''}">{'🦙' if _ollama_ok else '○'} Ollama</div>
  <div class="tstatus {status_dot}" title="{'Pinecone bağlı' if USE_PINECONE else 'Yalnızca BM25'}"></div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ANA İKİ SÜTUN
# ══════════════════════════════════════════════════════════════════════════════
col_left, col_right = st.columns([2, 3], gap="large")


# ════════════════ SOL PANEL ════════════════
with col_left:

    # ── Arama alanı (çok satırlı) ──────────────────────────────────────────
    # Buton handler'ları search_area'yı doğrudan değiştiremez (widget zaten render olmuş olur).
    # Çözüm: pending_query ile widget'tan ÖNCE güncelle.
    if "_pending_query" in st.session_state:
        st.session_state.search_area = st.session_state._pending_query
        del st.session_state._pending_query

    query_raw = st.text_area(
        label="",
        placeholder=(
            "Aradığınız özelgede bulunmasını istediğiniz unsurları bir kaç cümle ile anlatın "
            "ya da benzer bir özelgenin hukuki içeriğini yapıştırın…"
        ),
        key="search_area",
        height=115,
        label_visibility="collapsed",
    )
    query = query_raw.strip().replace("\n", " ")

    # ── İkon çubuğu ────────────────────────────────────────────────────────
    # Eşit genişlikte 4 sütun — mobilde flex-wrap ile 2×2 grid'e düşer
    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        clear_clicked = st.button("↺ Temizle", key="btn_clear", use_container_width=True)
    with ic2:
        search_clicked = st.button(
            "🔍 Ara",
            key="btn_search",
            type="primary",
            disabled=not query.strip(),
            use_container_width=True,
        )
    with ic3:
        ollama_fix_clicked = st.button(
            "✏️ Düzelt",
            key="ollama_fix_btn",
            type="primary" if _ollama_ok else "secondary",
            disabled=not (_ollama_ok and query.strip()),
            use_container_width=True,
        )
    with ic4:
        show_filters = st.button("⚙️ Filtre", key="btn_filters", use_container_width=True)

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
            st.markdown('<div style="background:#141422;border:1px solid #23233a;border-radius:8px;padding:12px 14px;margin:6px 0 8px">', unsafe_allow_html=True)
            fa, fb, fc = st.columns([1, 1, 1])
            with fa:
                n_results = st.slider("Sonuç sayısı", 5, TOP_N_MAX, TOP_N_DEFAULT, 5, key="n_slider_v")
            with fb:
                if st.session_state.get("results"):
                    _rk = set()
                    for _r in st.session_state.results:
                        _k = _r.get("kanun_adi", "")
                        if _k and _k.strip() and _k != "nan":
                            _rk.add(_k)
                    kanun_opts = sorted(_rk)
                else:
                    kanun_opts = sorted(df["kanun_adi"].dropna().loc[lambda s: s.str.strip().ne("") & (s != "nan")].unique().tolist())
                kanun_filter = st.selectbox("Kanun", [""] + kanun_opts, format_func=lambda x: "Tüm kanunlar" if x=="" else x, key="kanun_filter")
            with fc:
                yil_opts = sorted(df["tarih"].str[:4].dropna().loc[lambda s: s.str.match(r"^\d{4}$")].unique().tolist(), reverse=True)
                yil_filter = st.selectbox("Yıl", [""] + yil_opts, format_func=lambda x: "Tüm yıllar" if x=="" else x, key="yil_filter")
            
            st.markdown('<hr style="margin:8px 0;opacity:0.1">', unsafe_allow_html=True)
            st.checkbox(
                "Tüm kelimeler kesinlikle geçsin (Sıkı Eşleşme)",
                value=st.session_state.exact_match,
                key="exact_match",
                help="Sorgudaki her bir kelimenin (en az 2 karakterli, bağlaçlar hariç) özelgede mutlaka geçmesini zorunlu kılar (yazım ve boşluk varyasyonları tolere edilir)."
            )
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        n_results    = st.session_state.get("n_slider_v", TOP_N_DEFAULT)
        kanun_filter = st.session_state.get("kanun_filter", "")
        yil_filter   = st.session_state.get("yil_filter", "")

    # ── Arama mantığı ──────────────────────────────────────────────────────
    def _search_and_rank(q: str, n: int) -> list:
        exact_match = st.session_state.get("exact_match", True)
        res = do_search(bm25, df, q, n=n, pinecone_index=pinecone_index, model=embedding_model, exact_match=exact_match)
        # NOT: LTR rerank do_search() içinde zaten uygulanıyor (satır 884)
        # Burada tekrar çağırmak sıralamayı bozuyordu.
        return res

    if clear_clicked:
        st.session_state.query          = ""
        st.session_state._pending_query = ""
        st.session_state.selected       = None
        st.session_state.results        = []
        st.rerun()

    if search_clicked and query.strip():
        st.session_state.query    = query
        st.session_state.selected = None
        st.session_state.results  = _search_and_rank(query, n_results)
        st.rerun()

    if ollama_fix_clicked and query.strip():
        try:
            with st.spinner("✏️ Ollama yazım düzeltiyor… (CPU'da 30sn-2dk sürebilir)"):
                fixed = ollama_fix(query)
            if fixed and fixed != query:
                st.session_state.query          = fixed
                st.session_state._pending_query = fixed
                st.session_state.selected       = None
                st.session_state.results        = _search_and_rank(fixed, n_results)
                st.rerun()
            else:
                st.info("Metin zaten doğru — düzeltme gerekmedi.")
        except Exception as e:
            st.error(f"Yazım düzeltme hatası: {e}")

    prev_exact    = st.session_state.get("last_exact", True)
    exact_val     = st.session_state.get("exact_match", True)
    exact_changed = (exact_val != prev_exact)

    prev_n        = st.session_state.get("last_n", TOP_N_DEFAULT)
    query_changed = (query != st.session_state.query)
    n_changed     = (n_results != prev_n)

    if query_changed:
        st.session_state.query    = query
        st.session_state.selected = None
    if (query_changed or n_changed or exact_changed) and query.strip():
        st.session_state.results = _search_and_rank(query, n_results)
    elif query_changed and not query.strip():
        st.session_state.results = []
    st.session_state.last_n = n_results
    st.session_state.last_exact = exact_val

    # Filtrele + kronolojik sıralama (en yeni önce)
    results = list(st.session_state.results)  # Kopya al — orijinali mutasyona uğratma
    if kanun_filter:
        results = [r for r in results if kanun_filter in r.get("kanun_adi", "")]
    if yil_filter:
        results = [r for r in results if r.get("tarih", "").startswith(yil_filter)]
    results.sort(key=lambda r: r.get("tarih", "") or "", reverse=True)

    # Kategori chipleri
    if cat_model and query.strip():
        cats = ml_ranker.predict_categories(query, cat_model, top_k=3)
        if cats:
            chips = " ".join(
                f'<span style="background:#1e2a4a;color:#93c5fd;padding:2px 9px;border-radius:10px;font-size:0.7rem;font-weight:600;margin-right:3px">🏷️ {c} ({int(p*100)}%)</span>'
                for c, p in cats
            )
            st.markdown(f'<div style="margin:5px 0 6px">{chips}</div>', unsafe_allow_html=True)

    # Sonuç sayısı
    if query.strip():
        if results:
            label = f'<b>{len(results)}</b> sonuç — "<i>{html_lib.escape(query[:55])}</i>"'
        else:
            label = "⚠️ Eşleşen sonuç bulunamadı."
        st.markdown(f'<div class="cnt">{label}</div>', unsafe_allow_html=True)

        if results:
            # ── Arama Analitiği Hesaplama ──
            lehine_pct, aleyhine_pct, gorus_pct = get_favorability_distribution(results, df, st.session_state.ai_cache)
            
            # Kanun dağılımı
            from collections import Counter
            laws = [r.get("kanun_adi", "").strip() for r in results if r.get("kanun_adi") and r.get("kanun_adi") != "nan" and r.get("kanun_adi").strip()]
            top_laws = Counter(laws).most_common(2)
            
            # Yıl dağılımı
            years = [r.get("tarih", "")[:4] for r in results if r.get("tarih") and len(r.get("tarih")) >= 4]
            top_year = Counter(years).most_common(1)
            year_info = f"En Yoğun Yıl: {top_year[0][0]}" if top_year else "Yıl Verisi Yok"
            
            # HTML Kart Yapısı
            analytics_html = f"""
            <div class="analytics-card">
              <div class="analytics-title">
                📊 Arama Eğilim Analizi (AI & Heuristic)
              </div>
              
              <!-- Mükellef Başarı Skoru -->
              <div class="analytics-section">
                <div class="analytics-label">
                  <span>⚖️ Mükellef Lehine Görüş Oranı</span>
                  <span style="color:#10b981;font-weight:700">{lehine_pct}%</span>
                </div>
                <div class="analytics-bar-bg">
                  <div class="analytics-bar-fill" style="width:{lehine_pct}%;background:#10b981"></div>
                  <div class="analytics-bar-fill" style="width:{gorus_pct}%;background:#94a3b8"></div>
                  <div class="analytics-bar-fill" style="width:{aleyhine_pct}%;background:#ef4444"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.65rem;color:#64748b;margin-top:3px">
                  <span>🟢 Lehine: {lehine_pct}%</span>
                  <span>⚪ Görüş: {gorus_pct}%</span>
                  <span>🔴 Aleyhine: {aleyhine_pct}%</span>
                </div>
              </div>
            """
            
            if top_laws:
                analytics_html += """
              <div class="analytics-section" style="margin-top:12px">
                <div class="analytics-label"><span>📚 En Çok Etkilenen Kanunlar</span></div>
                """
                for law_name, count in top_laws:
                    law_pct = round(count / len(results) * 100)
                    law_short = law_name.replace(" KANUNU", "").replace(" VERGİSİ", "")
                    law_short = law_short[:32] + "..." if len(law_short) > 32 else law_short
                    analytics_html += f"""
                <div class="analytics-label" style="font-size:0.71rem;margin-top:4px;color:#cbd5e1">
                  <span>• {html_lib.escape(law_short)}</span>
                  <span>{law_pct}%</span>
                </div>
                <div class="analytics-bar-bg" style="height:4px">
                  <div class="analytics-bar-fill" style="width:{law_pct}%;background:#3b52a0"></div>
                </div>
                    """
                analytics_html += "</div>"
                
            analytics_html += f"""
              <div style="margin-top:12px;display:flex;justify-content:space-between;align-items:center;border-top:1px solid rgba(255,255,255,0.05);padding-top:8px">
                <span class="analytics-trend-badge">📅 {year_info}</span>
                <span style="font-size:0.68rem;color:#64748b">Top {len(results)} sonuç analizi</span>
              </div>
            </div>
            """
            # Satır başı boşlukları temizle — Markdown 4+ boşluğu code block sayıyor
            _clean = re.sub(r"^\s+", "", analytics_html, flags=re.MULTILINE)
            st.markdown(_clean, unsafe_allow_html=True)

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
        st.markdown('<div class="cnt" style="color:#3a3a52">Arama yapmak için sorgu yazın veya yapıştırın</div>', unsafe_allow_html=True)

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
            summary_badge = '<span style="font-size:0.6rem;background:#1a1428;color:#c084fc;padding:1px 6px;border-radius:8px;margin-left:4px;font-weight:600">✨ AI</span>'
        else:
            row_card = df.iloc[r["df_idx"]]
            summary  = card_summary(row_card, max_len=250)
            summary_badge = ""

        _src_color = {"bm25": "#4b5563", "pinecone": "#7c3aed", "hybrid": "#059669"}.get(r["source"], "#4b5563")
        source_badge = f'<span style="font-size:0.62rem;color:{_src_color};font-weight:600;margin-left:4px">({r["source"].upper()})</span>'

        st.markdown(f"""
        <div class="{card_cls}">
          <div style="display:flex;align-items:flex-start;gap:6px">
            <span class="rank-dot">{r['rank']}</span>
            <div style="flex:1;min-width:0">
              <div class="rcard-title">{highlight_query(baslik, all_highlight)}</div>
              <div class="rcard-meta">
                📅 {r['tarih']} &nbsp;·&nbsp; <span>{html_lib.escape(no_full[:50])}</span>
                <span class="score-pill">{r['score']:.1f}</span>
                {source_badge}
              </div>
              {f'<div class="rcard-meta" style="color:#7c3aed;margin-top:2px">📚 {html_lib.escape(kanun[:55])}</div>' if kanun else ""}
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
          <div style="font-size:2.5rem;margin-bottom:14px;opacity:0.3">📄</div>
          <div style="font-size:0.92rem;font-weight:600;color:#4b5563">Özelge seçilmedi</div>
          <div style="font-size:0.79rem;margin-top:10px;line-height:1.8;color:#374151">
            Soldaki arama sonuçlarından bir özelgeye<br>
            tıklayarak burada görüntüleyebilirsiniz.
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

        url_link   = (f'<a href="{url}" target="_blank" style="color:#c9a84c;font-size:0.73rem;text-decoration:none">🔗 GİB\'de Gör</a>') if url and url != "nan" else ""
        madde_html = (f'<div style="margin-top:7px;font-size:0.73rem;color:#6b7280">📌 {html_lib.escape(maddeler[:140])}</div>') if maddeler and maddeler != "nan" else ""

        # Dejure AI tarzı Mükellef Lehine/Aleyhine Durum Badge'i
        ai_entry = st.session_state.ai_cache.get(oid, {})
        lehine_val = ai_entry.get("mukellef_lehine", "belirsiz")
        badge_style = "background: rgba(148, 163, 184, 0.15); color: #94a3b8; border: 1px solid rgba(148, 163, 184, 0.3);"
        badge_label = "⚪ GÖRÜŞ"
        if lehine_val == "lehine":
            badge_style = "background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); box-shadow: 0 0 10px rgba(16, 185, 129, 0.25);"
            badge_label = "🟢 MÜKELLEF LEHİNE"
        elif lehine_val == "aleyhine":
            badge_style = "background: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.3); box-shadow: 0 0 10px rgba(239, 68, 68, 0.25);"
            badge_label = "🔴 MÜKELLEF ALEYHİNE"
        elif lehine_val == "kismen_lehine":
            badge_style = "background: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3); box-shadow: 0 0 10px rgba(245, 158, 11, 0.25);"
            badge_label = "🟡 KISMEN LEHİNE"
            
        lehine_html = f'<span style="display:inline-block; font-size:0.68rem; font-weight:700; padding:4px 10px; border-radius:6px; letter-spacing:0.05em; {badge_style}">{badge_label}</span>'

        st.markdown(f"""
        <div class="det-header">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <div style="display:flex;align-items:center;gap:8px">
              <span class="det-badge">ÖZELGE</span>
              {lehine_html}
            </div>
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
            st.markdown(f'<div class="konu-box"><b style="color:#d4a843">Konu:</b> {html_lib.escape(konu)}</div>', unsafe_allow_html=True)

        tab_struct, tab_raw, tab_ai, tab_notes, tab_saved, tab_similar, tab_ask, tab_doc = st.tabs(
            ["📋 Yapılandırılmış", "📄 Ham Metin", "✨ AI Özet",
             "📝 Notlarım", "🔖 Kaydedilenler", "🔗 Benzer", "💬 Özelgeye Sor", "⚖️ Dilekçe/Mütalaa"]
        )

        save_label = "❌ Favorilerden Çıkar" if is_saved else "🔖 Favorilere Ekle"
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
            has_key  = bool(os.getenv("GEMINI_API_KEY"))
            if cached:
                st.markdown(f"""
                <div class="ai-summary-box">
                  <div class="ai-summary-header">✨ AI Özet (Gemini)</div>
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
                    st.warning("GEMINI_API_KEY tanımlı değil. Ücretsiz key almak için: https://aistudio.google.com/apikey")
                elif not full_text:
                    st.info("Özetlenecek metin yok.")
                else:
                    st.markdown('<div style="font-size:0.84rem;color:#6b7280;margin-bottom:10px">Gemini bu özelgeyi yapılandırılmış olarak özetler (~3-5 sn).</div>', unsafe_allow_html=True)
                    if st.button("✨ AI Özet Üret", key="ai_gen"):
                        try:
                            with st.spinner("Gemini özetliyor…"):
                                from summarizer import summarize_one
                                result = summarize_one(full_text)
                            ai_cache[oid] = result
                            save_ai_cache(ai_cache)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Özet üretilemedi: {e}")

        with tab_notes:
            st.markdown('<div style="font-size:0.79rem;color:#6b7280;margin-bottom:10px">Bu özelgeye özel notunuzu buraya yazabilirsiniz.</div>', unsafe_allow_html=True)
            current_note = st.session_state.notes.get(oid, "")
            new_note = st.text_area(label="", value=current_note, height=260, placeholder="Notunuzu buraya yazın…", key=f"note_{oid}", label_visibility="collapsed")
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
                st.markdown('<div style="color:#4b5563;font-size:0.84rem;padding:20px 0;line-height:1.8">Henüz kaydedilmiş özelge yok.<br>📄 <b>🔖 Favorilere Ekle</b> butonunu kullanın.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="font-size:0.77rem;color:#6b7280;margin-bottom:10px"><b>{len(saved_ids)}</b> özelge kaydedilmiş</div>', unsafe_allow_html=True)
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
                          <div class="saved-meta">📅 {s_tarih} &nbsp;·&nbsp; {html_lib.escape(s_no)}</div>
                          {f'<div class="saved-meta" style="margin-top:5px;color:#94a3b8;line-height:1.5">{html_lib.escape(s_sum)}</div>' if s_sum else ""}
                          {f'<div class="saved-meta" style="margin-top:5px;background:#141422;padding:5px 9px;border-radius:5px;color:#34d399;border-left:2px solid #34d399">📝 {html_lib.escape(s_note[:110])}{"…" if len(s_note)>110 else ""}</div>' if s_note else ""}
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
                            if st.button("❌ Favorilerden Çıkar", key=f"srem_{sid}"):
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
                st.markdown('<div style="color:#4b5563;font-size:0.84rem;padding:20px 0">Benzer özelge bulunamadı.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="font-size:0.77rem;color:#6b7280;margin-bottom:10px">En benzer <b>{len(similar_hits)}</b> özelge:</div>', unsafe_allow_html=True)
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
                            📅 {sim_tarih} &nbsp;·&nbsp; {html_lib.escape(sim_no[:50])}
                            <span class="score-pill">{sim_score:.2f}</span>
                          </div>
                          {f'<div class="saved-meta" style="color:#7c3aed">📚 {html_lib.escape(sim_kanun)}</div>' if sim_kanun else ""}
                          {f'<div class="saved-meta" style="margin-top:4px;color:#94a3b8;line-height:1.5">{html_lib.escape(sim_sum)}</div>' if sim_sum else ""}
                        </div>
                        """, unsafe_allow_html=True)
                        if st.button("📖 Aç", key=f"sim_open_{sim['df_idx']}"):
                            st.session_state.selected = sim["df_idx"]
                            st.rerun()
                    except Exception:
                        continue

        with tab_ask:
            st.markdown('<div style="font-size:0.84rem;color:#94a3b8;margin-bottom:12px">Seçili özelgeye özel soru sorun. Yapay zeka yalnızca bu özelgenin içeriğini baz alarak cevap verecektir.</div>', unsafe_allow_html=True)
            chat_key = f"chat_{oid}"
            if chat_key not in st.session_state:
                st.session_state[chat_key] = []
            for msg_idx, m in enumerate(st.session_state[chat_key]):
                if m["role"] == "user":
                    st.markdown(f'<div style="background: rgba(255,255,255,0.02); padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); margin-bottom: 8px; font-size: 0.86rem"><b>Soru:</b> {html_lib.escape(m["content"])}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div style="background: rgba(59, 82, 160, 0.08); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(59, 82, 160, 0.15); margin-bottom: 12px; font-size: 0.88rem; line-height: 1.65; color: #cbd5e1"><b>Cevap:</b><br>{m["content"]}</div>', unsafe_allow_html=True)
            with st.form(key=f"form_ask_{oid}", clear_on_submit=True):
                user_question = st.text_input("Özelge hakkında sorunuz:", placeholder="Örn: Bu özelgeye göre KDV oranı kaç olmalı?", key=f"input_ask_{oid}")
                submit_q = st.form_submit_button("Sor", use_container_width=True)
            if submit_q and user_question.strip():
                st.session_state[chat_key].append({"role": "user", "content": user_question.strip()})
                with st.spinner("Cevap hazırlanıyor…"):
                    from summarizer import ask_ruling_question
                    ans = ask_ruling_question(full_text, user_question.strip())
                    st.session_state[chat_key].append({"role": "assistant", "content": ans})
                st.rerun()
            if st.session_state[chat_key] and st.button("Sohbeti Temizle", key=f"clear_chat_{oid}", use_container_width=True):
                st.session_state[chat_key] = []
                st.rerun()

        with tab_doc:
            st.markdown('<div style="font-size:0.84rem;color:#94a3b8;margin-bottom:12px">Bu özelgeyi emsal/yasal dayanak göstererek otomatik dilekçe veya hukuki mütalaa taslağı hazırlayın.</div>', unsafe_allow_html=True)
            doc_type = st.selectbox(
                "Oluşturulacak Belge Türü",
                [
                    ("duzeltme", "⚖️ Vergi Dairesi Düzeltme/Şikayet Başvurusu Dilekçesi"),
                    ("dava", "🏛️ Vergi Mahkemesi İptal Davası Dava Dilekçesi"),
                    ("mutalaa", "📄 Hukuki Mütalaa / Bilgi Notu Taslağı"),
                ],
                format_func=lambda x: x[1],
                key=f"sel_doc_{oid}"
            )
            doc_key = f"doc_res_{oid}_{doc_type[0]}"
            if st.button("✨ Hukuki Taslak Oluştur", key=f"btn_doc_{oid}", type="primary"):
                with st.spinner("Hukuki taslak hazırlanıyor (Gemini)…"):
                    from summarizer import generate_legal_document
                    doc_text = generate_legal_document(full_text, doc_type[0])
                    st.session_state[doc_key] = doc_text
                st.rerun()
            generated_doc = st.session_state.get(doc_key)
            if generated_doc:
                st.divider()
                st.markdown(f"### {doc_type[1].split(' ')[1]} Önizleme")
                st.text_area(label="", value=generated_doc, height=400, key=f"text_doc_res_{oid}", disabled=True)
                st.download_button(
                    "⬇️ Taslağı Markdown Olarak İndir",
                    generated_doc,
                    file_name=f"{doc_type[0]}_taslak_{oid}.md",
                    mime="text/markdown",
                    key=f"dl_doc_{oid}",
                    use_container_width=True
                )
