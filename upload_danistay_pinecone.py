"""
Danıştay VDDK kararlarını Pinecone'a yükle.

Kullanım:
    python upload_danistay_pinecone.py                  # tüm akış (topla -> metin çek -> embed -> yükle)
    python upload_danistay_pinecone.py --collect-only    # sadece karar listesini topla
    python upload_danistay_pinecone.py --embed-only      # mevcut metinlerle embed+yükle
    python upload_danistay_pinecone.py --resume           # kaldığı yerden devam et

Pinecone namespace: "danistay"
"""

import argparse, csv, io, json, os, re, sys, time
from html.parser import HTMLParser
from pathlib import Path

import requests
from dotenv import load_dotenv

# Windows cp1254 encoding fix
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv(override=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
OUT_DIR     = BASE_DIR / "output"
CSV_PATH    = OUT_DIR / "danistay_vddk_full.csv"
TEXT_CACHE  = OUT_DIR / "danistay_text_cache.json"
PROGRESS    = OUT_DIR / "danistay_pinecone_progress.json"

# ── API ───────────────────────────────────────────────────────────────────────
API_BASE    = "https://karararama.danistay.gov.tr"
DAIRE       = "Vergi Dava Daireleri Kurulu"
PAGE_SIZE   = 50
DELAY_LIST  = 5.0
DELAY_DOC   = 1.5
MAX_RETRIES = 5

# ── Pinecone ──────────────────────────────────────────────────────────────────
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_HOST    = os.getenv("PINECONE_HOST", "")
PINECONE_INDEX   = os.getenv("PINECONE_INDEX_NAME", "turkish-law")
NAMESPACE        = "danistay"
EMBED_MODEL_NAME = "intfloat/multilingual-e5-large"
CHUNK_WORDS      = 300
OVERLAP_WORDS    = 50
ENCODE_BATCH     = 128
UPSERT_BATCH     = 100


# ══════════════════════════════════════════════════════════════════════════════
# HTML -> Text
# ══════════════════════════════════════════════════════════════════════════════
class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._parts, self._skip = [], False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head"): self._skip = True
        if tag in ("br", "p", "div"): self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head"): self._skip = False
        if tag in ("p", "div", "li"): self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip: self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def html_to_text(html: str) -> str:
    p = _TextExtractor(); p.feed(html)
    first = p.get_text()
    if "<" in first and ">" in first:
        p2 = _TextExtractor(); p2.feed(first)
        return p2.get_text()
    return first


# ══════════════════════════════════════════════════════════════════════════════
# Progress
# ══════════════════════════════════════════════════════════════════════════════
def load_progress() -> dict:
    if PROGRESS.exists():
        return json.loads(PROGRESS.read_text("utf-8"))
    return {"phase": "collect", "last_page": 0, "total": 0,
            "collected_ids": [], "texts_fetched": [], "uploaded_ids": []}

def save_progress(prog: dict):
    PROGRESS.write_text(json.dumps(prog, ensure_ascii=False, indent=2), "utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# Text cache
# ══════════════════════════════════════════════════════════════════════════════
def load_text_cache() -> dict:
    if TEXT_CACHE.exists():
        try: return json.loads(TEXT_CACHE.read_text("utf-8"))
        except: pass
    return {}

def save_text_cache(cache: dict):
    TEXT_CACHE.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1: Collect all VDDK record IDs
# ══════════════════════════════════════════════════════════════════════════════
def create_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/136.0.0.0 Safari/537.36",
        "Accept-Language": "tr-TR,tr;q=0.9",
        "Referer": API_BASE + "/",
    })
    s.get(API_BASE + "/", timeout=30)
    return s


def fetch_page(sess: requests.Session, page: int) -> dict:
    """Danıştay API'den sayfa çek — /aramadetaylist endpoint'i."""
    payload = {
        "data": {
            "daire": DAIRE,
            "pageSize": str(PAGE_SIZE),
            "pageNumber": str(page),
        }
    }
    for attempt in range(MAX_RETRIES):
        try:
            r = sess.post(
                API_BASE + "/aramadetaylist",
                json=payload,
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "X-Requested-With": "XMLHttpRequest",
                },
                timeout=30,
            )
            if r.status_code == 429:
                wait = min(90, 15 * (attempt + 1))
                print(f"    [WAIT] 429 rate-limit, {wait}s bekleniyor…")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = min(30, 3 ** attempt)
                print(f"    [!] Hata ({e}), {wait}s beklenip tekrar…")
                time.sleep(wait)
            else:
                raise


def collect_all_records(prog: dict) -> list[dict]:
    """Tüm VDDK karar meta verilerini topla."""
    print("=" * 60)
    print("PHASE 1: Karar listesi toplanıyor…")
    print("=" * 60)

    sess = create_session()
    records_map = {}  # id -> record dict

    # Mevcut CSV'den oku
    for csv_candidate in [CSV_PATH, OUT_DIR / "danistay_vddk.csv"]:
        if csv_candidate.exists():
            import pandas as pd
            df = pd.read_csv(csv_candidate, dtype=str, encoding="utf-8-sig").fillna("")
            for _, row in df.iterrows():
                rid = str(row.get("id", ""))
                if rid:
                    records_map[rid] = {
                        "id": rid,
                        "daire_kurul": row.get("daire_kurul", DAIRE),
                        "esas_no": row.get("esas_no", ""),
                        "karar_no": row.get("karar_no", ""),
                        "karar_tarihi": row.get("karar_tarihi", ""),
                    }
            print(f"  CSV ({csv_candidate.name}): {len(records_map)} kayit yuklendi")

    print(f"  Mevcut toplam: {len(records_map)} kayit")

    # Ilk sayfa -> toplam kayit
    first = fetch_page(sess, 1)
    raw = first.get("data") or {}
    total = raw.get("recordsTotal", 0)
    total_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    print(f"  API toplam: {total} karar, {total_pages} sayfa")

    # Ilk sayfanin verisi
    for row in raw.get("data", []):
        rid = str(row["id"])
        if rid not in records_map:
            records_map[rid] = {
                "id": rid,
                "daire_kurul": row.get("daireKurul", DAIRE),
                "esas_no": row.get("esasNo", ""),
                "karar_no": row.get("kararNo", ""),
                "karar_tarihi": row.get("kararTarihi", ""),
            }

    def _save_csv():
        recs = list(records_map.values())
        with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["id", "daire_kurul", "esas_no", "karar_no", "karar_tarihi"])
            w.writeheader()
            w.writerows(recs)

    start_page = max(prog.get("last_page", 0) + 1, 2)
    empty_streak = 0
    for page_num in range(start_page, total_pages + 1):
        print(f"  Sayfa {page_num}/{total_pages} ... ", end="", flush=True)
        try:
            resp = fetch_page(sess, page_num)
        except Exception:
            print("HATA, session yenileniyor...")
            time.sleep(30)
            sess = create_session()
            try:
                resp = fetch_page(sess, page_num)
            except Exception as e2:
                print(f"Kalici hata: {e2}, kaydedip cikiliyor.")
                break

        rows = (resp.get("data") or {}).get("data", [])
        if not rows:
            empty_streak += 1
            if empty_streak >= 3:
                print("3 bos sayfa ust uste, bitti.")
                break
            print(f"bos sayfa ({empty_streak}/3), devam...")
            time.sleep(5)
            sess = create_session()
            continue
        empty_streak = 0

        new = 0
        for row in rows:
            rid = str(row["id"])
            if rid not in records_map:
                records_map[rid] = {
                    "id": rid,
                    "daire_kurul": row.get("daireKurul", DAIRE),
                    "esas_no": row.get("esasNo", ""),
                    "karar_no": row.get("kararNo", ""),
                    "karar_tarihi": row.get("kararTarihi", ""),
                }
                new += 1
        print(f"+{new} yeni (toplam {len(records_map)})")

        prog["last_page"] = page_num
        prog["collected_ids"] = list(records_map.keys())
        if page_num % 5 == 0:
            save_progress(prog)
            _save_csv()
        time.sleep(DELAY_LIST)

    # Son kayit
    _save_csv()
    prog["collected_ids"] = list(records_map.keys())
    prog["total"] = len(records_map)
    prog["phase"] = "texts"
    save_progress(prog)
    print(f"\n[OK] Toplam {len(records_map)} karar toplandi -> {CSV_PATH}")
    return list(records_map.values())


# ══════════════════════════════════════════════════════════════════════════════
# Phase 2: Fetch full texts
# ══════════════════════════════════════════════════════════════════════════════
def fetch_texts(prog: dict) -> dict:
    """Tüm kararların tam metinlerini çek."""
    print("\n" + "=" * 60)
    print("PHASE 2: Karar metinleri çekiliyor…")
    print("=" * 60)

    cache = load_text_cache()
    all_ids = prog.get("collected_ids", [])
    fetched = set(prog.get("texts_fetched", []))

    missing = [rid for rid in all_ids if rid not in cache and rid not in fetched]
    print(f"  Cache'de: {len(cache)}, eksik: {len(missing)}")

    if not missing:
        print("  [OK] Tüm metinler mevcut!")
        prog["phase"] = "embed"
        save_progress(prog)
        return cache

    sess = create_session()

    for i, doc_id in enumerate(missing, 1):
        print(f"  [{i}/{len(missing)}] ID={doc_id} … ", end="", flush=True)
        for attempt in range(MAX_RETRIES):
            try:
                r = sess.get(
                    API_BASE + "/getDokuman",
                    params={"id": doc_id, "arananKelime": ""},
                    timeout=30,
                )
                if r.status_code == 429:
                    wait = min(90, 15 * (attempt + 1))
                    print(f"429, {wait}s…", end="", flush=True)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                text = html_to_text(r.text)
                if text and len(text) > 100:
                    cache[doc_id] = text
                    fetched.add(doc_id)
                    print(f"[v] {len(text):,} char")
                else:
                    print(f"[!] kısa metin ({len(text)} char)")
                    fetched.add(doc_id)
                break
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(min(30, 3 ** attempt))
                else:
                    print(f"[x] {e}")
                    fetched.add(doc_id)

        # Periyodik kayıt
        if i % 20 == 0:
            save_text_cache(cache)
            prog["texts_fetched"] = list(fetched)
            save_progress(prog)
            print(f"    [SAVE] {len(cache)} metin kaydedildi")

        time.sleep(DELAY_DOC)

        # Session refresh
        if i % 100 == 0:
            sess = create_session()

    save_text_cache(cache)
    prog["texts_fetched"] = list(fetched)
    prog["phase"] = "embed"
    save_progress(prog)
    print(f"\n[OK] {len(cache)} karar metni hazır")
    return cache


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3: Chunk -> Embed -> Pinecone upsert
# ══════════════════════════════════════════════════════════════════════════════
def chunk_text(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + CHUNK_WORDS])
        if chunk.strip():
            chunks.append(chunk)
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def embed_and_upload(prog: dict, text_cache: dict):
    """Metinleri chunk'la, embed et, Pinecone'a yükle."""
    print("\n" + "=" * 60)
    print("PHASE 3: Embedding + Pinecone upload")
    print("=" * 60)

    if not PINECONE_API_KEY:
        sys.exit("[HATA] PINECONE_API_KEY bulunamadı! .env dosyasını kontrol edin.")

    # CSV'den metadata yükle
    import pandas as pd
    df = pd.read_csv(CSV_PATH, dtype=str, encoding="utf-8-sig").fillna("")
    meta_map = {}
    for _, row in df.iterrows():
        meta_map[str(row["id"])] = {
            "esas_no": row.get("esas_no", ""),
            "karar_no": row.get("karar_no", ""),
            "karar_tarihi": row.get("karar_tarihi", ""),
        }

    uploaded = set(prog.get("uploaded_ids", []))
    to_process = {rid: txt for rid, txt in text_cache.items()
                  if rid not in uploaded and len(txt) > 100}

    print(f"  Yüklenecek: {len(to_process)} karar (zaten yüklenen: {len(uploaded)})")
    if not to_process:
        print("  [OK] Tüm kararlar zaten yüklenmiş!")
        return

    # Chunk'la
    print("  Chunk'lar hazırlanıyor…")
    all_chunks, all_meta = [], []
    for rid, text in to_process.items():
        meta = meta_map.get(rid, {})
        header = f"Danıştay VDDK E:{meta.get('esas_no','')} K:{meta.get('karar_no','')} T:{meta.get('karar_tarihi','')}"
        full_text = header + "\n\n" + text
        chunks = chunk_text(full_text)
        for c_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_meta.append({
                "doc_id":       rid,
                "chunk_idx":    c_idx,
                "esas_no":      meta.get("esas_no", ""),
                "karar_no":     meta.get("karar_no", ""),
                "karar_tarihi": meta.get("karar_tarihi", ""),
                "source":       "danistay_vddk",
                "snippet":      text[:300],
            })
    print(f"  {len(all_chunks):,} chunk hazır ({len(to_process)} karar)")

    # Embed
    print("  Embedding modeli yükleniyor…")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL_NAME)

    print("  Embedding hesaplanıyor…")
    embeddings = model.encode(
        all_chunks,
        batch_size=ENCODE_BATCH,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"  [OK] {len(embeddings)} embedding hazır")

    # Pinecone upsert
    print("  Pinecone'a yükleniyor…")
    from pinecone import Pinecone
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(host=PINECONE_HOST) if PINECONE_HOST else pc.Index(PINECONE_INDEX)

    vectors = []
    batch_count = 0
    for i, (emb, meta) in enumerate(zip(embeddings, all_meta)):
        vectors.append({
            "id":       f"dan_{meta['doc_id']}_c{meta['chunk_idx']}",
            "values":   emb.tolist(),
            "metadata": meta,
        })
        if len(vectors) >= UPSERT_BATCH:
            index.upsert(vectors=vectors, namespace=NAMESPACE)
            batch_count += 1
            vectors = []
            if batch_count % 10 == 0:
                print(f"    {batch_count * UPSERT_BATCH:,} / {len(all_chunks):,} chunk yüklendi")

    if vectors:
        index.upsert(vectors=vectors, namespace=NAMESPACE)

    # İşarette
    for rid in to_process:
        uploaded.add(rid)
    prog["uploaded_ids"] = list(uploaded)
    prog["phase"] = "done"
    save_progress(prog)

    print(f"\n[DONE] Tamamlandı! {len(all_chunks):,} chunk -> Pinecone '{PINECONE_INDEX}' namespace='{NAMESPACE}'")
    print(f"   {len(uploaded)} karar toplam yüklendi.")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Danıştay VDDK -> Pinecone upload")
    ap.add_argument("--collect-only", action="store_true", help="Sadece karar listesini topla")
    ap.add_argument("--text-only", action="store_true", help="Sadece metinleri çek")
    ap.add_argument("--embed-only", action="store_true", help="Mevcut metinlerle embed+yükle")
    ap.add_argument("--resume", action="store_true", help="Kaldığı yerden devam")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)

    prog = load_progress() if args.resume else {
        "phase": "collect", "last_page": 0, "total": 0,
        "collected_ids": [], "texts_fetched": [], "uploaded_ids": []
    }

    if args.collect_only:
        collect_all_records(prog)
        return

    if args.text_only:
        if not prog.get("collected_ids"):
            print("Önce --collect-only çalıştırın veya resume ile devam edin.")
            return
        fetch_texts(prog)
        return

    if args.embed_only:
        cache = load_text_cache()
        if not cache:
            print("Text cache boş! Önce metinleri çekin.")
            return
        embed_and_upload(prog, cache)
        return

    # Full pipeline
    if prog["phase"] == "collect" or not args.resume:
        collect_all_records(prog)

    if prog["phase"] in ("collect", "texts"):
        text_cache = fetch_texts(prog)
    else:
        text_cache = load_text_cache()

    if prog["phase"] in ("texts", "embed"):
        embed_and_upload(prog, text_cache)

    print("\n" + "=" * 60)
    print("[FIN] Tüm süreç tamamlandı!")
    print("=" * 60)


if __name__ == "__main__":
    main()
