"""
Danistay VDDK -> Pinecone otomatik pipeline.
Metin cek (batch) -> embed -> yukle -> tekrarla.
Her dongude ~200 metin ceker, embed edip yukler.

Kullanim:
    python auto_danistay_pipeline.py
"""
import io, json, os, re, sys, time
from html.parser import HTMLParser
from pathlib import Path

import requests
from dotenv import load_dotenv

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv(override=True)

BASE_DIR   = Path(__file__).parent
OUT_DIR    = BASE_DIR / "output"
CSV_PATH   = OUT_DIR / "danistay_vddk_full.csv"
TEXT_CACHE = OUT_DIR / "danistay_text_cache.json"
PROGRESS   = OUT_DIR / "danistay_pinecone_progress.json"

API_BASE   = "https://karararama.danistay.gov.tr"
DELAY_DOC  = 3.0
MAX_RETRIES = 4
BATCH_SIZE  = 200       # her dongude kac metin cekilecek
NAMESPACE   = "danistay"

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_HOST    = os.getenv("PINECONE_HOST", "")
PINECONE_INDEX   = os.getenv("PINECONE_INDEX_NAME", "turkish-law")
EMBED_MODEL_NAME = "intfloat/multilingual-e5-large"
CHUNK_WORDS      = 300
OVERLAP_WORDS    = 50
UPSERT_BATCH     = 100


# -- HTML parser --
class _TE(HTMLParser):
    def __init__(self):
        super().__init__()
        self._p, self._s = [], False
    def handle_starttag(self, t, a):
        if t in ("script","style","head"): self._s = True
        if t in ("br","p","div"): self._p.append("\n")
    def handle_endtag(self, t):
        if t in ("script","style","head"): self._s = False
        if t in ("p","div","li"): self._p.append("\n")
    def handle_data(self, d):
        if not self._s: self._p.append(d)
    def text(self):
        return re.sub(r"\n{3,}", "\n\n", "".join(self._p)).strip()

def html2text(h):
    p = _TE(); p.feed(h); t = p.text()
    if "<" in t and ">" in t:
        p2 = _TE(); p2.feed(t); return p2.text()
    return t


def load_json(path):
    if path.exists():
        try: return json.loads(path.read_text("utf-8"))
        except: pass
    return {}

def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), "utf-8")


def create_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "tr-TR,tr;q=0.9",
        "Referer": API_BASE + "/",
    })
    s.get(API_BASE + "/", timeout=30)
    return s


def fetch_one_text(sess, doc_id):
    for attempt in range(MAX_RETRIES):
        try:
            r = sess.get(API_BASE + "/getDokuman",
                         params={"id": doc_id, "arananKelime": ""},
                         timeout=30)
            if r.status_code == 429:
                wait = min(90, 15 * (attempt + 1))
                print(f" 429({wait}s)", end="", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return html2text(r.text)
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(min(20, 3 ** attempt))
            else:
                return ""
    return ""


def chunk_text(text):
    words = text.split()
    if not words: return []
    chunks, step = [], CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        c = " ".join(words[start:start+CHUNK_WORDS])
        if c.strip(): chunks.append(c)
        if start + CHUNK_WORDS >= len(words): break
    return chunks


def main():
    import pandas as pd

    # Yuklenecek ID'leri oku
    if not CSV_PATH.exists():
        print(f"CSV bulunamadi: {CSV_PATH}")
        return
    df = pd.read_csv(CSV_PATH, dtype=str, encoding="utf-8-sig").fillna("")
    all_ids = df["id"].tolist()
    meta_map = {row["id"]: row.to_dict() for _, row in df.iterrows()}
    print(f"CSV: {len(all_ids)} kayit")

    cache = load_json(TEXT_CACHE)
    prog = load_json(PROGRESS)
    uploaded = set(prog.get("uploaded_ids", []))
    print(f"Cache: {len(cache)} metin | Pinecone: {len(uploaded)} yuklu")

    # Metin eksik olanlar
    missing = [rid for rid in all_ids if rid not in cache and len(rid) > 3]
    print(f"Eksik metin: {len(missing)}")

    if missing:
        print(f"\n--- METIN CEKME (batch={BATCH_SIZE}) ---")
        sess = create_session()
        batch = missing[:BATCH_SIZE]
        fetched = 0
        for i, doc_id in enumerate(batch, 1):
            print(f"  [{i}/{len(batch)}] {doc_id}", end="", flush=True)
            text = fetch_one_text(sess, doc_id)
            if text and len(text) > 50:
                cache[doc_id] = text
                fetched += 1
                print(f" OK({len(text)})")
            else:
                cache[doc_id] = ""  # bos olarak kaydet tekrar denemesin
                print(f" SKIP({len(text)})")

            if i % 25 == 0:
                save_json(TEXT_CACHE, cache)
                print(f"    [SAVE] {len(cache)} metin")

            time.sleep(DELAY_DOC)

            # Session refresh
            if i % 80 == 0:
                sess = create_session()

        save_json(TEXT_CACHE, cache)
        print(f"  {fetched} yeni metin cekildi (toplam cache: {len(cache)})")

    # Embed edilmemis metinler
    to_embed = {rid: txt for rid, txt in cache.items()
                if rid not in uploaded and len(txt) > 100}
    print(f"\n--- EMBEDDING ({len(to_embed)} karar) ---")

    if not to_embed:
        print("Yeni yuklenecek metin yok.")
        return

    # Chunk
    all_chunks, all_meta = [], []
    for rid, text in to_embed.items():
        meta = meta_map.get(rid, {})
        header = f"Danistay VDDK E:{meta.get('esas_no','')} K:{meta.get('karar_no','')} T:{meta.get('karar_tarihi','')}"
        for c_idx, chunk in enumerate(chunk_text(header + "\n\n" + text)):
            all_chunks.append(chunk)
            all_meta.append({
                "doc_id": rid,
                "chunk_idx": c_idx,
                "esas_no": meta.get("esas_no", ""),
                "karar_no": meta.get("karar_no", ""),
                "karar_tarihi": meta.get("karar_tarihi", ""),
                "source": "danistay_vddk",
                "snippet": text[:300],
            })
    print(f"  {len(all_chunks)} chunk ({len(to_embed)} karar)")

    # Embed
    print("  Model yukleniyor...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL_NAME)
    print("  Encoding...")
    embeddings = model.encode(all_chunks, batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    print(f"  {len(embeddings)} embedding hazir")

    # Pinecone upsert
    print("  Pinecone upload...")
    from pinecone import Pinecone
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(host=PINECONE_HOST) if PINECONE_HOST else pc.Index(PINECONE_INDEX)

    vectors = []
    for emb, meta in zip(embeddings, all_meta):
        vectors.append({
            "id": f"dan_{meta['doc_id']}_c{meta['chunk_idx']}",
            "values": emb.tolist(),
            "metadata": meta,
        })
        if len(vectors) >= UPSERT_BATCH:
            index.upsert(vectors=vectors, namespace=NAMESPACE)
            vectors = []
    if vectors:
        index.upsert(vectors=vectors, namespace=NAMESPACE)

    for rid in to_embed:
        uploaded.add(rid)
    prog["uploaded_ids"] = list(uploaded)
    save_json(PROGRESS, prog)

    valid = len([t for t in cache.values() if len(t) > 100])
    print(f"\n=== SONUC ===")
    print(f"  Toplam cache: {len(cache)} | Gecerli metin: {valid}")
    print(f"  Pinecone yuklu: {len(uploaded)} karar | {len(all_chunks)} chunk")
    print(f"  Kalan eksik: {len(all_ids) - len(cache)}")


if __name__ == "__main__":
    main()
