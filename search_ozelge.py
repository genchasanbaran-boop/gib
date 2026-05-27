"""
GİB Özelge Hukuki Arama Motoru
BM25 + Pinecone Hybrid arama — 18.000+ özelge
"""

import argparse
import glob
import os
import pickle
import re
import sys
import logging

import pandas as pd
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from dotenv import load_dotenv

import config
import turkish_stem

load_dotenv()

# Eğer modül olarak içe aktarıldıysa (örn. MCP sunucusu), tüm print çıktılarını sys.stderr'e yönlendir.
# Bu sayede stdio MCP kanalının (sys.stdout) kirlenmesini ve Cursor bağlantısının kopmasını engelleriz.
if __name__ != "__main__":
    import builtins
    def print(*args, **kwargs):
        kwargs.setdefault('file', sys.stderr)
        try:
            builtins.print(*args, **kwargs)
        except UnicodeEncodeError:
            safe_args = [str(arg).encode('ascii', errors='replace').decode('ascii') for arg in args]
            builtins.print(*safe_args, **kwargs)
else:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

OUTPUT_DIR          = config.OUTPUT_DIR
INDEX_FILE          = config.INDEX_FILE
PINECONE_API_KEY    = config.PINECONE_API_KEY
PINECONE_INDEX_NAME = config.PINECONE_INDEX_NAME
PINECONE_HOST       = config.PINECONE_HOST
USE_PINECONE        = config.USE_PINECONE
TOP_N               = config.TOP_N_DEFAULT
RRF_K               = config.RRF_K  # Reciprocal Rank Fusion sabiti


# ── Yardımcı Fonksiyonlar ─────────────────────────────────────────────────────

def _latest_csv() -> str:
    """output/ içindeki en güncel ozelgeler_tam_*.csv dosyasını bulur."""
    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_tam_*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_*.csv")))
    if not files:
        sys.exit("HATA: output/ dizininde özelge CSV bulunamadı.")
    return files[-1]


def _txt_dir_for(csv_path: str) -> str:
    return csv_path.replace(".csv", "_txt")


def _safe_filename(name: str) -> str:
    bad = set(r'\/:*?"<>|') | set(range(32))
    result = "".join("_" if (ord(c) in bad or c in bad) else c for c in name)
    return result.strip("_ ") or "unnamed"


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


# ── Pinecone Yardımcıları ─────────────────────────────────────────────────────

def _card_summary(row: pd.Series, max_len: int = 200) -> str:
    konu  = str(row.get("konu",         "") or "").strip()
    baslik = str(row.get("baslik",      "") or "").strip()
    metin  = str(row.get("icerik_metin","") or "").strip()
    if len(konu) >= 40:
        return konu[:max_len]
    if metin:
        lines = [ln.strip() for ln in metin.split("\n") if len(ln.strip()) > 60]
        if lines:
            return lines[0][:max_len]
    return baslik[:max_len]


def init_pinecone():
    """Pinecone index nesnesini döndürür; başarısızsa None."""
    if not USE_PINECONE:
        return None, None
    try:
        from pinecone import Pinecone
        from sentence_transformers import SentenceTransformer
        pc    = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(host=PINECONE_HOST) if PINECONE_HOST else pc.Index(PINECONE_INDEX_NAME)
        model = SentenceTransformer("intfloat/multilingual-e5-large")
        target = PINECONE_HOST or PINECONE_INDEX_NAME
        print(f"Pinecone baglantisi kuruldu -> {target}")
        return index, model
    except Exception as exc:
        print(f"[UYARI] Pinecone başlatılamadı: {exc}", file=sys.stderr)
        return None, None


def _chunk_text(text: str, chunk_words: int = 300, overlap_words: int = 50) -> list[str]:
    """Metni örtüşen kelime gruplarına böler."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = chunk_words - overlap_words
    for start in range(0, len(words), step):
        chunk = " ".join(words[start: start + chunk_words])
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_words >= len(words):
            break
    return chunks


def upload_to_pinecone(df: pd.DataFrame, model, pinecone_index,
                       encode_batch: int = 256, upsert_batch: int = 100) -> None:
    """Her özelgeyi chunk'lara böler, batch encode eder, Pinecone'a yükler."""

    # 1. Tüm chunk'ları ve meta verilerini topla
    print("Chunk'lar hazırlanıyor…")
    all_chunks, all_meta = [], []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Chunking", unit="özelge"):
        baslik = str(row.get("baslik",       "") or "").strip()
        konu   = str(row.get("konu",         "") or "").strip()
        metin  = str(row.get("icerik_metin", "") or "").strip()
        full   = " ".join(p for p in [baslik, konu, metin] if p)
        chunks = _chunk_text(full)
        ozelge_no    = str(row.get("ozelge_no", ""))[:100]
        baslik_short = baslik[:200]
        summary      = _card_summary(row)[:500]
        for c_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_meta.append({
                "df_idx":    idx,
                "chunk_idx": c_idx,
                "ozelge_no": ozelge_no,
                "baslik":    baslik_short,
                "summary":   summary,
            })

    print(f"{len(all_chunks):,} chunk hazır ({len(df):,} özelge). Embedding başlıyor…")

    # 2. Batch encode — tüm chunk'ları tek seferde işle
    embeddings = model.encode(
        all_chunks,
        batch_size=encode_batch,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # 3. Pinecone'a yükle
    print("Pinecone'a yükleniyor…")
    vectors = []
    for i, (emb, meta) in enumerate(tqdm(zip(embeddings, all_meta),
                                         total=len(all_chunks), desc="Upsert")):
        vectors.append({
            "id":     f"doc_{meta['df_idx']}_c{meta['chunk_idx']}",
            "values": emb.tolist(),
            "metadata": meta,
        })
        if len(vectors) >= upsert_batch:
            pinecone_index.upsert(vectors=vectors)
            vectors = []
    if vectors:
        pinecone_index.upsert(vectors=vectors)

    print(f"[OK] Pinecone'a {len(all_chunks):,} chunk yuklendi -> index: {PINECONE_INDEX_NAME}")


def search_pinecone(query: str, pinecone_index, model, top_k: int = TOP_N) -> list:
    """Semantic Pinecone araması; chunk'lar deduplicate edilerek df_idx bazında döner."""
    try:
        vec = model.encode(query, convert_to_tensor=False).tolist()
        # Her özelge birden fazla chunk içerebilir; top_k * 4 çekerek deduplicate ederiz
        results = pinecone_index.query(vector=vec, top_k=top_k * 4, include_metadata=True)
        seen, out = set(), []
        for m in results.get("matches", []):
            df_idx = int(m["metadata"].get("df_idx", -1))
            if df_idx < 0 or df_idx in seen:
                continue
            seen.add(df_idx)
            out.append({"df_idx": df_idx, "score": m["score"]})
            if len(out) >= top_k:
                break
        return out
    except Exception as exc:
        print(f"[UYARI] Pinecone arama hatası: {exc}", file=sys.stderr)
        return []


# ── İndeks ────────────────────────────────────────────────────────────────────

def build_index(df: pd.DataFrame) -> BM25Okapi:
    print(f"BM25 indeksi oluşturuluyor ({len(df):,} kayıt)…")
    corpus = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Tokenize", unit="özelge"):
        text = " ".join([
            str(row.get("baslik",       "") or ""),
            str(row.get("konu",         "") or ""),
            str(row.get("icerik_metin", "") or ""),
        ])
        corpus.append(tokenize(text))

    print("BM25 hesaplanıyor…", flush=True)
    bm25 = BM25Okapi(corpus)

    with open(INDEX_FILE, "wb") as fh:
        pickle.dump(bm25, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Indeks kaydedildi -> {INDEX_FILE}\n")
    return bm25


def load_or_build(df: pd.DataFrame, rebuild: bool = False,
                  pinecone_index=None, model=None) -> BM25Okapi:
    if not rebuild and os.path.exists(INDEX_FILE):
        print("Kaydedilmiş BM25 indeksi yükleniyor…", flush=True)
        with open(INDEX_FILE, "rb") as fh:
            return pickle.load(fh)
    bm25 = build_index(df)
    if rebuild and pinecone_index and model:
        print("Pinecone'a veri yükleniyor…")
        upload_to_pinecone(df, model, pinecone_index)
    return bm25


def check_exact_match(query: str, row: pd.Series) -> bool:
    """
    Sorgudaki tüm anlamlı kelimelerin (en az 2 karakterli) belgede geçmesini doğrular.
    Türkçe NLP stemming modülünü entegre ederek, kelimelerin köklerinin geçmesini yeterli görür (fuzzy/soft match).
    """
    def _normalize(s: str) -> str:
        # turkish_stem modülünün normalizasyonunu kullan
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



def search_top(bm25: BM25Okapi, df: pd.DataFrame, query: str, n: int = TOP_N,
               pinecone_index=None, model=None, exact_match: bool = True) -> list:
    """BM25 + Pinecone Hybrid Arama — Reciprocal Rank Fusion."""
    use_rrf = bool(pinecone_index and model)
    pool    = max(n * 8, 200) if exact_match else n * 3

    # ── BM25 ──────────────────────────────────────────────────────────────────
    scores      = bm25.get_scores(tokenize(query))
    top_idx     = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:pool]
    bm25_rank_of  = {}
    bm25_score_of = {}
    result_map    = {}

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
        }

    # ── Pinecone (semantic) ────────────────────────────────────────────────────
    pine_rank_of = {}
    if use_rrf:
        # Sorguyu anlamsal/bağlamsal olarak genişlet (Query Expansion)
        semantic_query = query
        try:
            import summarizer
            if summarizer.is_ai_available():
                # Sorguyu yasal ve anlamsal terimlerle zenginleştir
                semantic_query = summarizer.ai_rewrite_query(query)
        except Exception:
            pass

        for pine_rank, m in enumerate(search_pinecone(semantic_query, pinecone_index, model, pool), 1):
            idx = m["df_idx"]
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
                    }
                else:
                    result_map[idx]["source"] = "hybrid"


    # ── Füzyon & Sıralama ─────────────────────────────────────────────────────
    if use_rrf:
        all_idx = set(bm25_rank_of) | set(pine_rank_of)

        def _rrf(idx: int) -> float:
            s = 0.0
            if idx in bm25_rank_of:
                s += 1.0 / (RRF_K + bm25_rank_of[idx])
            if idx in pine_rank_of:
                s += 1.25 / (RRF_K + pine_rank_of[idx])
            return s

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


# ── Tam Metin Görüntüleme ─────────────────────────────────────────────────────

def show_full(row: pd.Series, txt_dir: str) -> None:
    name = row["ozelge_no"].strip()
    if not name or name == "nan":
        name = str(int(row["id"]))
    path = os.path.join(txt_dir, _safe_filename(name) + ".txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            print(fh.read())
    else:
        # TXT yoksa CSV'deki icerik_metin ile yedek
        metin = str(row.get("icerik_metin", ""))
        header = (
            f"Özelge No : {row['ozelge_no']}\n"
            f"Tarih     : {row['tarih']}\n"
            f"Başlık    : {row['baslik']}\n"
            f"Konu      : {row['konu']}\n\n"
            + "─" * 60 + "\n\n"
        )
        print(header + metin)


# ── Ana Program ───────────────────────────────────────────────────────────────

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser(description="GİB özelge hukuki arama motoru")
    p.add_argument("--rebuild", action="store_true",
                   help="BM25 indeksini yeniden oluştur (CSV değişmişse)")
    p.add_argument("--pinecone-upload", action="store_true",
                   help="Veriyi Pinecone'a (yeniden) yükle — PINECONE_API_KEY gerekli")
    p.add_argument("--csv",     default=None,
                   help="Kullanılacak CSV (varsayılan: en güncel ozelgeler_tam_*.csv)")
    p.add_argument("--top",     type=int, default=TOP_N,
                   help=f"Gösterilecek sonuç sayısı (varsayılan: {TOP_N})")
    args = p.parse_args()

    csv_path = args.csv or _latest_csv()
    txt_dir  = _txt_dir_for(csv_path)

    print(f"Veri : {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")

    # Pinecone başlat (API anahtarı varsa)
    pinecone_index, embedding_model = init_pinecone()

    # Sadece Pinecone yüklemesi isteniyorsa
    if args.pinecone_upload:
        if not pinecone_index:
            sys.exit("HATA: Pinecone başlatılamadı. PINECONE_API_KEY ve model adını kontrol edin.")
        upload_to_pinecone(df, embedding_model, pinecone_index)
        sys.exit(0)

    rebuild_with_pine = args.rebuild and bool(pinecone_index)
    bm25 = load_or_build(df, rebuild=args.rebuild,
                         pinecone_index=pinecone_index if rebuild_with_pine else None,
                         model=embedding_model if rebuild_with_pine else None)

    mode = "BM25 + Pinecone Hybrid" if pinecone_index else "BM25"
    SEP  = "═" * 62
    SEP2 = "─" * 62
    print("\n" + SEP)
    print("  GİB Özelge Hukuki Arama Motoru")
    print(f"  {len(df):,} özelge indekslendi  |  Mod: {mode}  |  Çıkmak için: q")
    print(SEP)

    while True:
        try:
            query = input("\nSorgu » ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nÇıkılıyor.")
            break

        if not query or query.lower() in ("q", "quit", "exit", "çık"):
            break

        results = search_top(bm25, df, query, n=args.top,
                             pinecone_index=pinecone_index,
                             model=embedding_model)
        hits    = [r for r in results if r["score"] > 0]

        if not hits:
            print("Eşleşen sonuç bulunamadı.")
            continue

        print(f"\n{SEP2}")
        print(f"  En alakalı {len(hits)} özelge — '{query}'")
        print(SEP2)
        for r in hits:
            no   = (r["ozelge_no"] or f"ID:{r['id']}")[:45]
            konu = (r["konu"] or r["baslik"])[:65]
            print(f"  [{r['rank']:2}]  {r['tarih']}  |  {no}")
            print(f"        {konu}")
            print(f"        Alaka puanı: {r['score']:.2f}")
        print(SEP2)

        try:
            choice = input(
                f"\nTam metni görmek için [1-{len(hits)}] girin "
                f"(Enter = yeni arama): "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not choice:
            continue

        try:
            sel = int(choice)
            hit = next((r for r in hits if r["rank"] == sel), None)
            if hit:
                print(f"\n{SEP}")
                show_full(df.iloc[hit["df_idx"]], txt_dir)
                print(SEP)
            else:
                print(f"Geçersiz seçim: {sel}")
        except ValueError:
            pass


if __name__ == "__main__":
    main()
