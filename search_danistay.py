#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Danıştay Karar İndeksleyici ve Arama Motoru
Yerel BM25 İndeksi ile Danıştay kararlarında sıfır maliyetli arama yapar.
"""

import os
import sys
import pickle
import re
import pandas as pd
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
CSV_PATH = os.path.join(OUTPUT_DIR, "danistay_kararlari.csv")
INDEX_PATH = os.path.join(OUTPUT_DIR, "bm25_index_danistay.pkl")
TOP_N = 10

def tokenize(text: str) -> list[str]:
    """Noktalama işaretlerini ayırır, küçük harfe çevirir."""
    if not text:
        return []
    return re.sub(r"[^\w\s]", " ", text.lower()).split()

def build_index(df: pd.DataFrame) -> BM25Okapi:
    """Danıştay kararları için BM25 indeksi oluşturur."""
    print(f"Danıştay BM25 indeksi oluşturuluyor ({len(df):,} kayıt)...")
    corpus = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Tokenize Karar"):
        text = " ".join([
            str(row.get("esas_no", "")),
            str(row.get("karar_no", "")),
            str(row.get("baslik", "")),
            str(row.get("konu", "")),
            str(row.get("karar_metni", ""))
        ])
        corpus.append(tokenize(text))

    bm25 = BM25Okapi(corpus)
    with open(INDEX_PATH, "wb") as fh:
        pickle.dump(bm25, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Danıştay İndeksi başarıyla kaydedildi → {INDEX_PATH}")
    return bm25

def load_or_build(df: pd.DataFrame, rebuild: bool = False) -> BM25Okapi:
    """Kaydedilmiş indeksi yükler veya yeniden oluşturur."""
    if not rebuild and os.path.exists(INDEX_PATH):
        try:
            with open(INDEX_PATH, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass
    return build_index(df)

def search_danistay_top(query: str, n: int = TOP_N) -> list[dict]:
    """Danıştay kararlarında BM25 araması yapar."""
    if not os.path.exists(CSV_PATH):
        return []

    try:
        df = pd.read_csv(CSV_PATH, encoding="utf-8-sig").fillna("")
    except Exception:
        return []

    if df.empty:
        return []

    bm25 = load_or_build(df)
    scores = bm25.get_scores(tokenize(query))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]

    results = []
    for rank, idx in enumerate(top_idx, 1):
        score = scores[idx]
        if score <= 0:
            continue
        row = df.iloc[idx]
        results.append({
            "rank": rank,
            "score": round(score, 2),
            "esas_no": str(row.get("esas_no", "")),
            "karar_no": str(row.get("karar_no", "")),
            "tarih": str(row.get("tarih", ""))[:10],
            "baslik": str(row.get("baslik", "")),
            "konu": str(row.get("konu", "")),
            "url": str(row.get("url", "")),
            "karar_metni": str(row.get("karar_metni", ""))
        })
    return results

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        print("HATA: Henüz taranmış Danıştay kararı bulunmamaktadır. Lütfen önce danistay_scraper.py çalıştırın.")
        sys.exit(1)

    df_data = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    build_index(df_data)
