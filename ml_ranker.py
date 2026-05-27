"""
GİB Özelge ML Modülleri

1. Kategori Sınıflandırıcı  — TF-IDF + LogisticRegression
2. Etkileşim Kaydedici      — LTR için örtük geri bildirim (open/save)
3. LTR Yeniden Sıralayıcı   — GradientBoosting (min 50 etkileşim gerekir)
"""

from __future__ import annotations

import json
import os
import pickle
import re
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
INTER_FILE = os.path.join(OUTPUT_DIR, "interactions.jsonl")
RANKER_PKL = os.path.join(OUTPUT_DIR, "ltr_model.pkl")
CAT_PKL    = os.path.join(OUTPUT_DIR, "cat_model.pkl")
LTR_MIN_N  = 50   # LTR eğitimi için gereken minimum etkileşim sayısı


def _clean(text: str) -> str:
    return re.sub(r"[^\w\s]", " ", str(text).lower()).strip()


# ─── 1. Kategori Sınıflandırıcı ──────────────────────────────────────────────

def train_category_model(df: pd.DataFrame) -> Pipeline | None:
    """
    kanun_adi hedefini (baslik + konu) özelliklerinden tahmin eden TF-IDF + LR pipeline'ı eğitir.
    En az 10 örnekli kategoriler dahil edilir. Sonuç CAT_PKL'e kaydedilir.
    """
    valid = df[df["kanun_adi"].notna() & df["kanun_adi"].str.strip().ne("")].copy()
    counts = valid["kanun_adi"].value_counts()
    valid  = valid[valid["kanun_adi"].isin(counts[counts >= 10].index)]
    if len(valid) < 100:
        return None

    texts  = (valid["baslik"].fillna("") + " " + valid["konu"].fillna("")).apply(_clean)
    labels = valid["kanun_adi"]

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30_000, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        ("clf",   LogisticRegression(max_iter=500, C=5, solver="saga", n_jobs=-1)),
    ])
    pipe.fit(texts, labels)

    with open(CAT_PKL, "wb") as fh:
        pickle.dump(pipe, fh)
    return pipe


def load_category_model() -> Pipeline | None:
    if not os.path.exists(CAT_PKL):
        return None
    with open(CAT_PKL, "rb") as fh:
        return pickle.load(fh)


def predict_categories(query: str, model: Pipeline,
                       top_k: int = 3) -> list[tuple[str, float]]:
    """En olası kanun kategorilerini [(ad, olasılık)] olarak döndürür (%5+ olanlar)."""
    if not model or not query.strip():
        return []
    try:
        proba   = model.predict_proba([_clean(query)])[0]
        classes = model.classes_
        top_i   = np.argsort(proba)[-top_k:][::-1]
        return [(classes[i], round(float(proba[i]), 3))
                for i in top_i if proba[i] > 0.05]
    except Exception:
        return []


# ─── 2. Etkileşim Kaydedici ──────────────────────────────────────────────────

def log_interaction(query: str, df_idx: int, rank: int,
                    action: str, score: float = 0.0) -> None:
    """action: 'open' | 'save'"""
    try:
        entry = {
            "ts":     time.time(),
            "query":  query[:200],
            "df_idx": int(df_idx),
            "rank":   int(rank),
            "action": action,
            "score":  float(score),
        }
        with open(INTER_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def load_interactions() -> list[dict]:
    if not os.path.exists(INTER_FILE):
        return []
    rows = []
    try:
        with open(INTER_FILE, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    pass
    except Exception:
        pass
    return rows


def interaction_count() -> int:
    return len(load_interactions())


# ─── 3. LTR Model ────────────────────────────────────────────────────────────

def _feat(rank: int, score: float) -> list[float]:
    """Özellik vektörü: [ters-sıra, normalize-puan]"""
    return [1.0 / (rank + 1), float(score) / 500.0]


def train_ltr() -> dict | None:
    """
    Etkileşim loglarından GradientBoosting LTR modeli eğitir.
    open/save → pozitif (1), diğer görünümler → negatif (0).
    """
    rows = load_interactions()
    if len(rows) < LTR_MIN_N:
        return None

    X = [_feat(r["rank"], r.get("score", 0.0)) for r in rows]
    y = [1 if r["action"] in ("open", "save") else 0 for r in rows]

    if len(set(y)) < 2:
        return None

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = GradientBoostingClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
    )
    clf.fit(X_tr, y_tr)
    acc    = round(clf.score(X_te, y_te), 3)
    bundle = {"model": clf, "accuracy": acc, "n_samples": len(rows)}

    with open(RANKER_PKL, "wb") as fh:
        pickle.dump(bundle, fh)
    return bundle


def load_ltr() -> dict | None:
    if not os.path.exists(RANKER_PKL):
        return None
    with open(RANKER_PKL, "rb") as fh:
        return pickle.load(fh)


def rerank(results: list[dict], model) -> list[dict]:
    """LTR modeliyle sonuçları yeniden sıralar; hata durumunda orijinal liste döner."""
    if not model or not results:
        return results
    try:
        feats = [_feat(r["rank"], r.get("score", 0.0)) for r in results]
        proba = model.predict_proba(feats)[:, 1]
        ranked = sorted(zip(results, proba), key=lambda x: x[1], reverse=True)
        return [
            {**r, "rank": i, "ltr_score": round(float(p), 3)}
            for i, (r, p) in enumerate(ranked, 1)
        ]
    except Exception:
        return results
