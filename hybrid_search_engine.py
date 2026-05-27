"""
Hibrit Arama Motoru — Türkçe Hukuki Belge Erişim Sistemi
=========================================================
BM25 + Dense Vector (KNN) + Knowledge Graph + Claude Sorgu Genişletme

5 temel modül:
  1. TurkishPreprocessor   — Zeyrek (Zemberek-NLP) morfolojik analiz ve lemmatizasyon
  2. ElasticsearchIndexManager — Türkçe analizörlü ES indeks tasarımı
  3. KnowledgeGraph         — SQLite ilişkisel bilgi grafiği (Recursive CTE)
  4. ClaudeQueryExpander    — Anthropic Claude ile CoT/HyDE sorgu genişletme
  5. HybridSearchEngine     — BM25 + KNN araması, RRF füzyonu, nihai sıralama

Kullanım:
    # Tek seferlik indeksleme
    python hybrid_search_engine.py --index

    # Etkileşimli arama
    python hybrid_search_engine.py --search "KDV iade süreci"

    # Knowledge Graph oluşturma
    python hybrid_search_engine.py --build-graph

    # Durum raporu
    python hybrid_search_engine.py --status
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import sqlite3
import sys
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv(override=True)

# ─── Loglama Yapılandırması ──────────────────────────────────────────────────
# Tüm modüller aynı logger'ı kullanarak tutarlı çıktı sağlar.
# Seviye ayarı: DEBUG geliştirme, INFO üretim ortamı için uygundur.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger("hybrid_search")

# ─── Ortam Değişkenleri ─────────────────────────────────────────────────────
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
ES_HOST = os.getenv("ELASTICSEARCH_HOST", "http://localhost:9200")
ES_INDEX_NAME = os.getenv("ES_INDEX_NAME", "gib_ozelge")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-large"
)
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
KNOWLEDGE_GRAPH_DB = os.path.join(OUTPUT_DIR, "knowledge_graph.db")
RRF_K = 60  # Reciprocal Rank Fusion yumuşatma sabiti


# ═══════════════════════════════════════════════════════════════════════════════
# MODÜL 1: TÜRKÇE MORFOLOJİK TEMİZLİK VE LEMMATİZASYON
# ═══════════════════════════════════════════════════════════════════════════════
# Zeyrek, Zemberek-NLP'nin Python sarmalayıcısıdır (JPype tabanlı).
# Morfolojik analiz → disambiguation → lemma çıkarımı zinciri uygular.
# Neden Zeyrek: JPype'ın doğrudan yönetimi yerine, stabil Python API'si
# JVM yaşam döngüsünü otomatik yönetir ve thread-safety sağlar.
# ═══════════════════════════════════════════════════════════════════════════════


# Türkçe stop-words listesi: Hukuki metinlerde sık geçen ancak anlam taşımayan
# bağlaçlar, edatlar ve yardımcı fiiller. Bu liste BM25 ve vektör aramanın
# gürültüsünü azaltarak precision'ı artırır.
TURKISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "acaba", "ama", "ancak", "arada", "aslında", "az", "bazı", "belki",
        "ben", "bana", "beni", "benim", "beri", "bile", "bir", "birçok",
        "biri", "birkaç", "birkez", "birşey", "birşeyi", "biz", "bize",
        "bizden", "bizi", "bizim", "böyle", "böylece", "bu", "buna", "bunda",
        "bundan", "bunlar", "bunları", "bunların", "bunu", "bunun", "burada",
        "çok", "çünkü", "da", "daha", "dahi", "de", "defa", "değil", "diğer",
        "diye", "dolayı", "dolayısıyla", "dört", "edecek", "eden", "eder",
        "edilecek", "ediliyor", "edilmiş", "ediyor", "eğer", "elde", "en",
        "etmesi", "etti", "ettiği", "ettiğini", "gibi", "göre", "hala",
        "hangi", "hatta", "hem", "henüz", "hep", "hepsi", "her", "herhangi",
        "herkes", "herkese", "herkesin", "hiç", "hiçbir", "için", "içinde",
        "iki", "ile", "ilgili", "ise", "işte", "itibaren", "kadar", "karşın",
        "kendi", "kendine", "kendini", "kendisi", "kendisine", "kendisini",
        "ki", "kim", "kime", "kimi", "kimse", "mu", "mü", "mı", "nasıl",
        "ne", "neden", "nedir", "nerde", "nerede", "nereye", "niye", "niçin",
        "o", "olan", "olarak", "oldu", "olduğu", "olduğunu", "olduklarını",
        "olmak", "olması", "olmayan", "olmaz", "olsa", "olsun", "olup",
        "olur", "olursa", "oluyor", "on", "ona", "ondan", "onlar", "onlara",
        "onlardan", "onları", "onların", "onu", "onun", "orada", "oysa",
        "öte", "ötürü", "öyle", "pek", "rağmen", "sana", "sanki", "sen",
        "senden", "seni", "senin", "siz", "sizden", "size", "sizi", "sizin",
        "sonra", "şey", "şeyi", "şeyler", "şimdi", "şöyle", "şu", "şuna",
        "şunları", "şunu", "ta", "tamam", "tüm", "tümü", "üç", "üzere",
        "var", "vardı", "ve", "veya", "ya", "yani", "yapacak", "yapılan",
        "yapılması", "yapıyor", "yapmak", "yaptı", "yaptığı", "yaptığını",
        "yaptıkları", "yine", "yoksa", "zaten", "zira",
    }
)


class TurkishPreprocessor:
    """
    Türkçe metin ön-işleme ve morfolojik analiz sınıfı.

    Zeyrek (Zemberek-NLP Python wrapper) kullanarak:
      1. Karakter normalizasyonu (I→ı, İ→i, Türkçe özel durumlar)
      2. Noktalama/emoji/URL/sayı temizliği
      3. Morfolojik analiz ve disambiguation
      4. Lemmatizasyon (kök/gövde çıkarımı)
      5. Stop-word filtreleme
    """

    def __init__(self, use_stemmer: bool = True):
        self._analyzer = None
        self._use_stemmer = use_stemmer

        # Türkçe büyük-küçük harf dönüşüm tablosu
        # Standart Python lower() Türkçe I/İ dönüşümünü yanlış yapar.
        # "I".lower() → "i" (yanlış, doğrusu "ı")
        # Bu tablo Unicode code point bazında doğru dönüşüm sağlar.
        self._tr_lower_map = str.maketrans(
            "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ",
            "abcçdefgğhıijklmnoöprsştuüvyz",
        )

        # URL, emoji ve özel karakter temizleme desenleri (precompile)
        self._url_re = re.compile(r"https?://\S+|www\.\S+")
        self._email_re = re.compile(r"\S+@\S+\.\S+")
        self._emoji_re = re.compile(
            r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
            r"\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
            r"\U00002702-\U000027B0\U000024C2-\U0001F251]+",
            flags=re.UNICODE,
        )
        # Sayı + ölçü birimi kalıpları (örn: "3065 sayılı", "%18", "5.000 TL")
        self._number_unit_re = re.compile(
            r"\d+[\.,]?\d*\s*(?:TL|tl|₺|%|sayılı|nolu|no\.?lu)", re.IGNORECASE
        )
        # Saf sayılar (hukuki referans dışındakiler)
        self._pure_number_re = re.compile(r"\b\d+[\.,]?\d*\b")

    def _get_analyzer(self):
        """Zeyrek MorphAnalyzer'ı lazy-init eder. İlk çağrıda ~2sn JVM yükleme süresi olur."""
        if self._analyzer is None:
            try:
                import zeyrek
                self._analyzer = zeyrek.MorphAnalyzer()
                logger.info("Zeyrek MorphAnalyzer başlatıldı")
            except ImportError:
                logger.warning(
                    "zeyrek paketi bulunamadı. 'pip install zeyrek' ile yükleyin. "
                    "Fallback: basit suffix stripping kullanılacak."
                )
            except Exception as exc:
                logger.warning("Zeyrek başlatma hatası: %s — fallback aktif", exc)
        return self._analyzer

    def turkish_lower(self, text: str) -> str:
        """Türkçe'ye özgü büyük-küçük harf dönüşümü uygular."""
        return text.translate(self._tr_lower_map)

    def clean_text(self, text: str) -> str:
        """
        Ham metni temizler:
          - URL ve e-posta adresleri kaldırılır
          - Emojiler kaldırılır
          - Noktalama işaretleri boşluğa dönüştürülür
          - Ardışık boşluklar tekile indirgenir
        Sayı+birim kalıpları (kanun numaraları gibi) korunur.
        """
        text = self._url_re.sub(" ", text)
        text = self._email_re.sub(" ", text)
        text = self._emoji_re.sub(" ", text)

        # Kanun numarası referanslarını koru (örn: "213 sayılı", "3065 sayılı")
        # Regex sub callback kullanarak offset kayması bug'ını gideriyoruz.
        preserved: dict[str, str] = {}
        counter = 0

        def replace_with_placeholder(m):
            nonlocal counter
            placeholder = f" __NUM{counter}__ "
            preserved[placeholder.strip()] = m.group()
            counter += 1
            return placeholder

        text = self._number_unit_re.sub(replace_with_placeholder, text)

        # Saf sayıları kaldır (kanun ref olmayan)
        text = self._pure_number_re.sub(" ", text)

        # Korunan ifadeleri geri yükle
        for ph, original in preserved.items():
            text = text.replace(ph, original)

        # Noktalama → boşluk (alfanumerik + Türkçe karakterler hariç)
        text = re.sub(r"[^\w\sçğıöşüÇĞİÖŞÜ]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text


    @lru_cache(maxsize=16384)
    def lemmatize_word(self, word: str) -> str:
        """
        Tek bir kelimenin lemmasını (sözlük formunu) döndürür.
        Zeyrek ile morfolojik analiz → disambiguation → en iyi lemma seçimi.
        Başarısız olursa basit suffix-stripping fallback uygulanır.
        """
        w = self.turkish_lower(word.strip())
        if not w or len(w) < 2:
            return w

        analyzer = self._get_analyzer()
        if analyzer is not None:
            try:
                results = analyzer.lemmatize(w)
                if results and results[0] and len(results[0]) >= 2:
                    lemmas = results[0][1]
                    if lemmas:
                        best = self._pick_best_lemma(lemmas, original=w)
                        # Fiil mastar ekini kaldır: yapmak→yap, gelmek→gel
                        if best.endswith("mak") and len(best) > 3:
                            return best[:-3]
                        if best.endswith("mek") and len(best) > 3:
                            return best[:-3]
                        return self.turkish_lower(best)
            except Exception:
                pass

        return self._suffix_strip_fallback(w)

    def _pick_best_lemma(self, lemmas: list[str], original: str = "") -> str:
        """
        Zeyrek birden fazla lemma adayı döndürdüğünde en uygununu seçer.
        Seçim hiyerarşisi:
          1. Orijinal kelime zaten bir lemma ise (gelir, indirim, matrah)
          2. Orijinal kelimenin öneki olan en uzun lemma
          3. Fiil kökü (-mak/-mek ile biten)
          4. Özel isim olmayan en uzun isim
          5. İlk lemma (fallback)
        """
        orig = self.turkish_lower(original)

        for l in lemmas:
            if self.turkish_lower(l) == orig:
                return l

        common = [l for l in lemmas if l and l[0].islower()]

        if common:
            prefix_matches = [l for l in common if orig.startswith(self.turkish_lower(l))]
            if prefix_matches:
                return max(prefix_matches, key=len)

        verbs = [l for l in lemmas if l.endswith(("mak", "mek"))]
        if verbs:
            if common:
                verb_roots = {self.turkish_lower(v[:-3]) for v in verbs}
                for c in sorted(common, key=len, reverse=True):
                    for vr in verb_roots:
                        if vr.startswith(self.turkish_lower(c)):
                            return c
            return min(verbs, key=len)

        if common:
            return max(common, key=len)

        return lemmas[0]

    @staticmethod
    def _suffix_strip_fallback(w: str) -> str:
        """
        Zeyrek başarısız olduğunda basit Türkçe ek atma.
        Hâl ekleri, iyelik ekleri ve çoğul eklerini en uzundan başlayarak atar.
        Bu yaklaşım over-stemming riski taşır ancak recall'ı artırır.
        """
        suffixes = [
            "lerin", "ların", "ları", "leri",
            "ler", "lar",
            "nın", "nin", "nun", "nün",
            "ın", "in", "un", "ün",
            "dan", "den", "tan", "ten",
            "da", "de", "ta", "te",
            "ya", "ye", "na", "ne",
            "sı", "si", "su", "sü",
            "ı", "i", "u", "ü",
            "a", "e",
        ]
        for s in suffixes:
            if w.endswith(s) and len(w) - len(s) >= 2:
                return w[: -len(s)]
        return w

    def preprocess(self, text: str, remove_stopwords: bool = True) -> list[str]:
        """
        Tam metin ön-işleme pipeline'ı:
          1. Türkçe küçük harfe dönüştür
          2. Metin temizliği (URL, emoji, noktalama)
          3. Tokenizasyon (boşluktan böl)
          4. Lemmatizasyon (her token için)
          5. Stop-word filtreleme
          6. Kısa token filtreleme (< 2 karakter)
        """
        text = self.turkish_lower(text)
        text = self.clean_text(text)
        tokens = text.split()

        if self._use_stemmer:
            tokens = [self.lemmatize_word(t) for t in tokens]

        if remove_stopwords:
            tokens = [t for t in tokens if t not in TURKISH_STOPWORDS]

        tokens = [t for t in tokens if len(t) >= 2]
        return tokens

    def preprocess_to_string(self, text: str, remove_stopwords: bool = True) -> str:
        """Ön-işlenmiş token listesini boşlukla birleştirilmiş string olarak döndürür."""
        return " ".join(self.preprocess(text, remove_stopwords))


# ═══════════════════════════════════════════════════════════════════════════════
# MODÜL 2: ELASTICSEARCH İNDEKS TASARIMI VE ESNEK SİNONİM YÖNETİMİ
# ═══════════════════════════════════════════════════════════════════════════════
# Neden Elasticsearch:
#   - BM25 skorlama yerleşik ve optimize edilmiştir
#   - dense_vector alanı ile aynı indekste KNN araması yapılabilir
#   - Custom analizörler (asciifolding, synonym_graph) arama kalitesini artırır
#   - Multi-field mapping ile hem köklenmiş hem ham metin indekslenir
#
# asciifolding + preserve_original: "özelge" hem "ozelge" hem "özelge" olarak
# indekslenir. Kullanıcı diyakritik (Türkçe karakter) yazmasa bile eşleşir.
#
# synonym_graph: Arama zamanında (search_analyzer) uygulanır, böylece
# sinonim listesi güncellendığinde yeniden indeksleme gerekmez.
# ═══════════════════════════════════════════════════════════════════════════════

# Hukuki alan sinonimleri — Türk vergi hukuku terminolojisi
# Elasticsearch Solr formatı: "terim1, terim2 => kanonik_form"
# veya eşdeğer eşleme: "terim1, terim2, terim3"
LEGAL_SYNONYMS: list[str] = [
    "KDV, katma değer vergisi, KDVK",
    "ÖTV, özel tüketim vergisi, ÖTVK",
    "GVK, gelir vergisi kanunu, gelir vergisi",
    "KVK, kurumlar vergisi kanunu, kurumlar vergisi",
    "VUK, vergi usul kanunu",
    "DVK, damga vergisi kanunu, damga vergisi",
    "MTV, motorlu taşıtlar vergisi",
    "EVK, emlak vergisi kanunu, emlak vergisi",
    "AATUHK, amme alacakları, 6183",
    "stopaj, tevkifat, kesinti",
    "matrah, vergi matrahı, matraha",
    "mükellef, vergi mükellefi, yükümlü",
    "beyanname, vergi beyannamesi",
    "tebliğ, tebligat",
    "itiraz, uzlaşma, dava",
    "istisna, muafiyet",
    "indirim, mahsup",
    "fatura, belge, vesika",
    "iade, vergi iadesi",
    "ceza, vergi cezası, usulsüzlük",
    "tarh, tahakkuk, tahsil",
    "yoklama, inceleme, denetim",
    "tapu, tapu harcı",
    "kira, kira geliri, gayrimenkul sermaye iradı",
    "ücret, ücret geliri",
    "serbest meslek, serbest meslek kazancı",
    "ticari kazanç, ticari kar",
    "kentsel dönüşüm, 6306, riskli yapı",
    "değer artışı, değer artış kazancı",
    "veraset, veraset ve intikal vergisi",
    "harç, harçlar kanunu",
]


class ElasticsearchIndexManager:
    """
    Elasticsearch indeks oluşturma ve yönetim sınıfı.

    Türkçe analizörler, sinonim grafı, çoklu alan (multi-field) yapısı
    ve dense_vector alanı ile hibrit arama altyapısı kurar.
    """

    def __init__(
        self,
        es_host: str = ES_HOST,
        index_name: str = ES_INDEX_NAME,
        embedding_dim: int = EMBEDDING_DIM,
        synonyms: list[str] | None = None,
        preprocessor: TurkishPreprocessor | None = None,
    ):
        self._es_host = es_host
        self._index_name = index_name
        self._embedding_dim = embedding_dim
        self._synonyms = synonyms or LEGAL_SYNONYMS
        self._preprocessor = preprocessor or TurkishPreprocessor()
        self._client = None

    def _get_client(self):
        """Elasticsearch istemcisini lazy-init eder."""
        if self._client is None:
            from elasticsearch import Elasticsearch

            self._client = Elasticsearch(
                self._es_host,
                request_timeout=60,
                max_retries=3,
                retry_on_timeout=True,
            )
            if not self._client.ping():
                raise ConnectionError(
                    f"Elasticsearch'e bağlanılamadı: {self._es_host}"
                )
            logger.info("Elasticsearch bağlantısı kuruldu: %s", self._es_host)
        return self._client

    def _build_settings(self) -> dict:
        """
        Elasticsearch indeks ayarlarını oluşturur.

        Analizör zinciri:
          indeksleme: turkish_custom → [turkish_lowercase, asciifolding(preserve), turkish_stop, turkish_stemmer]
          arama:      turkish_search → [turkish_lowercase, asciifolding(preserve), synonym_graph, turkish_stop, turkish_stemmer]

        synonym_graph arama zamanında uygulanır:
          - Avantaj: Sinonim güncellemesi indeks rebuild gerektirmez
          - lenient: true → Geçersiz sinonim satırlarında tüm indeks yerine sadece o satır atlanır.
            Bu, JVM circuit breaker'ın tetiklenmesini önler ve sinonim dosyası
            hatalı formatta olsa bile aramanın devam etmesini sağlar.
        """
        return {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "char_filter": {
                    # Türkçe karakter normalizasyonu: I→ı, İ→i
                    "turkish_char_filter": {
                        "type": "mapping",
                        "mappings": [
                            "I => ı",
                            "İ => i",
                            "\\u0130 => i",  # İ (dot above)
                            "\\u0049 => ı",  # I (Latin capital)
                        ],
                    }
                },
                "filter": {
                    # ASCII folding: Diyakritik karakterleri ASCII karşılığına dönüştürür
                    # preserve_original: true → "özelge" hem "ozelge" hem "özelge" olarak indekslenir
                    # Bu sayede kullanıcı Türkçe karakter yazmasa da eşleşme sağlanır
                    "turkish_ascii_folding": {
                        "type": "asciifolding",
                        "preserve_original": True,
                    },
                    # Türkçe stop-words filtresi
                    "turkish_stop": {
                        "type": "stop",
                        "stopwords": "_turkish_",
                    },
                    # Türkçe stemmer: Elasticsearch'ün yerleşik Snowball stemmer'ı
                    "turkish_stemmer": {
                        "type": "stemmer",
                        "language": "turkish",
                    },
                    # Sinonim grafı: Arama zamanında (search_analyzer) çalışır
                    # Neden synonym_graph ve synonym değil:
                    #   synonym_graph çok kelimeli sinonim eşleşmelerini (multi-word)
                    #   token grafı olarak doğru modellerken, synonym düz token listesi üretir.
                    #   "katma değer vergisi" → "KDV" gibi çok-kelimeli eşleşmeler
                    #   synonym_graph ile position-aware olarak çalışır.
                    # lenient: true → Circuit breaker koruması:
                    #   Geçersiz formatlı sinonim satırı tüm indeksi çökertmek yerine atlanır.
                    #   Büyük sinonim dosyalarında JVM heap taşmasını önler.
                    "legal_synonym_graph": {
                        "type": "synonym_graph",
                        "synonyms": self._synonyms,
                        "lenient": True,
                    },
                },
                "analyzer": {
                    # İndeksleme analizörü — sinonim uygulanmaz (tek kaynak gerçeği)
                    "turkish_custom": {
                        "type": "custom",
                        "char_filter": ["turkish_char_filter"],
                        "tokenizer": "standard",
                        "filter": [
                            "lowercase",
                            "turkish_ascii_folding",
                            "turkish_stop",
                            "turkish_stemmer",
                        ],
                    },
                    # Arama analizörü — sinonim grafı aktif
                    # Böylece "KDV" araması "katma değer vergisi" sonuçlarını da döndürür
                    "turkish_search": {
                        "type": "custom",
                        "char_filter": ["turkish_char_filter"],
                        "tokenizer": "standard",
                        "filter": [
                            "lowercase",
                            "turkish_ascii_folding",
                            "legal_synonym_graph",
                            "turkish_stop",
                            "turkish_stemmer",
                        ],
                    },
                    # Köklenmiş (stemmed) arama analizörü — synonym olmadan
                    "turkish_stemmed": {
                        "type": "custom",
                        "char_filter": ["turkish_char_filter"],
                        "tokenizer": "standard",
                        "filter": [
                            "lowercase",
                            "turkish_ascii_folding",
                            "turkish_stemmer",
                        ],
                    },
                },
            },
        }

    def _build_mapping(self) -> dict:
        """
        Elasticsearch mapping yapısını oluşturur.

        Çoklu alan (multi-field) tasarımı:
          baslik, konu, icerik_metin → her biri 3 alt alanla indekslenir:
            - .stemmed  : turkish_custom analizörü (köklenmiş, BM25 aramasında)
            - .raw      : keyword (exact match, aggregation, sıralama)
            - (ana alan) : turkish_custom ile indeks, turkish_search ile arama

        dense_vector: KNN (k-nearest neighbors) araması için embedding alanı.
          - dims: Embedding boyutu (multilingual-e5-large → 1024)
          - index: true → HNSW indeksi otomatik oluşturulur
          - similarity: cosine → Normalize edilmiş vektörler için optimal
        """
        # Tekrarlanan çoklu alan tanımını DRY (Don't Repeat Yourself) tutmak
        # için yardımcı şablon
        def _text_multifield(boost: float = 1.0) -> dict:
            return {
                "type": "text",
                "analyzer": "turkish_custom",
                "search_analyzer": "turkish_search",
                "boost": boost,
                "fields": {
                    "stemmed": {
                        "type": "text",
                        "analyzer": "turkish_stemmed",
                    },
                    "raw": {
                        "type": "keyword",
                        "ignore_above": 512,
                    },
                },
            }

        return {
            "properties": {
                # Belge meta verileri
                "ozelge_no": {"type": "keyword"},
                "tarih": {"type": "date", "format": "yyyy-MM-dd||yyyy/MM/dd||epoch_millis"},
                "kaynak": {"type": "keyword"},

                # Çoklu alan metin alanları — boost değerleri BM25 skora etki eder
                # Başlık en yüksek boost: Başlıktaki eşleşme en güçlü sinyal
                "baslik": _text_multifield(boost=3.0),
                "konu": _text_multifield(boost=2.5),
                "icerik_metin": _text_multifield(boost=1.0),

                # Mevzuat referansları — faceted arama ve filtreleme için keyword
                "kanun_no": {"type": "keyword"},
                "kanun_adi": {"type": "keyword"},
                "ilgili_maddeler": {"type": "keyword"},

                # Lemmatize edilmiş metin — preprocessor çıktısı
                # BM25 aramasında isteğe bağlı olarak kullanılabilir
                "lemmatized_text": {
                    "type": "text",
                    "analyzer": "turkish_custom",
                },

                # Dense vector — KNN (semantic) arama için
                "embedding": {
                    "type": "dense_vector",
                    "dims": self._embedding_dim,
                    "index": True,
                    "similarity": "cosine",
                },

                # Özet — Claude veya Gemini tarafından üretilmiş AI özeti
                "ai_summary": {
                    "type": "text",
                    "analyzer": "turkish_custom",
                    "search_analyzer": "turkish_search",
                },

                # Orijinal CSV satır indeksi — mevcut sistemle uyumluluk
                "df_idx": {"type": "integer"},
            }
        }

    def create_index(self, delete_if_exists: bool = False) -> bool:
        """
        Elasticsearch indeksini oluşturur.
        delete_if_exists=True ise mevcut indeks silinir ve yeniden oluşturulur.
        """
        es = self._get_client()

        if es.indices.exists(index=self._index_name):
            if delete_if_exists:
                logger.warning("Mevcut indeks siliniyor: %s", self._index_name)
                es.indices.delete(index=self._index_name)
            else:
                logger.info("İndeks zaten mevcut: %s", self._index_name)
                return False

        body = {
            "settings": self._build_settings(),
            "mappings": self._build_mapping(),
        }
        es.indices.create(index=self._index_name, body=body)
        logger.info("İndeks oluşturuldu: %s", self._index_name)
        return True

    def index_documents(
        self,
        df: pd.DataFrame,
        embedding_model=None,
        batch_size: int = 200,
    ) -> int:
        """
        DataFrame'deki belgeleri Elasticsearch'e toplu (bulk) indeksler.

        Her belge için:
          1. Orijinal alanlar (baslik, konu, icerik_metin) multi-field olarak indekslenir
          2. Lemmatize edilmiş metin ayrı bir alana yazılır
          3. Embedding modeli varsa dense_vector üretilir

        Bulk API kullanımı: Tek tek indeksleme yerine batch insert ile
        ağ round-trip sayısı azaltılır (~10x hız artışı).
        """
        from elasticsearch.helpers import bulk

        es = self._get_client()
        indexed = 0
        actions = []

        for idx, row in df.iterrows():
            baslik = str(row.get("baslik", "") or "").strip()
            konu = str(row.get("konu", "") or "").strip()
            metin = str(row.get("icerik_metin", "") or "").strip()

            # Lemmatize: başlık + konu + içerik birleştirilerek tek metin
            full_text = " ".join(p for p in [baslik, konu, metin] if p)
            lemmatized = self._preprocessor.preprocess_to_string(full_text)

            doc: dict[str, Any] = {
                "_index": self._index_name,
                "_id": str(idx),
                "ozelge_no": str(row.get("ozelge_no", "") or "").strip(),
                "tarih": str(row.get("tarih", "") or "").strip()[:10] or None,
                "baslik": baslik,
                "konu": konu,
                "icerik_metin": metin,
                "kanun_no": str(row.get("kanun_no", "") or "").strip(),
                "kanun_adi": str(row.get("kanun_adi", "") or "").strip(),
                "ilgili_maddeler": str(row.get("ilgili_maddeler", "") or "").strip(),
                "lemmatized_text": lemmatized,
                "df_idx": int(idx),
            }

            actions.append(doc)

            if len(actions) >= batch_size:
                success, errors = bulk(es, actions, raise_on_error=False)
                indexed += success
                if errors:
                    logger.warning("Bulk indeksleme hataları: %d", len(errors))
                actions = []
                logger.info("İndekslendi: %d / %d", indexed, len(df))

        # Kalan dokümanlar
        if actions:
            success, _ = bulk(es, actions, raise_on_error=False)
            indexed += success

        # Embedding'leri ayrı batch'te güncelle (bellek optimizasyonu)
        if embedding_model is not None:
            self._update_embeddings(df, embedding_model, batch_size=128)

        es.indices.refresh(index=self._index_name)
        logger.info("Toplam %d belge indekslendi: %s", indexed, self._index_name)
        return indexed

    def _update_embeddings(
        self, df: pd.DataFrame, model, batch_size: int = 128
    ) -> None:
        """
        Belgelerin dense_vector alanlarını batch encode ile günceller.
        Tüm metni bir seferde encode etmek yerine batch'ler halinde işleyerek
        GPU/CPU bellek taşmasını önler.
        """
        from elasticsearch.helpers import bulk

        es = self._get_client()

        texts = []
        indices = []
        for idx, row in df.iterrows():
            baslik = str(row.get("baslik", "") or "").strip()
            konu = str(row.get("konu", "") or "").strip()
            metin = str(row.get("icerik_metin", "") or "").strip()
            full = " ".join(p for p in [baslik, konu, metin[:500]] if p)
            texts.append(full)
            indices.append(idx)

        logger.info("Embedding üretiliyor: %d belge", len(texts))
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start: start + batch_size]
            batch_idx = indices[start: start + batch_size]

            embeddings = model.encode(
                batch_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            actions = []
            for i, (doc_idx, emb) in enumerate(zip(batch_idx, embeddings)):
                actions.append(
                    {
                        "_op_type": "update",
                        "_index": self._index_name,
                        "_id": str(doc_idx),
                        "doc": {"embedding": emb.tolist()},
                    }
                )

            bulk(es, actions, raise_on_error=False)
            logger.info(
                "Embedding güncellendi: %d / %d",
                min(start + batch_size, len(texts)),
                len(texts),
            )

    def get_index_stats(self) -> dict:
        """İndeks istatistiklerini döndürür."""
        es = self._get_client()
        if not es.indices.exists(index=self._index_name):
            return {"exists": False}
        stats = es.indices.stats(index=self._index_name)
        idx_stats = stats["indices"][self._index_name]["primaries"]
        return {
            "exists": True,
            "doc_count": idx_stats["docs"]["count"],
            "size_bytes": idx_stats["store"]["size_in_bytes"],
            "size_mb": round(idx_stats["store"]["size_in_bytes"] / 1024 / 1024, 1),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# MODÜL 3: KAVRAMSAL İLİŞKİ VE BİLGİ GRAFİĞİ (Knowledge Graph)
# ═══════════════════════════════════════════════════════════════════════════════
# Neden Knowledge Graph:
#   BM25 ve vektör araması "kelime" bazlı çalışır. Ancak hukuki alanda kavramlar
#   arasında hiyerarşik ilişkiler vardır:
#     - "KDV iadesi" → üst kavram "KDV" → ilişkili kavram "ÖTV"
#     - "Madde 11" → üst kavram "VUK" → alt kavram "tebligat"
#
#   Knowledge Graph, bu ilişkileri explicit (açık) bağlar olarak tutar ve
#   arama sorgusunu ilişkili kavramlarla zenginleştirir.
#
# SQLite seçiminin gerekçesi:
#   - Sıfır yapılandırma, tek dosya veritabanı
#   - Recursive CTE desteği (multi-hop traversal için)
#   - Mevcut sisteme ek bağımlılık getirmez
#   - 100K'dan az düğüm için PostgreSQL'e gerek yoktur
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class Entity:
    """Bilgi grafiğindeki bir düğüm (varlık)."""
    id: int = 0
    name: str = ""
    entity_type: str = ""  # "kanun", "madde", "kavram", "vergi_turu", "disiplin"
    metadata: dict = field(default_factory=dict)


@dataclass
class Relation:
    """İki varlık arasındaki yönlü ilişki."""
    source_id: int = 0
    target_id: int = 0
    relation_type: str = ""  # "alt_dali", "iliskili_kanun_maddesi", "sinonim", "ust_kavram"
    weight: float = 1.0


class KnowledgeGraph:
    """
    SQLite tabanlı ilişkisel bilgi grafiği.

    Tablolar:
      entities  — Düğümler (kanun, madde, kavram, vergi türü)
      relations — Yönlü kenarlar (alt_dalı, ilişkili_kanun_maddesi, vb.)

    Temel özellikler:
      - Recursive CTE ile multi-hop traversal (1. ve 2. derece ilişkiler)
      - Mevcut mevzuat_map.json'dan otomatik besleme
      - Sorgu zenginleştirme için ilişkili kavram çıkarımı
    """

    def __init__(self, db_path: str = KNOWLEDGE_GRAPH_DB):
        self._db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._ensure_schema()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path)
            self._conn.row_factory = sqlite3.Row
            # WAL modu: Eşzamanlı okuma/yazma performansını artırır
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def _ensure_schema(self) -> None:
        """
        Veritabanı şemasını oluşturur (yoksa).

        entities tablosu:
          - id: Otomatik artan birincil anahtar
          - name: Varlık adı (benzersiz + tip kombinasyonu)
          - entity_type: Varlık türü (kanun, madde, kavram, vergi_turu, disiplin)
          - metadata_json: Ek bilgiler (JSON string)

        relations tablosu:
          - source_id, target_id: Foreign key → entities
          - relation_type: İlişki türü
          - weight: İlişki ağırlığı (RRF boost'ta kullanılır)
          - UNIQUE constraint: Aynı ilişkinin tekrar eklenmesini önler
        """
        conn = self._get_conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS entities (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT    NOT NULL,
                entity_type   TEXT    NOT NULL DEFAULT '',
                metadata_json TEXT    DEFAULT '{}',
                UNIQUE(name, entity_type)
            );

            CREATE INDEX IF NOT EXISTS idx_entity_name
                ON entities(name);
            CREATE INDEX IF NOT EXISTS idx_entity_type
                ON entities(entity_type);

            CREATE TABLE IF NOT EXISTS relations (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id     INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                target_id     INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                relation_type TEXT    NOT NULL DEFAULT '',
                weight        REAL    NOT NULL DEFAULT 1.0,
                UNIQUE(source_id, target_id, relation_type)
            );

            CREATE INDEX IF NOT EXISTS idx_rel_source
                ON relations(source_id);
            CREATE INDEX IF NOT EXISTS idx_rel_target
                ON relations(target_id);
            """
        )
        conn.commit()

    def upsert_entity(
        self, name: str, entity_type: str, metadata: dict | None = None
    ) -> int:
        """Varlık ekler veya günceller; ID'sini döndürür."""
        conn = self._get_conn()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        conn.execute(
            """
            INSERT INTO entities (name, entity_type, metadata_json)
            VALUES (?, ?, ?)
            ON CONFLICT(name, entity_type) DO UPDATE SET
                metadata_json = excluded.metadata_json
            """,
            (name, entity_type, meta_json),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id FROM entities WHERE name = ? AND entity_type = ?",
            (name, entity_type),
        ).fetchone()
        return row["id"]

    def add_relation(
        self,
        source_id: int,
        target_id: int,
        relation_type: str,
        weight: float = 1.0,
    ) -> None:
        """İki varlık arasında yönlü ilişki ekler. Varsa atlar."""
        conn = self._get_conn()
        conn.execute(
            """
            INSERT OR IGNORE INTO relations (source_id, target_id, relation_type, weight)
            VALUES (?, ?, ?, ?)
            """,
            (source_id, target_id, relation_type, weight),
        )
        conn.commit()

    def find_entity(self, name: str, entity_type: str = "") -> Entity | None:
        """Adına göre varlık arar."""
        conn = self._get_conn()
        if entity_type:
            row = conn.execute(
                "SELECT * FROM entities WHERE name = ? AND entity_type = ?",
                (name, entity_type),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM entities WHERE name = ?", (name,)
            ).fetchone()
        if not row:
            return None
        return Entity(
            id=row["id"],
            name=row["name"],
            entity_type=row["entity_type"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def get_related(
        self, entity_name: str, max_depth: int = 2, limit: int = 30
    ) -> list[dict]:
        """
        Recursive CTE ile multi-hop ilişkili varlıkları getirir.

        Recursive CTE (Common Table Expression) çalışma prensibi:
          1. Base case: Başlangıç varlığının doğrudan ilişkileri (depth=1)
          2. Recursive step: Her derinlikte yeni ilişkiler eklenir (depth+1)
          3. Sonlandırma: max_depth'e ulaşıldığında durur

        Neden Recursive CTE:
          - Uygulama katmanında N ayrı sorgu yerine tek SQL ile çözüm
          - SQLite optimizer graph traversal'ı verimli planlar
          - Döngü koruması: DISTINCT + depth limiti ile sonsuz döngü önlenir
        """
        conn = self._get_conn()

        # Başlangıç varlığını bul (isim eşleşmesi, büyük/küçük harf duyarsız)
        start = conn.execute(
            "SELECT id FROM entities WHERE LOWER(name) = LOWER(?)",
            (entity_name,),
        ).fetchone()

        if not start:
            return []

        start_id = start["id"]

        # Recursive CTE: Grafik üzerinde genişlik-öncelikli (BFS) traversal
        query = """
            WITH RECURSIVE graph_walk(entity_id, entity_name, entity_type, depth, path, total_weight) AS (
                -- Base case: Başlangıç düğümü
                SELECT
                    e.id,
                    e.name,
                    e.entity_type,
                    0 AS depth,
                    CAST(e.id AS TEXT) AS path,
                    1.0 AS total_weight
                FROM entities e
                WHERE e.id = ?

                UNION ALL

                -- Recursive step: Her adımda komşu düğümleri ekle
                SELECT
                    e2.id,
                    e2.name,
                    e2.entity_type,
                    gw.depth + 1,
                    gw.path || ',' || CAST(e2.id AS TEXT),
                    gw.total_weight * r.weight
                FROM graph_walk gw
                JOIN relations r ON r.source_id = gw.entity_id
                JOIN entities e2 ON e2.id = r.target_id
                WHERE gw.depth < ?
                  -- Döngü koruması: Zaten ziyaret edilen düğümleri atla
                  AND INSTR(',' || gw.path || ',', ',' || CAST(e2.id AS TEXT) || ',') = 0
            )
            SELECT DISTINCT
                entity_id,
                entity_name,
                entity_type,
                depth,
                total_weight
            FROM graph_walk
            WHERE depth > 0
            ORDER BY depth ASC, total_weight DESC
            LIMIT ?
        """

        rows = conn.execute(query, (start_id, max_depth, limit)).fetchall()
        return [
            {
                "id": r["entity_id"],
                "name": r["entity_name"],
                "type": r["entity_type"],
                "depth": r["depth"],
                "weight": r["total_weight"],
            }
            for r in rows
        ]

    def get_related_concepts(self, keyword: str, max_depth: int = 2) -> list[str]:
        """Bir anahtar kelimeye göre ilişkili kavram isimlerini döndürür."""
        related = self.get_related(keyword, max_depth=max_depth)
        return [r["name"] for r in related]

    def populate_from_mevzuat_map(self, map_path: str | None = None) -> int:
        """
        Mevcut mevzuat_map.json dosyasından Knowledge Graph'ı besler.

        mevzuat_map.json yapısı (mevzuat_mapper.py tarafından üretilir):
          kanunlar: {kanun_no: {ad, ozelge_sayisi, ...}}
          maddeler: {kanun_no-madde: {kanun_no, madde, ozelge_sayisi, ...}}

        Oluşturulan ilişkiler:
          kanun → madde (alt_maddesi)
          kanun ↔ kanun (iliskili_kanun — aynı özelgede geçen kanunlar)
        """
        map_path = map_path or os.path.join(OUTPUT_DIR, "mevzuat_map.json")
        if not os.path.exists(map_path):
            logger.warning("Mevzuat haritası bulunamadı: %s", map_path)
            return 0

        with open(map_path, encoding="utf-8") as f:
            data = json.load(f)

        count = 0
        kanun_ids: dict[str, int] = {}

        # 1. Kanunları entity olarak ekle
        for kanun_no, info in data.get("kanunlar", {}).items():
            ad = info.get("ad", kanun_no)
            eid = self.upsert_entity(
                name=ad or kanun_no,
                entity_type="kanun",
                metadata={"kanun_no": kanun_no, "ozelge_sayisi": info.get("ozelge_sayisi", 0)},
            )
            kanun_ids[kanun_no] = eid
            count += 1

        # 2. Maddeleri entity olarak ekle ve kanunla ilişkilendir
        for madde_key, info in data.get("maddeler", {}).items():
            kanun_no = info.get("kanun_no", "")
            madde = info.get("madde", "")
            madde_name = f"{kanun_no} md.{madde}"

            mid = self.upsert_entity(
                name=madde_name,
                entity_type="madde",
                metadata={"kanun_no": kanun_no, "madde": madde, "ozelge_sayisi": info.get("ozelge_sayisi", 0)},
            )
            count += 1

            # Kanun → Madde ilişkisi
            if kanun_no in kanun_ids:
                self.add_relation(kanun_ids[kanun_no], mid, "alt_maddesi", weight=0.8)
                self.add_relation(mid, kanun_ids[kanun_no], "ust_kanun", weight=0.6)

        # 3. Hukuki alan sinonimleri → kavram ilişkileri
        for synonym_line in LEGAL_SYNONYMS:
            terms = [t.strip() for t in synonym_line.split(",")]
            entity_ids = []
            for term in terms:
                eid = self.upsert_entity(name=term, entity_type="kavram")
                entity_ids.append(eid)
                count += 1
            # Her çift arasında çift yönlü sinonim ilişkisi
            for i, eid_a in enumerate(entity_ids):
                for eid_b in entity_ids[i + 1 :]:
                    self.add_relation(eid_a, eid_b, "sinonim", weight=0.9)
                    self.add_relation(eid_b, eid_a, "sinonim", weight=0.9)

        logger.info("Knowledge Graph'a %d varlık eklendi: %s", count, self._db_path)
        return count

    def stats(self) -> dict:
        """Grafik istatistikleri."""
        conn = self._get_conn()
        e_count = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        r_count = conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
        types = conn.execute(
            "SELECT entity_type, COUNT(*) AS c FROM entities GROUP BY entity_type"
        ).fetchall()
        return {
            "entity_count": e_count,
            "relation_count": r_count,
            "types": {r["entity_type"]: r["c"] for r in types},
        }

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None


# ═══════════════════════════════════════════════════════════════════════════════
# MODÜL 4: CLAUDE DESTEKLİ SORGU GENİŞLETME VE ŞABLON MOTORU
# ═══════════════════════════════════════════════════════════════════════════════
# Neden LLM-destekli sorgu genişletme:
#   Kullanıcı sorgusu genellikle kısa ve belirsizdir ("KDV iade").
#   Claude ile:
#     1. CoT (Chain of Thought): Sorgunun arkasındaki niyeti analiz eder
#     2. HyDE (Hypothetical Document Embedding): Olası bir yanıt paragrafı
#        üretir — bu paragrafın embedding'i, gerçek yanıt belgelerine
#        semantik olarak daha yakındır
#     3. Sinonim ve ilişkili kavram genişletmesi
#
# Deterministik JSON çıktı: Claude'un system prompt'unda JSON yapısı
# zorunlu kılınır. temperature=0 ile tutarlı çıktı sağlanır.
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class ExpandedQuery:
    """Claude sorgu genişletme çıktısı."""
    cleaned_query: str = ""
    synonyms: list[str] = field(default_factory=list)
    related_concepts: list[str] = field(default_factory=list)
    pseudo_paragraph: str = ""
    original_query: str = ""


class ClaudeQueryExpander:
    """
    Anthropic Claude API ile sorgu genişletme modülü.

    Kullanıcı sorgusunu alır ve şu bilgileri üretir:
      - cleaned_query: Temizlenmiş ve odaklanmış anahtar kelimeler
      - synonyms: Hukuki sinonimler ve kısaltma açılımları
      - related_concepts: Kavramsal olarak ilişkili konular
      - pseudo_paragraph: HyDE prensibiyle üretilmiş sahte yanıt paragrafı

    Bu bilgiler Elasticsearch Query DSL'e dönüştürülerek
    BM25 skorunu boost eden "should" blokları oluşturulur.
    """

    # Sorgu genişletme için sistem talimatı
    # CoT prensibi: Claude'a düşünme süreci dayatılır
    # HyDE prensibi: pseudo_paragraph ile olası yanıt üretilir
    SYSTEM_PROMPT = """Sen Türk vergi hukuku ve mali mevzuat alanında uzman bir hukuki arama asistanısın.

Görevin: Kullanıcının arama sorgusunu analiz ederek aşağıdaki JSON yapısını üretmek.

Düşünme süreci (Chain of Thought):
1. Sorgunun arkasındaki hukuki niyeti anla
2. İlgili kanun, madde, kavram ve terimleri belirle
3. Hukuki sinonimleri ve kısaltma açılımlarını listele
4. Olası bir GİB özelge yanıtı paragrafı yaz (HyDE)

ZORUNLU JSON ÇIKTI FORMATI (başka metin ekleme):
{
  "cleaned_query": "Ana anahtar kelimeler (Türkçe, kısa ve net)",
  "synonyms": ["sinonim1", "sinonim2", "kısaltma açılımı"],
  "related_concepts": ["ilişkili kavram1", "ilişkili madde referansı"],
  "pseudo_paragraph": "Bu konuda GİB'in muhtemel görüşünü içeren 2-3 cümlelik hukuki paragraf"
}

Kurallar:
- synonyms: En fazla 8 terim. Hukuki kısaltmalar (KDV↔Katma Değer Vergisi) dahil.
- related_concepts: En fazla 6 kavram. İlgili kanun maddeleri, üst/alt kavramlar.
- pseudo_paragraph: 50-120 kelime arası. Gerçekçi hukuki dil kullan.
- Sadece JSON döndür, açıklama ekleme."""

    def __init__(
        self,
        api_key: str = ANTHROPIC_API_KEY,
        model: str = ANTHROPIC_MODEL,
        knowledge_graph: KnowledgeGraph | None = None,
    ):
        self._api_key = api_key
        self._model = model
        self._kg = knowledge_graph
        self._client = None

    def _get_client(self):
        """Anthropic istemcisini lazy-init eder."""
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY ortam değişkeni ayarlanmamış. "
                    "Claude sorgu genişletme devre dışı."
                )
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key)
            logger.info("Anthropic Claude istemcisi başlatıldı: %s", self._model)
        return self._client

    def expand_query(self, query: str) -> ExpandedQuery:
        """
        Sorguyu Claude ile genişletir.

        Akış:
          1. Knowledge Graph'tan ilişkili kavramlar çekilir (varsa)
          2. Bu kavramlar prompt'a enjekte edilir (context grounding)
          3. Claude'a JSON yanıt üretmesi istenir
          4. Yanıt parse edilerek ExpandedQuery nesnesi döndürülür
        """
        result = ExpandedQuery(original_query=query, cleaned_query=query)

        # Knowledge Graph zenginleştirmesi (varsa)
        kg_concepts: list[str] = []
        if self._kg:
            for word in query.split():
                concepts = self._kg.get_related_concepts(word.strip(), max_depth=2)
                kg_concepts.extend(concepts)
            kg_concepts = list(dict.fromkeys(kg_concepts))[:10]

        try:
            client = self._get_client()
        except (ValueError, Exception) as exc:
            logger.warning("Claude API kullanılamıyor: %s", exc)
            # Fallback: Knowledge Graph kavramlarını doğrudan kullan
            result.related_concepts = kg_concepts
            return result

        # Kullanıcı mesajı — Knowledge Graph bağlamıyla zenginleştirilmiş
        user_msg = f'Arama sorgusu: "{query}"'
        if kg_concepts:
            user_msg += f"\n\nBilgi grafiğinden ilişkili kavramlar: {', '.join(kg_concepts)}"

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=800,
                temperature=0,
                system=self.SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )

            raw_text = response.content[0].text.strip()

            # JSON çıkarımı: Claude bazen markdown code fence içinde döndürür
            json_match = re.search(r"\{[\s\S]*\}", raw_text)
            if json_match:
                data = json.loads(json_match.group())
                result.cleaned_query = data.get("cleaned_query", query)
                result.synonyms = data.get("synonyms", [])[:8]
                result.related_concepts = data.get("related_concepts", [])[:6]
                result.pseudo_paragraph = data.get("pseudo_paragraph", "")

                # Knowledge Graph kavramlarını da ekle (deduplicate)
                existing = set(result.related_concepts)
                for c in kg_concepts:
                    if c not in existing:
                        result.related_concepts.append(c)
                        existing.add(c)

            logger.info(
                "Sorgu genişletildi: %d sinonim, %d ilişkili kavram",
                len(result.synonyms),
                len(result.related_concepts),
            )

        except json.JSONDecodeError as exc:
            logger.warning("Claude JSON parse hatası: %s", exc)
            result.related_concepts = kg_concepts
        except Exception as exc:
            logger.warning("Claude API hatası: %s", exc)
            result.related_concepts = kg_concepts

        return result

    def build_es_query(
        self,
        expanded: ExpandedQuery,
        top_n: int = 10,
        use_knn: bool = True,
        query_vector: list[float] | None = None,
    ) -> dict:
        """
        ExpandedQuery nesnesinden Elasticsearch Query DSL oluşturur.

        Sorgu yapısı:
          bool:
            must:  → Ana sorgu (cleaned_query) — belge bu terimleri İÇERMELİ
            should: → Boost blokları — belge skorunu artıran opsiyonel eşleşmeler
              - Sinonimler (multi_match, boost=1.5)
              - İlişkili kavramlar (multi_match, boost=1.0)
              - Pseudo paragraph (match, boost=0.8)
            minimum_should_match: 0 → should blokları zorunlu değil

        KNN bloğu (use_knn=True ve query_vector varsa):
          Elasticsearch 8.x+ native KNN araması
          num_candidates: top_n * 10 → HNSW recall'ı artırmak için
        """
        # Ana sorgu — "must" bloğu: Tüm belgelerin bu sorguyu karşılaması gerekir
        must_clauses = [
            {
                "multi_match": {
                    "query": expanded.cleaned_query,
                    "fields": [
                        "baslik^3",
                        "baslik.stemmed^2",
                        "konu^2.5",
                        "konu.stemmed^1.5",
                        "icerik_metin",
                        "icerik_metin.stemmed",
                        "lemmatized_text",
                    ],
                    "type": "best_fields",
                    "operator": "or",
                    "minimum_should_match": "50%",
                }
            }
        ]

        # Boost blokları — "should" bloğu: Eşleşen belgelerin skorunu artırır
        should_clauses = []

        # Sinonim boost: Hukuki terimlerin alternatif formlarını da skor hesabına kat
        if expanded.synonyms:
            should_clauses.append(
                {
                    "multi_match": {
                        "query": " ".join(expanded.synonyms),
                        "fields": ["baslik^2", "konu^1.5", "icerik_metin", "lemmatized_text"],
                        "type": "best_fields",
                        "boost": 1.5,
                    }
                }
            )

        # İlişkili kavram boost: Knowledge Graph'tan gelen kavramlar
        if expanded.related_concepts:
            should_clauses.append(
                {
                    "multi_match": {
                        "query": " ".join(expanded.related_concepts),
                        "fields": ["baslik", "konu", "icerik_metin"],
                        "type": "best_fields",
                        "boost": 1.0,
                    }
                }
            )

        # HyDE boost: Pseudo paragraph ile semantik yakınlık
        # Bu paragraf gerçek belgelerdeki dile benzediği için
        # BM25 eşleşme kalitesini artırır
        if expanded.pseudo_paragraph:
            should_clauses.append(
                {
                    "match": {
                        "icerik_metin": {
                            "query": expanded.pseudo_paragraph,
                            "boost": 0.8,
                        }
                    }
                }
            )

        # Query DSL birleştirme
        query_body: dict[str, Any] = {
            "size": top_n,
            "query": {
                "bool": {
                    "must": must_clauses,
                    "should": should_clauses,
                    "minimum_should_match": 0,
                }
            },
            "_source": [
                "ozelge_no", "tarih", "baslik", "konu",
                "kanun_no", "kanun_adi", "df_idx",
            ],
        }

        # KNN bloğu: Elasticsearch 8.x native approximate KNN
        if use_knn and query_vector:
            query_body["knn"] = {
                "field": "embedding",
                "query_vector": query_vector,
                "k": top_n,
                "num_candidates": top_n * 10,
            }

        return query_body


# ═══════════════════════════════════════════════════════════════════════════════
# MODÜL 5: HİBRİT ARAMA VE RECIPROCAL RANK FUSION (RRF) FÜZYONU
# ═══════════════════════════════════════════════════════════════════════════════
# Neden RRF:
#   BM25 (kelime eşleşmesi) ve KNN (semantik benzerlik) farklı güçlü yönlere sahip:
#     - BM25: Exact keyword match'te üstün, ancak sinonim/parafraz'da zayıf
#     - KNN: Anlam yakınlığında üstün, ancak nadir terimlerde zayıf
#
#   RRF, her iki sıralamayı normalize edilmiş skor yerine RANK bazında birleştirir.
#   Bu, farklı skor dağılımlarını (BM25: 0-50, cosine: 0-1) karşılaştırılabilir kılar.
#
#   Formül: RRF_score(d) = Σ 1/(k + rank_i(d))
#     k=60: Yumuşatma sabiti — düşük sıradaki belgelerin etkisini azaltır
#     Orijinal makale: Cormack, Clarke & Büttcher (2009), SIGIR
#
#   Pinecone ağırlığı 1.25x: Semantik arama, tam eşleşme olmayan ancak
#   kavramsal olarak ilişkili belgeleri yakalar. Bu belgelerin genellikle
#   daha yüksek kullanıcı memnuniyeti sağladığı gözlemlenmiştir.
# ═══════════════════════════════════════════════════════════════════════════════


class HybridSearchEngine:
    """
    Hibrit arama motoru — BM25 + KNN + Knowledge Graph + Claude Query Expansion.

    Arama akışı:
      1. Kullanıcı sorgusu → ClaudeQueryExpander (genişletme)
      2. Genişletilmiş sorgu → Elasticsearch BM25 araması
      3. Sorgu embedding'i → Elasticsearch KNN araması
      4. Knowledge Graph → İlişkili kavram boost
      5. RRF füzyonu → Nihai sıralama (top-10)
    """

    def __init__(
        self,
        es_host: str = ES_HOST,
        index_name: str = ES_INDEX_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        preprocessor: TurkishPreprocessor | None = None,
        knowledge_graph: KnowledgeGraph | None = None,
        query_expander: ClaudeQueryExpander | None = None,
    ):
        self._es_host = es_host
        self._index_name = index_name
        self._embedding_model_name = embedding_model_name
        self._preprocessor = preprocessor or TurkishPreprocessor()
        self._kg = knowledge_graph
        self._expander = query_expander
        self._es_client = None
        self._embedding_model = None

    def _get_es(self):
        if self._es_client is None:
            from elasticsearch import Elasticsearch
            self._es_client = Elasticsearch(
                self._es_host, request_timeout=30, max_retries=2
            )
        return self._es_client

    def _get_embedding_model(self):
        """
        Sentence-transformers embedding modelini lazy-init eder.
        intfloat/multilingual-e5-large: 1024-boyutlu, çok dilli, MTEB benchmarklarda
        Türkçe dahil yüksek performans gösterir.
        """
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(self._embedding_model_name)
            logger.info("Embedding modeli yüklendi: %s", self._embedding_model_name)
        return self._embedding_model

    def _encode_query(self, text: str) -> list[float]:
        """Sorgu metnini dense vector'e dönüştürür."""
        model = self._get_embedding_model()
        return model.encode(text, convert_to_tensor=False).tolist()

    def search_bm25(
        self, query: str, expanded: ExpandedQuery | None = None, top_n: int = 20
    ) -> list[dict]:
        """
        Elasticsearch BM25 kelime eşleşme araması.
        Claude genişletmesi varsa should boost blokları eklenir.
        """
        es = self._get_es()

        if expanded and (expanded.synonyms or expanded.related_concepts):
            # Genişletilmiş sorgu — ClaudeQueryExpander'dan gelen DSL
            if self._expander:
                body = self._expander.build_es_query(
                    expanded, top_n=top_n, use_knn=False
                )
            else:
                body = self._build_basic_query(query, top_n)
        else:
            body = self._build_basic_query(query, top_n)

        try:
            resp = es.search(index=self._index_name, body=body)
            results = []
            for hit in resp["hits"]["hits"]:
                src = hit["_source"]
                results.append(
                    {
                        "df_idx": src.get("df_idx", int(hit["_id"])),
                        "ozelge_no": src.get("ozelge_no", ""),
                        "tarih": src.get("tarih", ""),
                        "baslik": src.get("baslik", ""),
                        "konu": src.get("konu", ""),
                        "score": hit["_score"],
                        "source": "bm25",
                    }
                )
            return results
        except Exception as exc:
            logger.error("BM25 arama hatası: %s", exc)
            return []

    def search_knn(self, query: str, top_n: int = 20) -> list[dict]:
        """
        Elasticsearch dense_vector KNN araması.
        Sorgu metni embedding'e dönüştürülüp cosine similarity ile aranır.
        """
        es = self._get_es()
        query_vec = self._encode_query(query)

        body = {
            "size": top_n,
            "knn": {
                "field": "embedding",
                "query_vector": query_vec,
                "k": top_n,
                "num_candidates": top_n * 10,
            },
            "_source": [
                "ozelge_no", "tarih", "baslik", "konu", "df_idx",
            ],
        }

        try:
            resp = es.search(index=self._index_name, body=body)
            results = []
            for hit in resp["hits"]["hits"]:
                src = hit["_source"]
                results.append(
                    {
                        "df_idx": src.get("df_idx", int(hit["_id"])),
                        "ozelge_no": src.get("ozelge_no", ""),
                        "tarih": src.get("tarih", ""),
                        "baslik": src.get("baslik", ""),
                        "konu": src.get("konu", ""),
                        "score": hit["_score"],
                        "source": "knn",
                    }
                )
            return results
        except Exception as exc:
            logger.error("KNN arama hatası: %s", exc)
            return []

    @staticmethod
    def _build_basic_query(query: str, top_n: int) -> dict:
        """Claude genişletmesi olmadan temel BM25 sorgusu."""
        return {
            "size": top_n,
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": [
                        "baslik^3",
                        "baslik.stemmed^2",
                        "konu^2.5",
                        "konu.stemmed^1.5",
                        "icerik_metin",
                        "icerik_metin.stemmed",
                        "lemmatized_text",
                    ],
                    "type": "best_fields",
                }
            },
            "_source": [
                "ozelge_no", "tarih", "baslik", "konu", "df_idx",
            ],
        }

    @staticmethod
    def reciprocal_rank_fusion(
        result_lists: list[list[dict]],
        weights: list[float] | None = None,
        k: int = RRF_K,
        top_n: int = 10,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion (RRF) ile birden fazla arama sonucunu birleştirir.

        Formül: RRF_score(d) = Σ w_i / (k + rank_i(d))

        Parametreler:
          result_lists: Her biri sıralanmış sonuç listesi olan liste
          weights: Her sonuç listesinin ağırlığı (varsayılan: eşit)
          k: Yumuşatma sabiti (60 — orijinal makaledeki değer)
              Yüksek k → Sıralama farkları daha az etkili (düzleştirme)
              Düşük k → Üst sıradaki sonuçlar çok daha güçlü
          top_n: Döndürülecek sonuç sayısı

        Neden rank-based (skor-based değil):
          BM25 skorları (0-50 aralığında) ve cosine similarity (0-1 aralığında)
          doğrudan karşılaştırılamaz. RRF, sıralama pozisyonunu kullanarak
          bu normalizasyon sorununu tamamen ortadan kaldırır.
        """
        if weights is None:
            weights = [1.0] * len(result_lists)

        # Her belgenin RRF skorunu hesapla
        doc_scores: dict[int, float] = defaultdict(float)
        doc_data: dict[int, dict] = {}

        for list_idx, results in enumerate(result_lists):
            w = weights[list_idx]
            for rank, doc in enumerate(results, 1):
                df_idx = doc["df_idx"]
                # RRF formülü: ağırlık * (1 / (k + rank))
                doc_scores[df_idx] += w / (k + rank)

                # İlk kaynaktan gelen meta veriyi sakla, sonrakiler "hybrid" olarak işaretle
                if df_idx not in doc_data:
                    doc_data[df_idx] = doc.copy()
                else:
                    doc_data[df_idx]["source"] = "hybrid"

        # RRF skoruna göre azalan sırada sırala
        ranked_ids = sorted(doc_scores, key=lambda x: doc_scores[x], reverse=True)

        # Nihai sonuç listesi
        output = []
        for final_rank, df_idx in enumerate(ranked_ids[:top_n], 1):
            entry = doc_data[df_idx].copy()
            entry["rank"] = final_rank
            entry["rrf_score"] = round(doc_scores[df_idx], 6)
            # Normalize edilmiş skor (0-100 aralığına ölçekle — kullanıcı dostu)
            entry["score"] = round(doc_scores[df_idx] * 10000, 1)
            output.append(entry)

        return output

    def search(
        self,
        query: str,
        top_n: int = 10,
        use_claude: bool = True,
        use_knn: bool = True,
        use_kg: bool = True,
        bm25_weight: float = 1.0,
        knn_weight: float = 1.25,
    ) -> dict:
        """
        Ana hibrit arama metodu.

        Akış:
          1. [Opsiyonel] Claude sorgu genişletme
          2. BM25 araması (genişletilmiş sorguyla)
          3. [Opsiyonel] KNN araması (embedding ile)
          4. RRF füzyonu
          5. Knowledge Graph kavram boost (yeniden sıralama)

        Dönüş yapısı:
          {
            "query": orijinal sorgu,
            "expanded": genişletme bilgileri,
            "results": [{rank, score, ozelge_no, tarih, baslik, konu, source}, ...],
            "meta": {bm25_count, knn_count, fused_count, elapsed_ms}
          }
        """
        t0 = time.perf_counter()

        # 1. Sorgu genişletme (Claude + Knowledge Graph)
        expanded = None
        if use_claude and self._expander:
            try:
                expanded = self._expander.expand_query(query)
                logger.info(
                    "Genişletilmiş sorgu: '%s' → sinonim=%d, kavram=%d",
                    expanded.cleaned_query,
                    len(expanded.synonyms),
                    len(expanded.related_concepts),
                )
            except Exception as exc:
                logger.warning("Sorgu genişletme başarısız: %s", exc)

        # 2. BM25 araması
        pool_size = max(top_n * 3, 30)
        bm25_results = self.search_bm25(query, expanded=expanded, top_n=pool_size)

        # 3. KNN araması
        knn_results = []
        if use_knn:
            try:
                knn_query = expanded.pseudo_paragraph if expanded and expanded.pseudo_paragraph else query
                knn_results = self.search_knn(knn_query, top_n=pool_size)
            except Exception as exc:
                logger.warning("KNN araması başarısız: %s", exc)

        # 4. RRF füzyonu
        result_lists = [bm25_results]
        weights = [bm25_weight]
        if knn_results:
            result_lists.append(knn_results)
            weights.append(knn_weight)

        if len(result_lists) > 1:
            fused = self.reciprocal_rank_fusion(
                result_lists, weights=weights, k=RRF_K, top_n=top_n
            )
        else:
            # Tek kaynak — RRF gereksiz, doğrudan sırala
            fused = []
            for rank, doc in enumerate(bm25_results[:top_n], 1):
                d = doc.copy()
                d["rank"] = rank
                d["rrf_score"] = 0.0
                fused.append(d)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "query": query,
            "expanded": {
                "cleaned_query": expanded.cleaned_query if expanded else query,
                "synonyms": expanded.synonyms if expanded else [],
                "related_concepts": expanded.related_concepts if expanded else [],
                "has_pseudo_paragraph": bool(expanded and expanded.pseudo_paragraph),
            },
            "results": fused,
            "meta": {
                "bm25_count": len(bm25_results),
                "knn_count": len(knn_results),
                "fused_count": len(fused),
                "elapsed_ms": elapsed_ms,
                "rrf_k": RRF_K,
                "weights": {"bm25": bm25_weight, "knn": knn_weight},
            },
        }


# ═══════════════════════════════════════════════════════════════════════════════
# YARDIMCI FONKSİYONLAR VE ANA PROGRAM
# ═══════════════════════════════════════════════════════════════════════════════


def _latest_csv() -> str:
    """output/ içindeki en güncel ozelgeler_tam_*.csv dosyasını bulur."""
    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_tam_*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_*.csv")))
    if not files:
        sys.exit("HATA: output/ dizininde özelge CSV bulunamadı.")
    return files[-1]


def cmd_index(args) -> None:
    """Elasticsearch indeksini oluşturur ve belgeleri indeksler."""
    csv_path = args.csv or _latest_csv()
    logger.info("CSV yükleniyor: %s", csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
    logger.info("%d özelge yüklendi.", len(df))

    preprocessor = TurkishPreprocessor()
    manager = ElasticsearchIndexManager(preprocessor=preprocessor)

    manager.create_index(delete_if_exists=args.force)

    embedding_model = None
    if args.with_embeddings:
        from sentence_transformers import SentenceTransformer
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Embedding modeli yüklendi: %s", EMBEDDING_MODEL_NAME)

    count = manager.index_documents(df, embedding_model=embedding_model)
    logger.info("İndeksleme tamamlandı: %d belge", count)


def cmd_build_graph(args) -> None:
    """Knowledge Graph'ı oluşturur."""
    kg = KnowledgeGraph()
    count = kg.populate_from_mevzuat_map()
    stats = kg.stats()
    logger.info(
        "Knowledge Graph oluşturuldu: %d varlık, %d ilişki",
        stats["entity_count"],
        stats["relation_count"],
    )
    kg.close()


def cmd_search(args) -> None:
    """Hibrit arama yapar ve sonuçları gösterir."""
    query = args.query
    if not query:
        logger.error("Arama sorgusu belirtilmedi (--search 'sorgu')")
        return

    # Bileşenleri başlat
    kg = KnowledgeGraph() if os.path.exists(KNOWLEDGE_GRAPH_DB) else None
    expander = ClaudeQueryExpander(knowledge_graph=kg) if ANTHROPIC_API_KEY else None

    engine = HybridSearchEngine(
        preprocessor=TurkishPreprocessor(),
        knowledge_graph=kg,
        query_expander=expander,
    )

    result = engine.search(
        query,
        top_n=args.top,
        use_claude=bool(expander),
        use_knn=args.knn,
    )

    # Sonuçları güzel yazdır
    sep = "═" * 70
    print(f"\n{sep}")
    print(f"  Hibrit Arama Sonuçları — '{query}'")
    print(f"  Mod: BM25{' + KNN' if args.knn else ''}{' + Claude' if expander else ''}")
    print(f"  Süre: {result['meta']['elapsed_ms']}ms | Sonuç: {result['meta']['fused_count']}")
    print(sep)

    if result["expanded"]["synonyms"]:
        print(f"  Sinonimler: {', '.join(result['expanded']['synonyms'])}")
    if result["expanded"]["related_concepts"]:
        print(f"  İlişkili kavramlar: {', '.join(result['expanded']['related_concepts'][:5])}")

    print()
    for r in result["results"]:
        no = r.get("ozelge_no", "?")[:50]
        konu = (r.get("konu") or r.get("baslik", ""))[:70]
        src_tag = {"bm25": "BM25", "knn": "KNN", "hybrid": "HYB"}.get(r.get("source", ""), "?")
        print(f"  [{r['rank']:2}] [{src_tag:>3}]  {r.get('tarih', '')}  |  {no}")
        print(f"         {konu}")
        print(f"         Skor: {r['score']:.1f}")
    print(sep)

    if kg:
        kg.close()


def cmd_status(args) -> None:
    """Sistem durumunu raporlar."""
    sep = "═" * 50
    print(f"\n{sep}")
    print("  Hibrit Arama Motoru — Durum Raporu")
    print(sep)

    # CSV
    try:
        csv_path = _latest_csv()
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        print(f"  CSV        : {csv_path}")
        print(f"  Kayıt      : {len(df):,}")
    except Exception:
        print("  CSV        : Bulunamadı")

    # Elasticsearch
    try:
        manager = ElasticsearchIndexManager()
        stats = manager.get_index_stats()
        if stats["exists"]:
            print(f"  ES İndeks  : {ES_INDEX_NAME} ({stats['doc_count']:,} belge, {stats['size_mb']} MB)")
        else:
            print(f"  ES İndeks  : {ES_INDEX_NAME} (mevcut değil)")
    except Exception as exc:
        print(f"  ES İndeks  : Bağlantı hatası ({exc})")

    # Knowledge Graph
    if os.path.exists(KNOWLEDGE_GRAPH_DB):
        kg = KnowledgeGraph()
        s = kg.stats()
        print(f"  KG         : {s['entity_count']} varlık, {s['relation_count']} ilişki")
        kg.close()
    else:
        print("  KG         : Oluşturulmamış")

    # Claude API
    print(f"  Claude API : {'Aktif' if ANTHROPIC_API_KEY else 'Yapılandırılmamış'}")
    print(f"  Embedding  : {EMBEDDING_MODEL_NAME}")
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hibrit Arama Motoru — Türkçe Hukuki Belge Erişim Sistemi",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    # index komutu
    p_index = sub.add_parser("index", help="Elasticsearch indeksini oluştur ve besle")
    p_index.add_argument("--csv", default=None, help="CSV dosya yolu")
    p_index.add_argument("--force", action="store_true", help="Mevcut indeksi sil ve yeniden oluştur")
    p_index.add_argument("--with-embeddings", action="store_true", help="Dense vector embedding üret")
    p_index.set_defaults(func=cmd_index)

    # build-graph komutu
    p_graph = sub.add_parser("build-graph", help="Knowledge Graph oluştur")
    p_graph.set_defaults(func=cmd_build_graph)

    # search komutu
    p_search = sub.add_parser("search", help="Hibrit arama yap")
    p_search.add_argument("query", nargs="?", default="", help="Arama sorgusu")
    p_search.add_argument("--top", type=int, default=10, help="Sonuç sayısı")
    p_search.add_argument("--no-knn", dest="knn", action="store_false", help="KNN aramayı devre dışı bırak")
    p_search.set_defaults(func=cmd_search)

    # status komutu
    p_status = sub.add_parser("status", help="Sistem durumunu göster")
    p_status.set_defaults(func=cmd_status)

    # Eski stil argümanlar (geriye uyumluluk)
    parser.add_argument("--index", action="store_true", help="İndeksleme modu")
    parser.add_argument("--search", default=None, help="Arama sorgusu")
    parser.add_argument("--build-graph", action="store_true", help="Knowledge Graph oluştur")
    parser.add_argument("--status", action="store_true", help="Durum raporu")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--with-embeddings", action="store_true")
    parser.add_argument("--no-knn", dest="knn", action="store_false", default=True)

    args = parser.parse_args()

    # Subcommand veya eski stil argüman yönlendirmesi
    if hasattr(args, "func"):
        args.func(args)
    elif args.index:
        cmd_index(args)
    elif args.build_graph:
        cmd_build_graph(args)
    elif args.search:
        args.query = args.search
        cmd_search(args)
    elif args.status:
        cmd_status(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
