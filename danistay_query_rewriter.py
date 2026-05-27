"""
Danıştay VDDK Sorgu Dönüştürücü
================================
Kullanıcının günlük diliyle yazdığı vergi sorularını,
Danıştay Vergi Dava Daireleri Kurulu kararlarındaki
teknik hukuki terminolojiye dönüştürür.

İki katmanlı mimari:
  1. Kural tabanlı (yerel, hızlı, API gerektirmez)
  2. Claude API (karmaşık sorgularda, opsiyonel)

Kullanım:
    from danistay_query_rewriter import rewrite_query

    # Hızlı — sadece kural tabanlı
    result = rewrite_query("ev sattım vergi istiyorlar")
    # → "Taşınmaz satışı değer artışı kazancı vergilendirilmesi"

    # Claude destekli — daha doğru
    result = rewrite_query("ev sattım vergi istiyorlar", use_claude=True)
    # → "Gayrimenkul satışından elde edilen değer artışı kazancının
    #    GVK mükerrer 80. madde kapsamında vergilendirilmesi"
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=True)

log = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")


# ═══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 1: HUKUKİ TERMİNOLOJİ HARİTASI
# ═══════════════════════════════════════════════════════════════════════════════
# Her kural (pattern, replacement) çifti olarak tanımlanır.
# Pattern: Regex — kullanıcının günlük dilindeki ifade
# Replacement: Danıştay VDDK kararlarında geçen teknik terim
#
# Kurallar en spesifikten en genele doğru sıralanır:
# Önce çok kelimeli ifadeler eşleştirilir, sonra tek kelimeli.
# Bu sayede "sahte fatura kullanmak" bütünlüklü eşleşir,
# "sahte" ve "fatura" ayrı ayrı dönüştürülmez.
# ═══════════════════════════════════════════════════════════════════════════════

# ── Türkçe → ASCII karakter dönüşüm tablosu ─────────────────────────────────
# 1:1 karakter eşleme — string uzunluğu değişmez, span pozisyonları korunur.
# Kullanıcı "duzenleme" yazsa bile "düzenleme" kuralı eşleşebilir.
_TR_TO_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _ascii_fold(s: str) -> str:
    """Türkçe özel karakterleri ASCII karşılıklarına dönüştürür."""
    return s.translate(_TR_TO_ASCII)


@dataclass
class RewriteRule:
    """Tek bir dönüşüm kuralı."""
    pattern: re.Pattern          # Orijinal Türkçe pattern
    pattern_ascii: re.Pattern    # ASCII-fold edilmiş pattern (toleranslı eşleşme)
    replacement: str
    category: str = ""


def _build_rules() -> list[RewriteRule]:
    """
    Dönüşüm kurallarını derler.
    Sıralama kritik: Uzun (çok kelimeli) kalıplar önce gelmeli.
    """
    # (regex_pattern, replacement, category) üçlüleri
    # Tüm pattern'lar case-insensitive (re.IGNORECASE)
    raw_rules: list[tuple[str, str, str]] = [

        # ─── SAHTE BELGE / SMİYB ────────────────────────────────────────
        (r"sahte\s+fatura\s+kullan\w*",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB) kullanma",
         "smiyb"),
        (r"sahte\s+fatura\s+d[üu]zenle\w*",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB) düzenleme",
         "smiyb"),
        (r"sahte\s+fatura\w*",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB)",
         "smiyb"),
        (r"fatura\s+sahte\s+de(?:diler|ndi|nildi)",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB) tespiti",
         "smiyb"),
        (r"naylon\s+fatura",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB)",
         "smiyb"),
        (r"sahte\s+belge",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB)",
         "smiyb"),
        (r"(?:fatura|belge)(?:lar(?:ın?|ım))?\s+(?:gerçek\s+(?:olmadığı|değil)|uydurma|sahte)",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB) tespiti",
         "smiyb"),
        (r"\bSMİYB\b",
         "sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB)",
         "smiyb"),

        # ─── TAŞINMAZ / GAYRİMENKUL ────────────────────────────────────
        (r"(?:ev|daire|arsa|arazi|tarla|bina)\s+sat(?:tım|ışı|mak|ış|an)",
         "taşınmaz satışı değer artışı kazancı",
         "tasinmaz"),
        (r"(?:ev|daire|konut)\s+(?:aldım|alım|alış)",
         "taşınmaz edinimi gayrimenkul iktisabı",
         "tasinmaz"),
        (r"(?:arsa|arazi|tarla)\s+(?:aldım|alım|alış)",
         "arazi iktisabı taşınmaz edinimi",
         "tasinmaz"),
        (r"konut\s+(?:teslimi?|satışı?)",
         "konut tesliminde KDV uygulaması",
         "tasinmaz"),
        (r"(?:emlak|gayrimenkul)\s+(?:alım[\s-]*satım|ticareti)",
         "taşınmaz alım satım kazancı ticari kazanç",
         "tasinmaz"),
        (r"(?:ev|daire|konut|arsa)\s+kira(?:sı|ya|ladım)?",
         "gayrimenkul sermaye iradı kira geliri",
         "tasinmaz"),
        (r"kira\s+(?:geliri?|beyan)",
         "gayrimenkul sermaye iradı kira geliri beyanı",
         "tasinmaz"),
        (r"tapu\s+harcı",
         "tapu harcı harçlar kanunu",
         "tasinmaz"),
        (r"(?:kentsel\s+dönüşüm|6306)",
         "6306 sayılı Kanun kentsel dönüşüm riskli yapı",
         "tasinmaz"),
        (r"riskli\s+(?:yapı|alan|bina)",
         "6306 sayılı Kanun riskli yapı",
         "tasinmaz"),
        (r"değer\s+artı(?:şı|ş)\s*(?:kazancı)?",
         "değer artışı kazancı GVK mükerrer 80",
         "tasinmaz"),
        (r"(?:5|beş)\s+yıl(?:dan)?\s+(?:önce|sonra)\s+sat",
         "iktisap tarihinden itibaren beş yıl içinde elden çıkarma değer artışı kazancı",
         "tasinmaz"),

        # ─── İNŞAAT / MÜTEAHHİTLİK ────────────────────────────────────
        (r"inşaatçı(?:yım|lık|lar)",
         "müteahhitlik faaliyeti ticari organizasyon",
         "insaat"),
        (r"(?:kat|arsa)\s+karşılığı\s+inşaat",
         "kat karşılığı inşaat sözleşmesi arsa payı devri",
         "insaat"),
        (r"(?:inşaat|müteahhit)\s+(?:hak\s*ediş|istihkak)",
         "inşaat hakediş ödemesi istihkak",
         "insaat"),
        (r"yıllara\s+(?:yaygın|sari|sâri)\s+inşaat",
         "yıllara yaygın inşaat ve onarım işi GVK 42",
         "insaat"),

        # ─── VERGİ CEZALARI ─────────────────────────────────────────────
        (r"ceza\s+(?:geldi|kesildi|yazıldı|uygulandı)",
         "vergi ziyaı cezası özel usulsüzlük cezası",
         "ceza"),
        (r"vergi\s+ceza(?:sı|lar)",
         "vergi ziyaı cezası usulsüzlük cezası",
         "ceza"),
        (r"(?:ağır|büyük)\s+ceza",
         "vergi ziyaı cezası üç kat",
         "ceza"),
        (r"usulsüzlük\s+ceza",
         "özel usulsüzlük cezası VUK 353",
         "ceza"),
        (r"(?:gecikme\s+faizi|faiz\s+işl)",
         "gecikme faizi gecikme zammı",
         "ceza"),
        (r"(?:vergi\s+kaçakçılık|kaçakçılık\s+suç)",
         "VUK 359 kaçakçılık suçları",
         "ceza"),

        # ─── VERGİ İNCELEMESİ / RAPOR ──────────────────────────────────
        (r"müfettiş\w*\s+(?:geldi|inceleme|rapor)",
         "vergi inceleme raporu vergi müfettişi",
         "inceleme"),
        (r"(?:vergi\s+)?inceleme\s+raporu",
         "vergi inceleme raporu vergi tekniği raporu",
         "inceleme"),
        (r"(?:takdir\s+komisyonu|matrah\s+takdiri)",
         "takdir komisyonu kararı matrah takdiri",
         "inceleme"),
        (r"re['']?sen\s+(?:tarh|vergi|matrah|tarhiyat)",
         "re'sen tarh re'sen vergi tarhiyatı",
         "inceleme"),

        # ─── İTİRAZ / DAVA / UZLAŞMA ───────────────────────────────────
        (r"itiraz\s+(?:ettim|edeceğim|etmek)",
         "vergi mahkemesi dava açma uzlaşma başvurusu",
         "itiraz"),
        (r"(?:dava\s+açmak|dava\s+açtım|mahkeme)",
         "vergi mahkemesi vergi davası idari yargı",
         "itiraz"),
        (r"uzlaşma(?:ya?\s*(?:gideyim|başvur|gitmek))?",
         "uzlaşma VUK ek 1 tarhiyat öncesi uzlaşma tarhiyat sonrası uzlaşma",
         "itiraz"),
        (r"(?:ihtilaf|uyuşmazlık|anlaşmazlık)",
         "vergi uyuşmazlığı",
         "itiraz"),

        # ─── KDV ────────────────────────────────────────────────────────
        (r"KDV\s+iade(?:si)?",
         "katma değer vergisi iadesi KDV iade",
         "kdv"),
        (r"KDV\s+(?:indirimi?|indirim\s+reddi)",
         "katma değer vergisi indirimi indirim reddi",
         "kdv"),
        (r"KDV\s+tevkifat",
         "KDV tevkifatı katma değer vergisi kesintisi",
         "kdv"),
        (r"KDV\s+istisna",
         "katma değer vergisi istisnası KDV muafiyeti",
         "kdv"),
        (r"KDV\s+oranı",
         "katma değer vergisi oranı KDV nispeti",
         "kdv"),

        # ─── GELİR VERGİSİ / STOPAJ ────────────────────────────────────
        (r"stopaj\s+(?:kesildi|kesiliyor|kes)",
         "gelir vergisi tevkifatı stopaj kesintisi",
         "stopaj"),
        (r"kira\s+stopaj",
         "kira ödemelerinde gelir vergisi tevkifatı GVK 94",
         "stopaj"),
        (r"serbest\s+meslek(?:\s+kazancı)?",
         "serbest meslek kazancı serbest meslek faaliyeti",
         "gelir"),
        (r"ücret(?:\s+geliri)?(?:\s+vergisi)?",
         "ücret geliri ücret vergilendirmesi GVK 61",
         "gelir"),
        (r"ticari\s+kazanç",
         "ticari kazanç ticari faaliyet",
         "gelir"),

        # ─── KURUMLAR VERGİSİ ──────────────────────────────────────────
        (r"transfer\s+fiyatland[ıi]rma(?:sı)?",
         "transfer fiyatlandırması yoluyla örtülü kazanç dağıtımı KVK 13",
         "kurumlar"),
        (r"örtülü\s+(?:kazanç|sermaye)",
         "örtülü kazanç dağıtımı örtülü sermaye",
         "kurumlar"),
        (r"(?:şirket|kurum)\s+(?:birleşme|bölünme|devir)",
         "kurumlar vergisi birleşme bölünme devir KVK 19 20",
         "kurumlar"),
        (r"(?:şirket|firma)(?:ten|dan|ten)\s+(?:para\s+)?(?:çek|borç\s+al|kredi)",
         "örtülü kazanç dağıtımı örtülü sermaye KVK 12 13",
         "kurumlar"),

        # ─── ÖZEL TÜKETİM VERGİSİ ─────────────────────────────────────
        (r"ÖTV\s+(?:oranı|tutarı|hesaplama)",
         "özel tüketim vergisi ÖTV matrahı",
         "otv"),
        (r"(?:araç|otomobil|araba)\s+(?:vergisi|ÖTV)",
         "motorlu taşıt ÖTV özel tüketim vergisi",
         "otv"),

        # ─── DAMGA VERGİSİ ─────────────────────────────────────────────
        (r"damga\s+vergisi",
         "damga vergisi DVK 488",
         "damga"),
        (r"(?:sözleşme|kontrat)\s+(?:damga|vergisi)",
         "sözleşme damga vergisi kağıtlar",
         "damga"),

        # ─── VERASET VE İNTİKAL ────────────────────────────────────────
        (r"miras(?:\s+vergisi)?",
         "veraset ve intikal vergisi VİVK miras vergilendirilmesi",
         "veraset"),
        (r"bağış(?:\s+vergisi)?",
         "ivazsız intikal veraset ve intikal vergisi bağış",
         "veraset"),

        # ─── HUKUKA AYKIRILIK / USUL ───────────────────────────────────
        (r"hatalı\s+karar",
         "hukuka aykırılık maddi hata eksik inceleme",
         "usul"),
        (r"(?:tebligat|tebliğ)\s+(?:yapılmadı|hatası|yanlış|usulsüz)",
         "usulsüz tebligat tebliğ hukuka aykırılığı",
         "usul"),
        (r"zamanaşımı",
         "tarh zamanaşımı tahsil zamanaşımı VUK 114",
         "usul"),
        (r"(?:süre\s+aşımı|süre\s+geçti)",
         "dava açma süresi süre aşımı hak düşürücü süre",
         "usul"),
        (r"(?:ödeme\s+emri|haciz)",
         "ödeme emri 6183 sayılı Kanun haciz işlemi",
         "usul"),
        (r"(?:ihtiyati\s+haciz|ihtiyati\s+tahakkuk)",
         "ihtiyati haciz ihtiyati tahakkuk 6183",
         "usul"),

        # ─── E-BELGE (spesifik, genel fatura kuralından önce gelmeli) ────
        # "e-fatura" içindeki "fatura"yı genel kural yakalamasın diye
        # bu kurallar genel terimlerden önce sıralanır.
        (r"(?:e-fatura|e[\s-]*fatura|elektronik\s+fatura)\w*",
         "elektronik fatura e-fatura VUK 509",
         "efatura"),
        (r"(?:e-defter|elektronik\s+defter)\w*",
         "elektronik defter e-defter VUK 242",
         "edefter"),

        # ─── GENEL TERİM DÖNÜŞÜMLERİ ──────────────────────────────────
        (r"\b(?:ev|daire|konut|arsa|arazi|bina|dükkân|dükkan|iş\s*yeri)\b",
         "taşınmaz gayrimenkul",
         "genel_tasinmaz"),
        (r"\bfatura(?:lar(?:ım?|ın))?\b",
         "fatura belge VUK 229",
         "genel_fatura"),
        (r"\b(?:vergi\s+)?borcu?\b",
         "vergi borcu amme alacağı",
         "genel_borc"),
        (r"\b(?:para\s+cezası|idari\s+para)\b",
         "idari para cezası",
         "genel_ceza"),
        (r"\b(?:şirket\s+kur|şirket\s+aç|firma\s+kur)",
         "kuruluş işlemleri ticaret sicili mükellefiyet tesisi",
         "genel_sirket"),
    ]

    rules = []
    for pat, repl, cat in raw_rules:
        try:
            compiled = re.compile(pat, re.IGNORECASE | re.UNICODE)
            # ASCII-fold edilmiş pattern: "düzenle" → "duzenleme" de eşleşir
            compiled_ascii = re.compile(
                _ascii_fold(pat), re.IGNORECASE | re.UNICODE
            )
            rules.append(RewriteRule(
                pattern=compiled,
                pattern_ascii=compiled_ascii,
                replacement=repl,
                category=cat,
            ))
        except re.error as exc:
            log.warning("Geçersiz regex deseni atlandı: %s — %s", pat, exc)
    return rules


# Modül düzeyinde kuralları bir kez derle
_RULES: list[RewriteRule] = _build_rules()


# ═══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 2: KURAL TABANLI DÖNÜŞTÜRÜCÜ
# ═══════════════════════════════════════════════════════════════════════════════

# Dönüşüm sonrası filtrelenecek gürültü kelimeleri.
# Hem Türkçe bağlaçlar/zamirler hem de kullanıcının "soru" kalıpları dahil.
_NOISE_WORDS = frozenset({
    # Bağlaçlar / edatlar
    "ve", "veya", "ile", "ya", "de", "da", "den", "dan", "ki", "bu", "şu",
    "bir", "için", "ben", "benim", "bana", "beni", "biz", "bize", "ama",
    "ancak", "fakat", "yani", "hatta", "hem", "dahi", "bile",
    # Soru ekleri / kalıpları
    "mı", "mi", "mu", "mü", "mıdır", "midir", "mudur", "müdür",
    "mıyım", "miyim", "muyum", "müyüm", "miyiz",
    # Yardımcı fiil çekimleri
    "ettim", "etti", "ediyor", "edecek", "edilen", "edildi", "edilmiş",
    "yaptım", "yaptı", "yapıyor", "yapılıyor", "yapıldı",
    "oldu", "olmuş", "oluyor", "olacak", "olur", "olmaz",
    "istiyorlar", "istiyor", "isteniyor", "istenildi", "istediler",
    "dediler", "dedi", "deniyor", "denildi",
    "geldi", "geliyor", "gelen", "gelecek",
    "aldım", "aldı", "alıyor", "alacak", "alamıyorum",
    "ödeyecek", "öder", "ödedim", "ödeniyor", "ödemek",
    "kesildi", "kesiliyor", "kesilmiş", "kesinti",
    "sattım", "sattı", "satıyor", "satmak", "satacak", "satılmış",
    "etmedim", "etmedi", "etmemiş", "ettim",
    "başlattı", "başladı", "başlıyor",
    "tim", "tım", "tum", "tüm",  # çekim artıkları
    # Genel gürültü
    "var", "yok", "olan", "olarak", "gibi",
    "çok", "az", "daha", "en", "hiç", "çoğu", "bazı",
    "nasıl", "neden", "ne", "niye", "kim", "nedir", "hangi",
    "lazım", "gerek", "gerekiyor", "gerekli",
    "bence", "acaba", "lütfen", "aslında",
    "kalan", "kadar", "üzere", "sonra", "önce",
})


def _clean_and_deduplicate(text: str) -> str:
    """
    Dönüşüm sonrası metin temizliği:
      1. Gürültü kelimelerini filtrele
      2. Tekrarlı kelimeleri kaldır (case-insensitive)
      3. Fazla boşlukları temizle
    """
    words = text.split()
    cleaned: list[str] = []
    seen: set[str] = set()
    for w in words:
        w_stripped = w.strip(".,;:!?()[]\"'")
        if not w_stripped:
            continue
        w_lower = w_stripped.lower()
        if w_lower in _NOISE_WORDS:
            continue
        if len(w_lower) < 2:
            continue
        if w_lower in seen:
            continue
        seen.add(w_lower)
        cleaned.append(w_stripped)
    return " ".join(cleaned)


def rewrite_rule_based(query: str) -> str:
    """
    Kural tabanlı sorgu dönüştürme (çıkar-ve-birleştir stratejisi).

    Eski yaklaşımda (regex sub) Türkçe eklerin kalıntıları sorun çıkarıyordu.
    Yeni yaklaşım:
      1. Her kuralı sırayla tara — eşleşen kavramları topla
      2. Eşleşen bölgeleri orijinal metinden "çıkar" (işaretle)
      3. Kalan kelimelerden gürültüyü temizle
      4. Kavram çıktıları + kalan anlamlı kelimeleri birleştir
      5. Tekrarlı terimleri kaldır

    Bu sayede "ceza kesildi" → "vergi ziyaı cezası özel usulsüzlük cezası"
    olurken, "kesildi" artıkları çıktıda kalmaz.
    """
    if not query or not query.strip():
        return query

    text = query.strip()
    text_ascii = _ascii_fold(text.lower())  # ASCII-fold: toleranslı eşleşme için
    concepts: list[str] = []            # Eşleşen kurallardan gelen teknik terimler
    matched_spans: list[tuple[int, int]] = []  # Eşleşen bölgeler (start, end)
    matched_categories: set[str] = set()

    # 1. Tüm kuralları tara, eşleşen kavramları topla
    #    Span overlap koruması: Aynı metin bölgesini iki kural eşleştiremez.
    #    Bu sayede "e-fatura" e-fatura kuralı tarafından eşleştirildikten sonra
    #    genel "fatura" kuralı aynı bölgeyi tekrar yakayamaz.
    #
    #    ASCII-fold toleransı: Kullanıcı "duzenleme" yazsa bile "düzenleme"
    #    kuralı eşleşir. 1:1 karakter eşleme sayesinde span pozisyonları korunur.
    for rule in _RULES:
        # Önce orijinal Türkçe pattern ile dene, sonra ASCII-fold
        m = rule.pattern.search(text)
        if not m:
            m = rule.pattern_ascii.search(text_ascii)
        if not m:
            continue
        if rule.category in matched_categories:
            continue

        # Span overlap kontrolü — mevcut eşleşmelerle çakışma var mı?
        new_start, new_end = m.start(), m.end()
        overlaps = any(
            not (new_end <= s or new_start >= e)
            for s, e in matched_spans
        )
        if overlaps:
            continue

        concepts.append(rule.replacement)
        matched_spans.append((new_start, new_end))
        matched_categories.add(rule.category)

    # Hiçbir kural eşleşmediyse orijinali dön
    if not concepts:
        return text

    # 2. Eşleşen bölgeleri metinden çıkar — kalan kelimeleri al
    # Eşleşen span'ları birleştirerek kalan bölgeleri bul
    matched_spans.sort()
    remaining_parts: list[str] = []
    prev_end = 0
    for start, end in matched_spans:
        if start > prev_end:
            remaining_parts.append(text[prev_end:start])
        prev_end = max(prev_end, end)
    if prev_end < len(text):
        remaining_parts.append(text[prev_end:])

    remaining_text = " ".join(remaining_parts)

    # 3. Kalan metindeki gürültüyü temizle
    remaining_clean = _clean_and_deduplicate(remaining_text)

    # 4. Kavramlar + kalan anlamlı kelimeler
    full_output = " ".join(concepts)
    if remaining_clean:
        full_output += " " + remaining_clean

    # 5. Son temizlik — tüm çıktıda tekrar ve gürültü kontrolü
    result = _clean_and_deduplicate(full_output)

    return result if result.strip() else text


# ═══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 3: CLAUDE API DESTEKLİ DÖNÜŞTÜRÜCÜ
# ═══════════════════════════════════════════════════════════════════════════════

_CLAUDE_SYSTEM_PROMPT = """\
Sen, bir hukuk bilişimi uzmanı ve kıdemli bir vergi hukukçususun.
Görevin, kullanıcının "günlük dille" yazdığı karmaşık veya basit arama sorgularını, \
Danıştay (özellikle VDDK ve Vergi Daireleri) içtihatlarında geçen teknik terminolojiye dönüştürmektir.

Dönüştürme kuralları:
1. Günlük İfadeleri Teknik Karşılıklarıyla Değiştir:
   - "Ev/Arsa sattım" → "Taşınmaz satışı / Gayrimenkul devri"
   - "İnşaatçıyım" → "Müteahhitlik faaliyeti / Ticari organizasyon"
   - "Fatura sahte dediler" → "Sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB)"
   - "Ceza geldi" → "Vergi ziyaı cezası / Özel usulsüzlük cezası"
   - "Hatalı karar" → "Hukuka aykırılık / Maddi hata / Eksik inceleme"

2. Arama Verimliliğini Artır:
   - Bağlaçları (ve, veya, ile) çıkar veya sadece hukuki mantığa uygun bırak.
   - Cümleyi bir "tespit" veya "uyuşmazlık" formuna sok.
   - İlgili kanun kısaltmalarını (VUK, GVK, KVK, KDV, ÖTV, DVK vb.) ve \
madde numaralarını ekle.

3. Çıktı Formatı:
   - Sadece iyileştirilmiş sorgu metnini döndür.
   - Açıklama yapma, "İşte cevabın" deme.
   - En fazla 25 kelime."""


def rewrite_with_claude(query: str) -> str:
    """
    Claude API ile sorguyu Danıştay teknik terminolojisine dönüştürür.
    API erişimi yoksa kural-tabanlı sonuca fallback yapar.
    """
    if not ANTHROPIC_API_KEY:
        log.info("ANTHROPIC_API_KEY yok, kural tabanlı fallback")
        return rewrite_rule_based(query)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=150,
            temperature=0,
            system=_CLAUDE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": query}],
        )

        text = response.content[0].text.strip()

        # Claude bazen tırnak, başlık veya açıklama ekleyebilir — temizle
        text = text.strip('"\'')
        for prefix in [
            "İyileştirilmiş sorgu:", "Sorgu:", "Arama:", "Dönüştürülmüş:",
            "İşte:", "Çıktı:", "Sonuç:",
        ]:
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()

        return text or rewrite_rule_based(query)

    except Exception as exc:
        log.warning("Claude rewrite hatası: %s — kural tabanlı fallback", exc)
        return rewrite_rule_based(query)


# ═══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 4: ANA FONKSİYON VE ENTEGRASYON API'Sİ
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RewriteResult:
    """Dönüşüm sonucu."""
    original: str
    rewritten: str
    method: str  # "rule_based" | "claude" | "passthrough"
    changed: bool = False


def rewrite_query(
    query: str,
    use_claude: bool = False,
    fallback_to_rules: bool = True,
) -> str:
    """
    Ana sorgu dönüştürme fonksiyonu.

    Args:
        query: Kullanıcının günlük dilde yazdığı sorgu
        use_claude: True ise Claude API kullanılır
        fallback_to_rules: Claude başarısız olursa kural tabanlı fallback

    Returns:
        Danıştay VDDK terminolojisine dönüştürülmüş sorgu metni
    """
    if not query or not query.strip():
        return query

    query = query.strip()

    if use_claude:
        return rewrite_with_claude(query)

    return rewrite_rule_based(query)


def rewrite_query_detailed(
    query: str,
    use_claude: bool = False,
) -> RewriteResult:
    """
    Detaylı dönüşüm sonucu döndüren versiyon.
    UI'da "orijinal → dönüştürülmüş" gösterimi için kullanılır.
    """
    if not query or not query.strip():
        return RewriteResult(
            original=query, rewritten=query,
            method="passthrough", changed=False,
        )

    original = query.strip()

    if use_claude:
        rewritten = rewrite_with_claude(original)
        method = "claude"
    else:
        rewritten = rewrite_rule_based(original)
        method = "rule_based"

    return RewriteResult(
        original=original,
        rewritten=rewritten,
        method=method,
        changed=(rewritten != original),
    )


def analyze_legal_case(case_text: str, use_claude: bool = False) -> dict:
    """
    Kullanıcının girdiği karmaşık hukuki olayı analiz eder ve Dejure AI benzeri
    yapılandırılmış bir 'Hukuki Ön Analiz ve Sorgu Genişletme' raporu üretir.
    
    Returns:
        dict: {
            "arama_terimleri": "...",
            "ilgili_mevzuat": "...",
            "uyusmazlik_konusu": "...",
            "danistay_teknik_terimleri": "..."
        }
    """
    system_prompt = (
        "Sen kıdemli bir vergi hukukçusu ve semantik arama uzmanısın. Görevin, sana verilen "
        "hukuki olayı analiz etmek ve bu olayın çözümü için Danıştay ve Yargıtay sistemlerinde "
        "en iyi sonucu verecek teknik anahtar kelimeleri, ilgili kanun maddelerini ve "
        "hukuki uyuşmazlık türlerini belirlemektir.\n\n"
        "Yanıtını YALNIZCA aşağıdaki JSON formatında ver, başka hiçbir açıklama veya metin ekleme:\n"
        "{\n"
        '  "arama_terimleri": "Arama motorlarında kullanılacak teknik ve spesifik kelimeler (örn: \'Gayrimenkul satış kazancı\' AND \'devamlılık unsuru\')",\n'
        '  "ilgili_mevzuat": "Tahmini Kanun adı, madde numarası ve ilgili bentler",\n'
        '  "uyusmazlik_konusu": "Uyuşmazlığın hukuki nitelendirmesi (örn: Değer artış kazancı mı, ticari kazanç mı?)",\n'
        '  "danistay_teknik_terimleri": "Danıştay içtihatlarında geçen kalıplar ve teknik ifadeler"\n'
        "}"
    )

    # Önce Gemini API kontrolü (Projede kurulu ve ücretsiz)
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if gemini_key and not use_claude:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=gemini_key)
            model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            response = client.models.generate_content(
                model=model_name,
                contents=case_text,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json"
                ),
            )
            data = json.loads(response.text)
            return data
        except Exception as e:
            log.warning("Gemini vaka analizi hatası, Claude denenecek: %s", e)

    # Claude API kontrolü
    claude_key = os.getenv("ANTHROPIC_API_KEY", "")
    if claude_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=claude_key)
            response = client.messages.create(
                model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
                max_tokens=1000,
                temperature=0.1,
                system=system_prompt,
                messages=[{"role": "user", "content": case_text}],
            )
            # JSON'ı temizle ve yükle
            text = response.content[0].text.strip()
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception as e:
            log.warning("Claude vaka analizi hatası: %s", e)

    # Fallback: API'ler çalışmazsa kural tabanlı basit döküm
    rewritten = rewrite_rule_based(case_text)
    return {
        "arama_terimleri": f'"{rewritten}"',
        "ilgili_mevzuat": "Vergi Usul Kanunu / Gelir Vergisi Kanunu",
        "uyusmazlik_konusu": "Vergilendirme ve Hukuki Uyuşmazlık Tespiti",
        "danistay_teknik_terimleri": rewritten
    }



# ═══════════════════════════════════════════════════════════════════════════════
# CLI MODU
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    test_queries = [
        "inşaatçıyım ev sattım vergi istiyorlar",
        "fatura sahte dediler ceza geldi",
        "ev sattım 5 yıldan önce vergi ödeyecek miyim",
        "kira gelirimi beyan etmedim ne olur",
        "şirketten para çektim vergi var mı",
        "KDV iade alamıyorum",
        "sahte fatura kullandığım iddia ediliyor",
        "miras kalan evi sattım vergi öder miyim",
        "stopaj kesiliyor ama çok yüksek",
        "vergi müfettişi geldi inceleme başlattı",
        "tebligat yapılmadı ama ceza kesildi",
        "uzlaşmaya gideyim mi dava mı açayım",
        "hatalı karar düzeltme talebi",
        "transfer fiyatlandırması incelemesi",
        "kentsel dönüşüm vergi avantajları",
        "e-fatura zorunluluğu",
    ]

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    use_api = "--claude" in sys.argv

    if len(sys.argv) > 1 and sys.argv[1] != "--claude":
        user_query = " ".join(a for a in sys.argv[1:] if a != "--claude")
        result = rewrite_query_detailed(user_query, use_claude=use_api)
        print(f"Girdi  : {result.original}")
        print(f"Çıktı  : {result.rewritten}")
        print(f"Yöntem : {result.method}")
        sys.exit(0)

    print("=" * 70)
    print("  Danıştay VDDK Sorgu Dönüştürücü — Test")
    print(f"  Yöntem: {'Claude API' if use_api else 'Kural Tabanlı'}")
    print("=" * 70)

    for q in test_queries:
        result = rewrite_query_detailed(q, use_claude=use_api)
        tag = "✓" if result.changed else "="
        print(f"\n  [{tag}] Girdi  : {result.original}")
        print(f"      Çıktı  : {result.rewritten}")
