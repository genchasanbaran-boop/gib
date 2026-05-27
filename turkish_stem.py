"""
Turkce kok/govde bulma modulu (zeyrek MorphAnalyzer).
Danistay karar aramasinda kullanilir:
  - Sorgu kelimelerinin koklerini bulur
  - Metinde tum koklerin bulunup bulunmadigini kontrol eder
  - Kok-bazli highlight yapar
"""

import re
from functools import lru_cache

# Turkce karakter normalizasyonu (ı->i, ş->s, ö->o, ü->u, ç->c, ğ->g)
_TR_MAP = str.maketrans("ıİöÖüÜşŞçÇğĞâÂîÎûÛ", "iIoOuUsScCgGaAiIuU")

def _normalize_tr(text: str) -> str:
    """Turkce ozel karakterleri ASCII karsiliklarına donusturur."""
    return text.translate(_TR_MAP).lower()

# Lazy init — zeyrek MorphAnalyzer ilk cagrildiginda yuklenir
_analyzer = None

def _get_analyzer():
    global _analyzer
    if _analyzer is None:
        import logging
        # zeyrek debug ciktisini sustur (APPENDING RESULT vb.)
        logging.getLogger("zeyrek").setLevel(logging.ERROR)
        logging.getLogger("zeyrek.morphology").setLevel(logging.ERROR)
        logging.getLogger("zeyrek.rulebasedanalyzer").setLevel(logging.ERROR)
        import zeyrek
        _analyzer = zeyrek.MorphAnalyzer()
    return _analyzer


@lru_cache(maxsize=8192)
def get_root(word: str) -> str:
    """
    Bir Turkce kelimenin kokunu dondurur.
    Ornek: yapildigi -> yap, satarsam -> sat, kanuna -> kanun, vergisi -> vergi
    """
    w = word.strip().lower()
    if not w or len(w) < 2:
        return w

    try:
        az = _get_analyzer()
        results = az.lemmatize(w)
        if results and results[0] and len(results[0]) >= 2:
            lemmas = results[0][1]
            if lemmas:
                best = _pick_best_lemma(lemmas, original=w)
                # Fiillerde -mak/-mek ekini at -> fiil koku
                if best.endswith("mak") and len(best) > 3:
                    return best[:-3].lower()
                if best.endswith("mek") and len(best) > 3:
                    return best[:-3].lower()
                return best.lower()
    except Exception:
        pass

    # Fallback: basit ek atma
    return _simple_suffix_strip(w)


def _pick_best_lemma(lemmas: list[str], original: str = "") -> str:
    """
    Zeyrek birden fazla lemma dondurur; en uygununu sec.
    Strateji: orijinal kelimeyle en iyi eşleşen (en uzun prefix) lemmayı seç.
    """
    orig_lower = original.lower().strip() if original else ""

    # 1. Orijinal kelime zaten bir lemma mi? (gelir, indirim, matrah, vs.)
    for l in lemmas:
        if l.lower() == orig_lower:
            return l

    # 2. Tum lemmalarin "etkin formunu" cikar (fiillerde -mak/-mek at)
    #    ve orijinal kelimeyle prefix eslestir
    candidates = []  # (etkin_form, orijinal_lemma, prefix_len)
    for l in lemmas:
        low = l.lower()
        # Ozel isim atla
        if l[0].isupper() and any(x[0].islower() for x in lemmas):
            continue
        if low.endswith("mak") and len(low) > 3:
            effective = low[:-3]
        elif low.endswith("mek") and len(low) > 3:
            effective = low[:-3]
        else:
            effective = low
        # Orijinal kelime bu etkin form ile basliyor mu?
        if orig_lower.startswith(effective):
            candidates.append((effective, l, len(effective)))
        else:
            candidates.append((effective, l, 0))

    # 3. En uzun prefix eslesmesini sec
    #    Ama bir isim, bir fiil koku icinde geciyorsa ismi tercih et
    #    (fatura vs faturala: fatura daha temel)
    if candidates:
        matched = [c for c in candidates if c[2] > 0]
        if matched:
            # Isim lemmalari ve fiil lemmalari ayir
            noun_matched = [c for c in matched
                            if not c[1].endswith("mak") and not c[1].endswith("mek")]
            verb_matched = [c for c in matched
                            if c[1].endswith("mak") or c[1].endswith("mek")]
            # Isim tercih: sadece isim koku >= fiil koku uzunlugunda ise
            # (fatura(6) vs faturala(8) => fatura kazanir cunku faturala faturadan turemis)
            # (kul(3) vs kullan(6) => kullan kazanir cunku kul farkli anlam)
            if noun_matched and verb_matched:
                best_noun = max(noun_matched, key=lambda x: x[2])
                best_verb = max(verb_matched, key=lambda x: x[2])
                # Isim kokunun fiil kokunu icerip icermedigine bak
                if best_verb[0].startswith(best_noun[0]) and best_noun[2] >= best_verb[2] - 2:
                    return best_noun[1]  # Isim daha temel (fatura > faturala)
            best = max(matched, key=lambda x: (x[2], len(x[0])))
            return best[1]

    # 4. Prefix eslesmesi yoksa: isim > fiil, uzun > kisa
    common = [l for l in lemmas if l[0].islower()]
    nouns = [l for l in common if not l.endswith("mak") and not l.endswith("mek")]
    verbs = [l for l in common if l.endswith("mak") or l.endswith("mek")]

    if nouns:
        return max(nouns, key=len)
    if verbs:
        return max(verbs, key=len)  # en uzun fiil (daha spesifik)

    return lemmas[0]


def _simple_suffix_strip(w: str) -> str:
    """Zeyrek basarisiz olursa basit Turkce ek atma."""
    # Cogu hali eki / iyelik eki icin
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
            return w[:-len(s)]
    return w


def get_query_roots(query: str) -> list[str]:
    """
    Sorgu metnindeki kelimelerin koklerini dondurur.
    Kisa kelimeler (< 2 harf) atlanir.
    """
    tokens = re.split(r"\s+", query.strip())
    roots = []
    seen = set()
    for t in tokens:
        t = re.sub(r"[^\w]", "", t.lower())
        if len(t) < 2:
            continue
        root = get_root(t)
        if root and root not in seen:
            roots.append(root)
            seen.add(root)
    return roots


# ── Yerel sorgu sadeleştirme (API kullanmaz) ─────────────────────────────

_STOP_WORDS = frozenset([
    # Baglaclar / edatlar
    "ve", "veya", "ile", "ya", "de", "da", "den", "dan", "ki",
    "ise", "icin", "için", "gibi", "kadar", "gore", "göre",
    "dahi", "bile", "ancak", "fakat", "ama", "lakin", "yani",
    "hem", "ne", "iken", "olarak", "uzerine", "üzerine",
    # Zamirler / belgisiz
    "bir", "bu", "su", "şu", "o", "her", "herhangi", "bazi",
    "bazı", "tum", "tüm", "hep", "kendi", "bunu", "buna",
    "bunun", "soz", "söz", "sonuc", "sonuç",
    # Yardimci fiiller / kaliplar
    "olmak", "olan", "olarak", "olup", "olmasi", "olması",
    "edilmesi", "yapilmasi", "yapılması", "bulunmasi", "bulunması",
    "edilmek", "etmek", "yapmak", "olmak",
    "sekilde", "şekilde", "sekil", "şekil",
    "durumda", "durumunda", "halinde", "halde",
    "nedeniyle", "sebebiyle", "dolayi", "dolayı",
    "surette", "suretle", "sureti", "suretiyle",
    "sonucuna", "sonucunda",
    # Iliskisel
    "iliskin", "ilişkin", "ait", "dair", "hakkinda", "hakkında",
    "karsi", "karşı", "tarafindan", "tarafından",
    # Sifatlar / zarflar
    "gercek", "gerçek", "hatali", "hatalı", "yanlis", "yanlış",
    "dogru", "doğru", "tam", "kismi", "kısmi",
    # Baglama / ulasma kaliplari
    "ulasma", "ulaşma", "ulasilmasi", "ulaşılması",
    "verilen", "yapilan", "yapılan", "edilen", "kesilen",
    "bulunma", "bulunmak",
])


def optimize_query(query: str) -> str:
    """
    Dogal dil sorgusunu anahtar kelime sorgusuna donusturur.
    API kullanmaz — tamamen yerel calısır.

    Adimlar:
      1. Stop-word'leri at
      2. Her kelimenin kokunu bul (zeyrek)
      3. Tekrarlari kaldir
      4. Hukuki terimleri birlesik tut (vergi ziyai, transfer fiyatlandirmasi, vb.)
      5. Temiz, aranabilir sorgu dondur

    Ornek:
      "faturaların gerçek bir emtia teslimi veya hizmet ifasına
       dayanmadığı sonucuna hatalı bir şekilde ulaşma"
      ->
      "fatura emtia teslim hizmet ifa dayanma ulaşma"
    """
    if not query or not query.strip():
        return query

    tokens = re.split(r"\s+", query.strip())
    kept = []
    seen_roots = set()

    for raw in tokens:
        clean = re.sub(r"[^\wıİöÖüÜşŞçÇğĞ]", "", raw, flags=re.UNICODE).strip()
        if not clean or len(clean) < 2:
            continue
        low = clean.lower()

        # Stop-word kontrolu (hem orijinal hem normalize)
        if low in _STOP_WORDS or _normalize_tr(low) in _STOP_WORDS:
            continue

        root = get_root(clean)
        norm_root = _normalize_tr(root) if root else ""

        # Kok cok kisa ise (< 3 harf) orijinali kullan
        if len(root) < 3:
            root = low

        # Tekrar kok ekleme
        if norm_root in seen_roots:
            continue
        seen_roots.add(norm_root)

        # Okunabilir form sec:
        # - Eger kelime kokten cok uzunsa (5+ karakter fazla), koku kullan
        #   ama koku isim mastar formuna getir (daha aranabilir)
        # - Degilse orijinal formu koru
        if len(clean) > len(root) + 5 and len(root) >= 4:
            kept.append(root)
        elif len(clean) > len(root) + 3 and len(root) >= 3:
            # Orta uzunlukta fark: koku kullan ama kisa olmamali
            kept.append(root)
        else:
            kept.append(low)

    if not kept:
        return query.strip()

    return " ".join(kept)


def text_contains_all_roots(text: str, roots: list[str]) -> bool:
    """
    Verilen metnin TUM kok kelimeleri icerip icermedigini kontrol eder.
    Her kok icin metinde o kokle baslayan en az bir kelime olmalidir.
    Turkce karakter normalizasyonu yapilir (insaat == inşaat).
    """
    if not roots:
        return True
    text_lower = text.lower()
    text_norm = _normalize_tr(text)
    for root in roots:
        pattern = re.escape(root)
        pattern_norm = re.escape(_normalize_tr(root))
        # Hem orijinal hem normalize metinde ara
        if not re.search(pattern, text_lower) and not re.search(pattern_norm, text_norm):
            return False
    return True


def _expand_tr_chars(root: str) -> str:
    """
    Kok icindeki Turkce karakterleri regex karakter siniflarina donusturur.
    Boylece hem ASCII hem Turkce karisimli metin eslestirilebilir.
    Ornek: 'inşaat' -> 'in[sş]aat', 'ödeme' -> '[oö]deme'
    """
    char_map = {
        'i': '[iıİİ]', 'ı': '[iıİİ]',
        'o': '[oö]', 'ö': '[oö]',
        'u': '[uü]', 'ü': '[uü]',
        's': '[sş]', 'ş': '[sş]',
        'c': '[cç]', 'ç': '[cç]',
        'g': '[gğ]', 'ğ': '[gğ]',
    }
    result = []
    for ch in root:
        lower_ch = ch.lower()
        if lower_ch in char_map:
            result.append(char_map[lower_ch])
        else:
            result.append(re.escape(ch))
    return "".join(result)


def build_stem_patterns(roots: list[str]) -> str:
    """
    Kok listesinden regex pattern olusturur.
    Her kok icin: kok + herhangi Turkce ek dizisi.
    Turkce karakter varyantlari da eslestir (insaat == inşaat).
    """
    if not roots:
        return ""
    parts = []
    for root in roots:
        expanded = _expand_tr_chars(root)
        parts.append(expanded + r"\w*")
    return "|".join(parts)


def highlight_with_stems(text: str, query: str) -> str:
    """
    Metni HTML-escape edip, sorgu koklerine gore <mark> ile isaretler.
    Turkce morfoloji destekli: 'yapildigi' sorgusu 'yapilmis', 'yapilir' vb. eslestir.
    """
    import html as html_lib

    escaped = html_lib.escape(text)
    if not query or not query.strip():
        return escaped

    roots = get_query_roots(query)
    if not roots:
        return escaped

    pattern = build_stem_patterns(roots)
    if not pattern:
        return escaped

    try:
        return re.sub(f"({pattern})", r"<mark>\1</mark>", escaped, flags=re.IGNORECASE)
    except re.error:
        return escaped
