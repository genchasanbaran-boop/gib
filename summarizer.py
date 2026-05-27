"""
GİB Özelge Özetleyici — Google Gemini (Ücretsiz) Entegrasyonu

Üç AI fonksiyonu:
  1. summarize_one(text)        → Tek özelge özeti (JSON)
  2. ai_rewrite_query(query)    → Sorguyu hukuki terimlerle yeniden yaz
  3. deep_research_report(...)  → Kapsamlı araştırma raporu

Model: GEMINI_MODEL env değişkeni ile ayarlanabilir.
  - Varsayılan: gemini-2.0-flash (ücretsiz, hızlı, Türkçe iyi)

Kullanım: .env'e GEMINI_API_KEY=... ekleyin.
  API key almak için: https://aistudio.google.com/apikey
"""

import json
import logging
import os
import re
import time

from dotenv import load_dotenv
load_dotenv(override=True)

log = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
MAX_TEXT_CH    = int(os.getenv("MAX_TEXT_CHARS", "15000"))

# ── Gemini Client ─────────────────────────────────────────────────────────────

def _get_client():
    """Gemini client oluşturur."""
    from google import genai
    return genai.Client(api_key=GEMINI_API_KEY)


MAX_RETRIES    = int(os.getenv("GEMINI_MAX_RETRIES", "5"))
RETRY_BASE_SEC = float(os.getenv("GEMINI_RETRY_BASE_SEC", "15"))


USE_OLLAMA = os.getenv("USE_OLLAMA", "False").lower() in ("true", "1", "yes")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


def _ollama_generate(system_prompt: str, user_prompt: str,
                     max_tokens: int = 800, temperature: float = 0.1) -> str:
    """Ollama API ile yerel modelden (gemma3:4b) yanıt üretir.
    Streaming modu ile timeout sorununu önler (CPU'da ilk yükleme uzun sürer).
    """
    import requests
    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": user_prompt,
                "system": system_prompt,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                },
                "stream": True,
                "keep_alive": "60m",
            },
            timeout=(60, 600),  # (connect_timeout, read_timeout)
            stream=True,
        )
        response.raise_for_status()
        import json as _json
        chunks = []
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                data = _json.loads(line)
                token = data.get("response", "")
                if token:
                    chunks.append(token)
                if data.get("done", False):
                    break
            except _json.JSONDecodeError:
                continue
        return "".join(chunks)
    except Exception as e:
        log.warning("Ollama yerel üretim hatası: %s", e)
        return ""


def _gemini_generate(system_prompt: str, user_prompt: str,
                     max_tokens: int = 800, temperature: float = 0.1) -> str:
    """
    LLM'den yanıt üretir. 
    Eğer USE_OLLAMA=True ise veya GEMINI_API_KEY boşsa doğrudan yerel Ollama modelini kullanır.
    Aksi takdirde bulut tabanlı Gemini modeline bağlanır. Bulut bağlantısında hata çıkarsa otomatik olarak yerel modele geçer.
    """
    # 1. Doğrudan yerel model isteniyorsa veya API Key yoksa
    if USE_OLLAMA or not GEMINI_API_KEY:
        log.info("Yerel Ollama (%s) kullanılarak üretiliyor...", OLLAMA_MODEL)
        return _ollama_generate(system_prompt, user_prompt, max_tokens, temperature)

    # 2. Bulut tabanlı Gemini kullanımı ve otomatik yerel yedek (failover)
    from google.genai import types
    try:
        client = _get_client()
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        max_output_tokens=max_tokens,
                        temperature=temperature,
                    ),
                )
                return response.text or ""
            except Exception as e:
                err_str = str(e)
                is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                is_server_err = "503" in err_str or "UNAVAILABLE" in err_str
                if (is_rate_limit or is_server_err) and attempt < MAX_RETRIES:
                    retry_match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
                    wait = min(float(retry_match.group(1)) + 2, 120) if retry_match else RETRY_BASE_SEC * (2 ** (attempt - 1))
                    log.info("Gemini %s — %d/%d retry, %.0fs bekleniyor…",
                             "429" if is_rate_limit else "503", attempt, MAX_RETRIES, wait)
                    time.sleep(wait)
                else:
                    raise
    except Exception as e:
        log.warning("Gemini hatası, otomatik olarak yerel Ollama modeline (%s) geçiliyor. Hata: %s", OLLAMA_MODEL, e)
        return _ollama_generate(system_prompt, user_prompt, max_tokens, temperature)


# ── Sistem Promptları ─────────────────────────────────────────────────────────

SUMMARY_SYSTEM = """\
Sen bir Türk vergi hukuku uzmanısın.
Sana verilen GİB (Gelir İdaresi Başkanlığı) özelge metnini analiz ederek \
aşağıdaki JSON formatında, Türkçe, kısa ve net özetler çıkar.
Her alan için en fazla 3 cümle kullan.

Yanıtın YALNIZCA geçerli bir JSON nesnesi olmalı; başka hiçbir metin içermemeli:
{
  "olayin_ozeti":     "Mükellefin talep ettiği veya görüş istediği konunun özeti.",
  "gib_temel_gorusu": "İdarenin hukuki değerlendirmesi ve ulaştığı sonuç.",
  "dayanak_maddeler": "Atıfta bulunulan kanun/madde/tebliğ adları, virgülle ayrılmış.",
  "mukellef_lehine":  "İdarenin kararı mükellefin lehine mi yoksa aleyhine mi? Değerler: 'lehine' (mükellef haklı/istisna uygulanabilir/vergi ödenmez), 'aleyhine' (mükellef haksız/istisna uygulanamaz/ek vergi/ceza), 'kismen_lehine' (bazı koşullarda onay/kısmi haklılık), 'belirsiz' (sadece açıklama yapılmış/karar içermeyen genel görüş)."
}"""

REWRITE_SYSTEM = (
    "Sen, bir hukuk bilişimi uzmanı ve kıdemli bir vergi hukukçususun.\n"
    "Görevin, kullanıcının 'günlük dille' yazdığı karmaşık veya basit arama sorgularını, "
    "GİB özelgelerinde ve Danıştay (özellikle VDDK ve Vergi Daireleri) içtihatlarında "
    "geçen teknik terminolojiye dönüştürmektir.\n\n"

    "Dönüştürme kuralları:\n"
    "1. Günlük ifadeleri teknik karşılıklarıyla değiştir:\n"
    "   - 'Ev/Arsa sattım' -> 'Taşınmaz satışı / Gayrimenkul devri'\n"
    "   - 'İnşaatçıyım' -> 'Müteahhitlik faaliyeti / Ticari organizasyon'\n"
    "   - 'Fatura sahte dediler' -> 'Sahte veya muhteviyatı itibarıyla yanıltıcı belge (SMİYB)'\n"
    "   - 'Ceza geldi' -> 'Vergi ziyaı cezası / Özel usulsüzlük cezası'\n"
    "   - 'Hatalı karar' -> 'Hukuka aykırılık / Maddi hata / Eksik inceleme'\n"
    "   - 'Stopaj kestiler' -> 'Gelir vergisi tevkifatı / GVK geçici 67'\n"
    "   - 'KDV iade alamıyorum' -> 'KDV iadesi / İndirimli orana tabi teslimler'\n"
    "   - 'Şirket kapattım' -> 'Tasfiye / Ticaret sicilinden terkin / İnfisah'\n"
    "   - 'Miras kaldı' -> 'Veraset ve intikal vergisi / İvazsız intikal'\n"
    "   - 'Kira geliri' -> 'Gayrimenkul sermaye iradı / GMSİ'\n\n"

    "2. Arama verimliliğini artır:\n"
    "   - Gereksiz bağlaçları (ve, veya, ile, da, de) çıkar.\n"
    "   - Cümleyi bir 'tespit', 'uyuşmazlık' veya 'vergilendirme' formuna sok.\n"
    "   - İlgili kanun kısaltmasını ekle (GVK, KVK, KDV, VUK, ÖTVK, DVK, VerHK, AATUHK vb.).\n\n"

    "3. Çıktı formatı:\n"
    "   - YALNIZCA iyileştirilmiş sorgu metnini döndür.\n"
    "   - Açıklama yapma, 'İşte cevabın' deme, tırnak işareti koyma.\n"
    "   - En fazla 20 kelime.\n\n"

    "Örnek dönüşümler:\n"
    "Girdi: 'inşaatçıyım ev sattım vergi istiyorlar'\n"
    "Çıktı: Müteahhitlik faaliyeti kapsamında taşınmaz satışının ticari kazanç yönünden vergilendirilmesi\n\n"
    "Girdi: 'sahte fatura kullandım diye ceza kestiler'\n"
    "Çıktı: SMİYB kullanımı nedeniyle vergi ziyaı cezası tarhiyatı VUK 359\n\n"
    "Girdi: 'babamdan kalan evi satarsam vergi öder miyim'\n"
    "Çıktı: Veraset yoluyla iktisap edilen taşınmazın elden çıkarılmasında değer artışı kazancı GVK mükerrer 80"
)

EXPAND_SYSTEM = (
    "Sen Türk vergi hukuku uzmanısın. Kullanıcının sorusunu analiz et.\n"
    "Yanıtını şu JSON formatında ver (başka bir şey yazma):\n"
    '{"kavramlar": ["kavram1","kavram2",...], '
    '"kanunlar": ["VUK","GVK",...], '
    '"genisletilmis_sorgular": ["sorgu1","sorgu2","sorgu3"]}\n\n'
    "kavramlar: Sorudaki temel vergisel/hukuki kavramlar (max 5)\n"
    "kanunlar: İlgili olabilecek kanun kısaltmaları (max 4)\n"
    "genisletilmis_sorgular: BM25 arama için 3 farklı açıdan genişletilmiş sorgu (max 15 kelime)"
)


# ── JSON Parse ────────────────────────────────────────────────────────────────

def _parse_json(raw: str) -> dict:
    """LLM çıktısından JSON ayrıştırır."""
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw
    try:
        data = json.loads(raw)
        return {
            "ozet_olay":    str(data.get("olayin_ozeti",     "")),
            "ozet_gib":     str(data.get("gib_temel_gorusu", "")),
            "ozet_dayanak": str(data.get("dayanak_maddeler", "")),
            "mukellef_lehine": str(data.get("mukellef_lehine", "belirsiz")).strip().lower(),
        }
    except json.JSONDecodeError as exc:
        log.warning("JSON parse hatası: %s | ham=%s", exc, raw[:120])
        return {"ozet_olay": "", "ozet_gib": "", "ozet_dayanak": "", "mukellef_lehine": "belirsiz"}


# ── API Fonksiyonları ─────────────────────────────────────────────────────────

def is_ai_available() -> bool:
    """AI özelliğinin kullanılabilir olup olmadığını kontrol eder (Gemini veya yerel Ollama)."""
    if GEMINI_API_KEY:
        return True
    # Yerel Ollama sunucusu aktif mi kontrol et
    import requests
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=1)
        return r.status_code == 200
    except Exception:
        return False


def summarize_one(text: str) -> dict:
    """
    Tek bir özelgeyi özetler.
    Returns: {"ozet_olay": ..., "ozet_gib": ..., "ozet_dayanak": ...}
    """
    if not is_ai_available():
        return {"ozet_olay": "", "ozet_gib": "", "ozet_dayanak": "",
                "error": "Yapay zeka hizmeti (Gemini veya yerel Ollama) aktif değil."}

    try:
        raw = _gemini_generate(
            system_prompt=SUMMARY_SYSTEM,
            user_prompt=f"Özelge metni:\n\n{text[:MAX_TEXT_CH]}",
            max_tokens=600,
        )
        return _parse_json(raw)
    except Exception as e:
        log.warning("Özet hatası: %s", e)
        return {"ozet_olay": "", "ozet_gib": "", "ozet_dayanak": "",
                "error": f"AI hatası: {type(e).__name__}"}


def ai_rewrite_query(query: str) -> str:
    """Kullanıcı sorgusunu hukuki terminoloji ile yeniden yazar (Gemini veya Ollama)."""
    if not is_ai_available():
        return query

    try:
        text = _gemini_generate(
            system_prompt=REWRITE_SYSTEM,
            user_prompt=query,
            max_tokens=200,
        )
        text = text.strip().strip('"\'')
        for prefix in ["Yeniden yazılmış:", "Sorgu:", "Arama:"]:
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()
        return text or query
    except Exception as e:
        log.warning("AI rewrite hatası: %s", e)
        return query


OLLAMA_REWRITE_SYSTEM = (
    "Kullanıcının günlük dildeki arama sorgusunu Türk vergi hukuku terminolojisine çevir.\n"
    "Sadece iyileştirilmiş sorguyu yaz. Açıklama yapma. Tek satır, en fazla 20 kelime.\n\n"
    "Girdi: kira geliri vergisi\n"
    "Çıktı: Gayrimenkul sermaye iradı vergilendirilmesi GVK 70\n\n"
    "Girdi: ev sattım vergi öder miyim\n"
    "Çıktı: Taşınmaz satışında değer artışı kazancı istisnası GVK mükerrer 80\n\n"
    "Girdi: sahte fatura cezası\n"
    "Çıktı: SMİYB kullanımı vergi ziyaı cezası VUK 359\n"
)


def _clean_ollama_rewrite(text: str, original: str) -> str:
    """Ollama çıktısını temizle — sadece ilk satırı al, açıklamaları at."""
    text = text.strip().strip('"\'')
    # Bilinen prefix'leri temizle
    for prefix in ["Yeniden yazılmış:", "Sorgu:", "Arama:", "Çıktı:",
                    "İşte:", "İyileştirilmiş sorgu:", "İyileştirilmiş:",
                    "Dönüştürülmüş:", "Sonuç:"]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    # Sadece ilk satırı al (uzun açıklamalar atılır)
    first_line = text.split("\n")[0].strip()
    # Numaralı liste ise ("1. ...") temizle
    if first_line and first_line[0].isdigit() and ". " in first_line[:4]:
        first_line = first_line.split(". ", 1)[1].strip()
    # Çok kısa veya çok uzunsa orijinali döndür
    if len(first_line) < 5 or len(first_line) > 300:
        return original
    return first_line


def ollama_rewrite_query(query: str, results_context: str = "") -> str:
    """Ollama ile sorguyu hukuki terminolojiye dönüştür. Sonuç bağlamı varsa dikkate al."""
    import requests
    # Ollama erişilebilir mi kontrol et
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        if r.status_code != 200:
            log.warning("Ollama erişilemedi (status %s)", r.status_code)
            return query
    except Exception:
        log.warning("Ollama sunucusuna bağlanılamadı: %s", OLLAMA_HOST)
        return query

    user_prompt = f"Girdi: {query}"
    if results_context:
        user_prompt = (
            f"Girdi: {query}\n\n"
            f"Mevcut arama sonuçlarından başlıklar:\n{results_context}\n\n"
            f"Bu başlıkları dikkate alarak sorguyu iyileştir. Çıktı:"
        )

    try:
        text = _ollama_generate(
            system_prompt=OLLAMA_REWRITE_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=60,
            temperature=0.1,
        )
        return _clean_ollama_rewrite(text, query)
    except Exception as e:
        log.warning("Ollama rewrite hatası: %s", e)
        return query



# ── Ollama Metin Düzeltme ────────────────────────────────────────────────────

OLLAMA_FIX_SYSTEM = (
    "Sen bir Türkçe yazım düzeltici aracısın.\n"
    "Gelen metindeki SADECE yazım, imla ve Türkçe karakter hatalarını düzelt.\n"
    "Anlam değiştirme. Kelime ekleme/çıkarma. Açıklama yazma.\n"
    "SADECE düzeltilmiş metni döndür.\n\n"
    "Girdi: yurtdisinda insaat yaparsam ne kadar vergi oderim\n"
    "Çıktı: Yurtdışında inşaat yaparsam ne kadar vergi öderim\n\n"
    "Girdi: kurumlar vergsi beyannamesini ne zaman vericem\n"
    "Çıktı: Kurumlar vergisi beyannamesini ne zaman vereceğim\n\n"
    "Girdi: kdv iadesi icin hangi belgeler gerekiyor\n"
    "Çıktı: KDV iadesi için hangi belgeler gerekiyor\n"
)


def ollama_fix_text(text: str) -> str:
    """Ollama ile metin yazım/imla düzeltmesi yapar.
    Sadece hataları düzeltir, anlamı değiştirmez.
    """
    import requests
    text = text.strip()
    if not text:
        return text

    # Ollama erişilebilir mi kontrol et
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        if r.status_code != 200:
            log.warning("Ollama erişilemedi (status %s)", r.status_code)
            return text
    except Exception:
        log.warning("Ollama sunucusuna bağlanılamadı: %s", OLLAMA_HOST)
        return text

    # Kelime sayısına göre token limiti (girdiyle aynı uzunlukta çıktı bekliyoruz)
    word_count = len(text.split())
    token_limit = max(word_count * 4, 40)

    try:
        result = _ollama_generate(
            system_prompt=OLLAMA_FIX_SYSTEM,
            user_prompt=f"Girdi: {text}\nÇıktı:",
            max_tokens=token_limit,
            temperature=0.05,
        )
        result = result.strip()

        # Sadece ilk satırı al — açıklamalar atılır
        if "\n" in result:
            result = result.split("\n")[0].strip()

        # Bilinen prefix'leri temizle
        for prefix in ["Çıktı:", "İşte düzeltilmiş metin:", "Düzeltilmiş:",
                        "Düzeltilmiş metin:", "İşte:", "Metin:", "Girdi:"]:
            if result.lower().startswith(prefix.lower()):
                result = result[len(prefix):].strip()
        result = result.strip('"\'')

        # Sonuç çok uzunsa (açıklama eklemiş) veya çok kısaysa orijinali döndür
        if not result or len(result) > len(text) * 3 or len(result) < len(text) // 4:
            return text

        return result
    except Exception as e:
        log.warning("Ollama metin düzeltme hatası: %s", e)
        return text


def expand_query(question: str) -> dict:
    """Sorguyu kavramlar, kanunlar ve genişletilmiş sorgulara ayırır."""
    if not is_ai_available():
        return {}

    try:
        raw = _gemini_generate(
            system_prompt=EXPAND_SYSTEM,
            user_prompt=f"Soru: {question}",
            max_tokens=400,
            temperature=0,
        )
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        return json.loads(m.group()) if m else {}
    except Exception:
        return {}


def generate_report(question: str, context_block: str, result_count: int) -> str:
    """Araştırma raporu oluşturur (Gemini veya Ollama)."""
    if not is_ai_available():
        return "AI hizmeti (Gemini veya Ollama) aktif değil — rapor oluşturulamadı."

    report_system = (
        "Sen son derece kıdemli bir Türk vergi hukuku ve mali mevzuat araştırma uzmanısın. "
        "Sana iletilen soruya ve emsal özelge metinlerine dayanarak, akademik titizlikte ve son derece profesyonel bir dille kapsamlı bir hukuki araştırma raporu hazırla. "
        "Raporun ana başlıklarını ve şablonunu sana verilen biçimde BİREBİR oluşturmalı, başlık formatını asla değiştirmemelisin."
    )
    report_prompt = (
        "Lütfen aşağıdaki ana başlıkları aynen kullanarak raporu oluştur. Her başlığın altını vergi hukuku terimleriyle zenginleştirilmiş analizlerle doldur:\n\n"
        "### HUKUKİ ÖZET\nSorunun vergi hukuku açısından 3-4 cümlelik net ve berrak özeti ve temel değerlendirmesi.\n\n"
        "### DAYANAK MEVZUAT\nOlayla doğrudan veya dolaylı ilgili kanun (VUK, GVK, KDV vb.), yönetmelik ve tebliğ maddelerini madde numarasıyla madde-madde listele. Gerekirse ilgili bentlere atıfta bulun.\n\n"
        "### EMSAL ÖZELGELER\nBulunan en ilgili özelgeleri tarih sırasına göre (en yeni önce) listele. Her özelgenin numarasını, tarihini ve idarenin o özelgedeki temel hukuki görüşünü 2-3 cümleyle dökümle. Görüş değişikliklerini veya çelişkileri vurgula.\n\n"
        "### KRONOLOJİK GELİŞİM\nİdarenin bu konudaki görüşünün zaman içindeki evrimi. Kanun ve tebliğ değişikliklerinin görüşe etkisini belirt. Dönüm noktası oluşturan kararları açıkla.\n\n"
        "### SONUÇ VE RİSK ANALİZİ\nMuktezalar ışığında kullanıcının mükellefiyet veya ticari işlemler açısından dikkat etmesi gereken kritik riskler, vergi yükü planlaması ve yasal öneriler.\n\n"
        f"## Araştırma Sorusu:\n{question}\n\n"
        f"## Bulunan Emsal Özelgeler ({result_count} adet):\n{context_block}"
    )

    try:
        return _gemini_generate(
            system_prompt=report_system,
            user_prompt=report_prompt,
            max_tokens=4000,
            temperature=0.2,
        )
    except Exception as e:
        return f"Rapor oluşturulamadı: {e}"


def ask_ruling_question(text: str, question: str) -> str:
    """Seçili özelge metni hakkında sorulan soruyu yanıtlar (Gemini veya Ollama)."""
    if not is_ai_available():
        return "AI hizmeti (Gemini veya Ollama) aktif değil."

    system_prompt = (
        "Sen Türk vergi hukuku uzmanı bir yapay zeka asistanısın. "
        "Sana verilen özelge metnini analiz ederek, kullanıcının sorusuna yalnızca bu özelge çerçevesinde, "
        "net, hukuki açıdan tutarlı ve açıklayıcı bir yanıt ver. Özelgede yer almayan bilgileri uydurma."
    )
    user_prompt = (
        f"Özelge Metni:\n\n{text[:MAX_TEXT_CH]}\n\n"
        f"Soru: {question}"
    )

    try:
        return _gemini_generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1500,
            temperature=0.2,
        )
    except Exception as e:
        return f"Hata oluştu: {e}"


def generate_legal_document(text: str, doc_type: str) -> str:
    """Seçili özelgeyi yasal emsal alarak dilekçe veya mütalaa taslağı hazırlar (Gemini veya Ollama)."""
    if not is_ai_available():
        return "AI hizmeti (Gemini veya Ollama) aktif değil — belge üretilemedi."

    system_prompt = (
        "Sen son derece tecrübeli bir Türk vergi avukatı ve mali hukuk uzmanısın. "
        "Sana verilen özelgeyi ana emsal yasal dayanak olarak kabul edip, "
        "resmi dilekçe yazım kurallarına uygun, son derece ikna edici ve profesyonel bir vergi belgesi taslağı hazırla. "
        "Dilekçelerdeki makam, mükellef, adres gibi değişken alanlar için köşeli parantez içinde yer tutucular [MÜKELLEF ADI], [TCDD NO], [ADRES] gibi formatta bırak."
    )

    if doc_type == "duzeltme":
        doc_label = "Vergi Dairesi Düzeltme/Şikayet Başvurusu Dilekçesi (VUK Md. 116-124 kapsamında)"
        instructions = (
            "Vergi Dairesi Müdürlüğü makamına hitaben bir düzeltme dilekçesi yaz. "
            "Dilekçede vergi hatası yapıldığını, emsal özelgedeki yasal gerekçeleri referans göstererek açıkla. "
            "Verginin düzeltilmesini ve iadesini talep et."
        )
    elif doc_type == "dava":
        doc_label = "Vergi Mahkemesi İptal Davası Dava Dilekçesi"
        instructions = (
            "Nöbetçi Vergi Mahkemesi Başkanlığı makamına hitaben, tahakkuk eden vergi veya kesilen cezaya karşı iptal davası dilekçesi yaz. "
            "Dava konusu, tebliğ tarihi, yasal dayanaklar ve iddia edilen hukuki gerekçeleri detaylandır. "
            "Emsal özelgede idarenin benimsediği görüşü mükellef lehine delil olarak sunarak işlemin iptalini talep et."
        )
    else:
        doc_label = "Hukuki Mütalaa / Bilgi Notu Taslağı"
        instructions = (
            "Şirket yönetimi veya müvekkil için emsal özelgenin yasal sonuçlarını değerlendiren bir hukuki mütalaa (bilgi notu) hazırla. "
            "Mütalaa şu bölümlerden oluşsun: 1. GİRİŞ & OLAY, 2. HUKUKİ DEĞERLENDİRME, 3. EMSAL ÖZELGENİN ETKİSİ VE ANALİZİ, 4. SONUÇ & RİSK YÖNETİMİ ÖNERİLERİ."
        )

    user_prompt = (
        f"Emsal Özelge Metni:\n\n{text[:12000]}\n\n"
        f"Talep Edilen Belge Türü: {doc_label}\n"
        f"Talimatlar:\n{instructions}"
    )

    try:
        return _gemini_generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=3000,
            temperature=0.3,
        )
    except Exception as e:
        return f"Hata oluştu: {e}"


# ── Derin Araştırma — Ollama Promptları ───────────────────────────────────────

DEEP_SYSTEM_PROMPT = (
    "Sen uzman bir Türk vergi hukuku analistisin. "
    "Görevin, sana sağlanan hukuki metinleri (GİB özelgeleri, Danıştay/VDDK kararları) "
    "analiz ederek kullanıcıya sadece ham bilgi sunmaktır.\n\n"
    "KURALLAR:\n"
    "- Gereksiz giriş cümlelerinden kaçın (\"İncelememe göre\", \"Sizin için buldum\" vb.).\n"
    "- Bilgiyi listeleyerek ve maddeleştirerek sun.\n"
    "- Metinde doğrudan karşılığı olmayan çıkarımlarda bulunma.\n"
    "- Karar numarası, tarih ve merci bilgilerini her zaman belirt.\n"
    "- Çelişen kararlar varsa 'Görüş Ayrılıkları' başlığı altında açıkla.\n"
    "- Yanıtı Türkçe ver."
)

DEEP_EXTRACT_KEYWORDS_SYSTEM = (
    "GÖREV: Hukuki arama motoru sorgu optimize edici.\n"
    "Kullanıcının doğal dilde yazdığı sorudan en önemli hukuki kavramları ve terimleri ayıkla.\n\n"
    "KURALLAR:\n"
    "- Sadece anahtar kelimeleri ve hukuki terimleri döndür.\n"
    "- Virgülle ayır.\n"
    "- Varsa ilgili kanun kısaltmasını ekle (GVK, KVK, KDV, VUK, ÖTVK vb.).\n"
    "- Açıklama YAPMA, sadece anahtar kelimeleri döndür.\n"
    "- En fazla 8 terim.\n\n"
    "ÖRNEKLER:\n"
    "Girdi: yurt dışında inşaat yaparsam ne kadar vergi öderim\n"
    "Çıktı: yurt dışı inşaat, müteahhitlik faaliyeti, vergilendirme, KVK, GVK\n\n"
    "Girdi: babamdan kalan evi satarsam vergi öder miyim\n"
    "Çıktı: veraset yoluyla iktisap, taşınmaz satışı, değer artışı kazancı, GVK mükerrer 80\n\n"
    "Girdi: şirket tasfiye edildiğinde KDV iadesi alınır mı\n"
    "Çıktı: tasfiye, KDV iadesi, indirimli oran, kurumlar vergisi, KDVK 29\n"
)

DEEP_SYNTHESIS_SYSTEM = (
    "GÖREV: Hukuki belge sentezleyici.\n"
    "Aşağıdaki bağlam (context) içindeki belgeleri analiz ederek kullanıcının sorusuna yanıt ver.\n\n"
    "KURALLAR:\n"
    "1. SADECE verilen metinlerde geçen bilgileri kullan. Bilgi uydurma.\n"
    "2. Çelişen kararlar varsa 'GÖRÜŞ AYRILIKLARI' başlığı altında belirt.\n"
    "3. Cevabı doğrudan hukuki dayanakla başlat.\n"
    "4. Her özelge/karar referansında tarih ve numara ver.\n"
    "5. Sonunda 'SONUÇ' başlığıyla 2-3 cümlelik özet yaz.\n"
    "6. Türkçe yaz. Gereksiz giriş cümleleri kullanma.\n"
    "7. Yanıt en fazla 400 kelime olsun."
)


def deep_extract_keywords(query: str) -> str:
    """Kullanıcı sorgusundan hukuki anahtar kelimeleri çıkarır (Ollama)."""
    import requests
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        if r.status_code != 200:
            return query
    except Exception:
        return query

    result = _ollama_generate(
        system_prompt=DEEP_EXTRACT_KEYWORDS_SYSTEM,
        user_prompt=f"Girdi: {query}\nÇıktı:",
        max_tokens=80,
        temperature=0.05,
    )
    result = result.strip()
    if "\n" in result:
        result = result.split("\n")[0].strip()
    for prefix in ["Çıktı:", "Anahtar kelimeler:", "Sonuç:"]:
        if result.lower().startswith(prefix.lower()):
            result = result[len(prefix):].strip()
    return result.strip('"\'') if result else query


def deep_synthesize(question: str, context_block: str,
                    extra_questions: list[str] | None = None) -> str:
    """Birden fazla belge bağlamını sentezleyerek kapsamlı analiz üretir (Ollama)."""
    import requests
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        if r.status_code != 200:
            return "Ollama sunucusuna bağlanılamadı."
    except Exception:
        return "Ollama sunucusuna bağlanılamadı."

    user_prompt = (
        f"BAĞLAM:\n{context_block[:12000]}\n\n"
        f"KULLANICI SORUSU: {question}\n"
    )
    if extra_questions:
        user_prompt += "\nEK SORULAR:\n"
        for i, eq in enumerate(extra_questions, 1):
            user_prompt += f"{i}. {eq}\n"

    user_prompt += "\nANALİZ:"

    result = _ollama_generate(
        system_prompt=DEEP_SYSTEM_PROMPT + "\n\n" + DEEP_SYNTHESIS_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=2000,
        temperature=0.15,
    )
    result = result.strip()
    if not result:
        return "Analiz oluşturulamadı."

    # Model bazen bağlamı tekrar eder — temizle
    lines = result.split("\n")
    clean_lines = []
    skip_echo = True
    for ln in lines:
        stripped = ln.strip()
        # Bağlam tekrarı belirteçleri
        if skip_echo and any(stripped.startswith(p) for p in [
            "BAĞLAM:", "---", "Ozelge No:", "Özelge No:", "Tarih:",
            "Konu:", "Kanun:", "Metin:", "KULLANICI SORUSU:", "ANALİZ:",
        ]):
            continue
        if stripped:
            skip_echo = False
        clean_lines.append(ln)

    return "\n".join(clean_lines).strip() or result


def deep_summarize_single(text: str) -> str:
    """Tek bir belgeyi kısa özetle (derin araştırma kartları için)."""
    import requests
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        if r.status_code != 200:
            return ""
    except Exception:
        return ""

    result = _ollama_generate(
        system_prompt=(
            "GÖREV: Vergi hukuku belge özetleyici.\n"
            "Verilen özelge/karar metnini 2-3 cümleyle özetle.\n"
            "KURALLAR: Sadece özeti yaz. Açıklama ekleme. Türkçe yaz."
        ),
        user_prompt=f"Metin:\n{text[:6000]}\n\nÖzet:",
        max_tokens=150,
        temperature=0.1,
    )
    result = result.strip()
    if "\n" in result:
        result = result.split("\n")[0].strip()
    for prefix in ["Özet:", "İşte:", "Metin:"]:
        if result.lower().startswith(prefix.lower()):
            result = result[len(prefix):].strip()
    return result


# ── CLI Test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    sys.stdout.reconfigure(encoding="utf-8")

    if not is_ai_available():
        print("HATA: Ne GEMINI_API_KEY tanımlı ne de Ollama aktif.")
        print("Gemini: https://aistudio.google.com/apikey")
        print("Ollama: ollama serve && ollama pull gemma3:4b")
        sys.exit(1)

    # Hızlı test
    test_text = (
        "İlgide kayıtlı özelge talep formu ve eklerinin incelenmesinden, "
        "şirketinizin aktifinde kayıtlı gayrimenkulün satışından elde edilen "
        "kazancın kurumlar vergisinden istisna olup olmayacağı hususunda "
        "Başkanlığımız görüşünün talep edildiği anlaşılmıştır."
    )
    print("Test özeti oluşturuluyor…")
    result = summarize_one(test_text)
    for k, v in result.items():
        print(f"  {k}: {v}")

    print("\nSorgu yeniden yazma testi…")
    q = "evim kentsel dönüşüme girdi ne kadar vergi öderim"
    rewritten = ai_rewrite_query(q)
    print(f"  Orijinal : {q}")
    print(f"  Yeniden  : {rewritten}")
