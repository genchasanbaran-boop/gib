"""
GİB Özelge Arama — Bağımsız Otomatik NLP ve Arama Testleri (pytest gerektirmez)
"""

import sys
import os
import pandas as pd

# Proje dizinini sys.path'e ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import turkish_stem
import search_ozelge

def test_config_loading():
    """Merkezi config.py dosyasının doğru yüklenip yüklenmediğini test eder."""
    print("1. test_config_loading çalıştırılıyor...")
    assert config.OUTPUT_DIR is not None
    assert config.RRF_K == 60
    assert config.TOP_N_DEFAULT == 25
    print("   [OK] Config başarıyla yüklendi.")

def test_turkish_stemming():
    """Zeyrek ve turkish_stem Türkçe kök bulma doğruluğunu test eder."""
    print("2. test_turkish_stemming çalıştırılıyor...")
    test_cases = {
        "faturaların": "fatura",
        "vergisi": "vergi",
        "satarsam": "sat",
        "amortismanı": "amortisman",
        "mükelleflerin": "mükellef",
    }
    
    for word, expected_root in test_cases.items():
        root = turkish_stem.get_root(word)
        print(f"   Kelime: {word:15} -> Bulunan Kök: {root:15} | Beklenen: {expected_root}")
        assert root.lower() == expected_root.lower()
    print("   [OK] Türkçe stemming başarıyla doğrulandı.")

def test_turkish_normalization():
    """Türkçe karakter normalizasyon fonksiyonunu test eder."""
    print("3. test_turkish_normalization çalıştırılıyor...")
    raw_text = "Şirketimizin aktifinde kayıtlı gayrimenkulün satışı KDV"
    normalized = turkish_stem._normalize_tr(raw_text)
    print(f"   Orijinal: {raw_text}")
    print(f"   Normalize: {normalized}")
    assert "ş" not in normalized
    assert "ı" not in normalized
    assert "ö" not in normalized
    assert "sirketimizin" in normalized
    assert "kdv" in normalized
    print("   [OK] Türkçe karakter normalizasyonu başarıyla doğrulandı.")

def test_tokenize_nlp():
    """Tokenize fonksiyonunun hem kelimeleri hem de Türkçe kökleri içerdiğini doğrular."""
    print("4. test_tokenize_nlp çalıştırılıyor...")
    text = "Şirketimizin gayrimenkul satışı"
    tokens = search_ozelge.tokenize(text)
    print(f"   Metin: {text}")
    print(f"   Tokenlar: {tokens}")
    assert "gayrimenkul" in tokens
    assert "satış" in tokens or "sat" in tokens or "satis" in tokens
    print("   [OK] Tokenize ve kök zenginleştirme başarıyla doğrulandı.")

def test_fuzzy_exact_match():
    """Fuzzy/Soft check_exact_match fonksiyonunun kısaltmaları ve ekli terimleri doğru eşleştirdiğini test eder."""
    print("5. test_fuzzy_exact_match çalıştırılıyor...")
    row = pd.Series({
        "baslik": "Gayrimenkul Satışında Kurumlar Vergisi İstisnası",
        "konu": "Şirket aktifindeki taşınmazın devrinde KDV muafiyeti hakkında.",
        "icerik_metin": "İlgide kayıtlı özelge talep formunuzda, katma değer vergisi istisnası hakkında bilgi talep edilmektedir..."
    })
    
    # 1. Kısaltma eşleşmesi (KDV -> katma değer vergisi)
    assert search_ozelge.check_exact_match("KDV istisnası", row) == True
    print("   - KDV kısaltma eşleşmesi: OK")
    
    # 2. Türkçe ekli terimlerin esnek eşleşmesi (gayrimenkulün satışı -> gayrimenkul satış)
    assert search_ozelge.check_exact_match("gayrimenkulün satışı", row) == True
    print("   - Türkçe ekli fuzzy eşleşme: OK")
    
    # 3. Alakasız arama sorgusunun elenmesi
    assert search_ozelge.check_exact_match("özel tüketim vergisi", row) == False
    print("   - Alakasız sorgunun filtrelenmesi: OK")
    print("   [OK] Fuzzy exact match başarıyla doğrulandı.")

def main():
    print("="*60)
    print(" GİB Özelge Arama NLP ve Arama Test Suite")
    print("="*60)
    try:
        test_config_loading()
        test_turkish_stemming()
        test_turkish_normalization()
        test_tokenize_nlp()
        test_fuzzy_exact_match()
        print("="*60)
        print(" TEBRIKLER! TUM TESTLER BASARIYLA TAMAMLANDI!")
        print("="*60)
    except AssertionError as e:
        print("\n[HATA] Bir test assertion başarısız oldu!", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[HATA] Beklenmeyen bir hata oluştu: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
