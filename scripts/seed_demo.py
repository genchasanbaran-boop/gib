"""UI'yı test etmek için gerçek olmayan örnek kararları yükler.

Tüm kayıtlar `[DEMO]` ön ekiyle işaretlidir ve `karar_yil >= 9000` aralığında
sahte yıllar kullanır; gerçek Danıştay kararlarıyla karıştırılmasınlar diye.
Gerçek veri için `scraper/danistay_scraper.py` çalıştırılmalıdır.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from db import init_db, upsert_decision  # noqa: E402

DEMO = [
    {
        "esas_yil": 9001, "esas_no": 101, "karar_yil": 9001, "karar_no": 220,
        "karar_tarihi": "9001-03-14",
        "konu": "[DEMO] Transfer fiyatlandırması yoluyla örtülü kazanç dağıtımı",
        "ozet": "İlişkili kişi tanımının dar yorumlanmasına ilişkin Daire kararı ile "
                "Kurul kararı arasındaki içtihadi farklılığın giderilmesi.",
        "metin": "Bu kayıt arayüzü test etmek için üretilmiş demo metnidir. "
                 "Gerçek Danıştay VDDK kararı değildir.",
        "mevzuat": "5520 s. KVK md. 13",
    },
    {
        "esas_yil": 9001, "esas_no": 240, "karar_yil": 9002, "karar_no": 18,
        "karar_tarihi": "9002-01-29",
        "konu": "[DEMO] KDV iadesinde sahte belge kullanımı iddiası",
        "ozet": "Sahte belge kullanma iddiasıyla yapılan tarhiyatın hukuka uygunluğu; "
                "ispat külfeti ve karşıt inceleme şartı.",
        "metin": "Demo metin — gerçek karar değildir.",
        "mevzuat": "3065 s. KDVK md. 29; 213 s. VUK md. 359",
    },
    {
        "esas_yil": 9002, "esas_no": 503, "karar_yil": 9002, "karar_no": 612,
        "karar_tarihi": "9002-06-08",
        "konu": "[DEMO] Tarhiyat öncesi uzlaşma sonrası dava açma yasağı",
        "ozet": "Uzlaşılan vergi ve cezaya karşı dava açılamayacağı; uzlaşmanın "
                "kapsamı ve sonuçları.",
        "metin": "Demo metin — gerçek karar değildir.",
        "mevzuat": "213 s. VUK Ek md. 7-11",
    },
    {
        "esas_yil": 9003, "esas_no": 77, "karar_yil": 9003, "karar_no": 410,
        "karar_tarihi": "9003-09-22",
        "konu": "[DEMO] Vergi tekniği raporunun mükellefe tebliği zorunluluğu",
        "ozet": "Savunma hakkı kapsamında VTR'nin ihbarnameye eklenmesi; "
                "tebliğ edilmemesi halinde ihbarnamenin akıbeti.",
        "metin": "Demo metin — gerçek karar değildir.",
        "mevzuat": "213 s. VUK md. 35; AY md. 36",
    },
    {
        "esas_yil": 9003, "esas_no": 312, "karar_yil": 9004, "karar_no": 55,
        "karar_tarihi": "9004-02-11",
        "konu": "[DEMO] Zamanaşımının durması ve takdir komisyonuna sevk",
        "ozet": "Takdir komisyonuna sevkin zamanaşımını durdurması; sevkin amacı "
                "dışında kullanılamayacağına ilişkin değerlendirme.",
        "metin": "Demo metin — gerçek karar değildir.",
        "mevzuat": "213 s. VUK md. 114",
    },
    {
        "esas_yil": 9004, "esas_no": 198, "karar_yil": 9004, "karar_no": 770,
        "karar_tarihi": "9004-11-04",
        "konu": "[DEMO] Vergi hatası kapsamında düzeltme ve şikâyet yolu",
        "ozet": "Düzeltme şikâyet başvurusunun açıkça vergi hatasına ilişkin "
                "olması gerektiği; içtihat farklılığının giderilmesi.",
        "metin": "Demo metin — gerçek karar değildir.",
        "mevzuat": "213 s. VUK md. 116-126",
    },
]


def main() -> int:
    init_db()
    n = 0
    for row in DEMO:
        row.setdefault("daire", "Vergi Dava Daireleri Kurulu")
        row.setdefault("kaynak_url", "")
        upsert_decision(row)
        n += 1
    print(f"[ok] {n} demo kayıt eklendi/güncellendi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
