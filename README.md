# VDDK Karar Arama

Danıştay **Vergi Dava Daireleri Kurulu (VDDK)** kararları için Türkçe arama
arayüzü ve scraper. Karar veritabanını yerel SQLite'ta tutar; FTS5 ile tam
metin arama, esas/karar numarası, tarih aralığı ve mevzuat filtrelemesi sunar.

> Veriler [karararama.danistay.gov.tr](https://karararama.danistay.gov.tr)
> üzerindeki resmî karar arama servisindendir. Bu proje resmî bir Danıştay
> ürünü değildir; toplanan kararlar için resmî kaynak esas alınmalıdır.

## Özellikler

- **Tam metin arama** (FTS5; `ç/ö/ü` katlamalı, prefix eşleşmeli)
- **Yapısal filtreler**: esas yılı/no, karar yılı/no, karar tarihi aralığı, mevzuat
- **Sıralama**: ilgi, tarih, esas no, karar no
- **Karar detay sayfası**: özet, tam metin, mevzuat referansları, kaynak bağlantısı
- **JSON API** (`/api/search`, `/api/stats`)
- **Nazik scraper**: rate-limit, user-agent, CSRF cookie, JSON+HTML yedek parser

## Hızlı başlangıç

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Veritabanını oluştur
python scripts/init_db.py

# 2) (İsteğe bağlı) Demo veri ile arayüzü hemen test et
python scripts/seed_demo.py

# 3) (Veya) Resmî siteden VDDK kararlarını çek
python scraper/danistay_scraper.py --pages 5 --delay 2
python scraper/danistay_scraper.py --keyword "transfer fiyatlandırması" --pages 3
python scraper/danistay_scraper.py --year-from 2020 --year-to 2024 --pages 50

# 4) Sunucuyu başlat
python server/app.py
# → http://localhost:5000
```

## Dizin yapısı

```
.
├── server/
│   ├── app.py              # Flask uygulaması ve arama endpoint'leri
│   ├── db.py               # SQLite şeması + FTS5 + upsert yardımcıları
│   ├── templates/          # Türkçe Jinja2 şablonları
│   └── static/             # CSS
├── scraper/
│   └── danistay_scraper.py # karararama.danistay.gov.tr istemcisi
├── scripts/
│   ├── init_db.py
│   └── seed_demo.py        # UI testi için işaretli demo kayıtlar
├── data/                   # decisions.db burada oluşur (git'lenmez)
└── requirements.txt
```

## Arama dili

`q` alanında birden fazla kelime girilirse hepsi (AND) eşleşmeli ve her sözcük
ön-ek (prefix) olarak da kabul edilir. FTS5 `unicode61 remove_diacritics 2`
tokenizer'ı `ç → c`, `ö → o`, `ü → u`, `é → e` gibi diakritikleri katlar;
Türkçeye özgü `ş`, `ğ`, `ı` ayrı harf olarak korunur (`şirket` `sirket`'e
eşit değildir).

## API

| Yöntem | Yol           | Açıklama                                                    |
| ------ | ------------- | ----------------------------------------------------------- |
| GET    | `/api/search` | `q`, `esas_yil`, `esas_no`, `karar_yil`, `karar_no`, `tarih_baslangic`, `tarih_bitis`, `mevzuat`, `sort`, `page` parametreleri |
| GET    | `/api/stats`  | Toplam kayıt + yıllara göre dağılım                         |

Örnek:
```bash
curl 'http://localhost:5000/api/search?q=transfer+fiyatland%C4%B1rmas%C4%B1&page=1'
```

## Scraper notları

- Sunucuya yük bindirmemek için varsayılan istek aralığı **1.5 sn**'dir
  (`--delay` ile artırın).
- Sadece "Vergi Dava Daireleri Kurulu" daire koduyla işaretli kararlar
  veritabanına yazılır.
- Karararama'nın iç şeması zaman içinde değişebilir; `parse_decision` ve
  `parse_html_fallback` esnek tutulmuştur, alanlar eşleşmezse atlanır.
- Toplu indirme yapmadan önce sitenin kullanım koşullarına ve
  `robots.txt` dosyasına uyduğunuzdan emin olun.

## Lisans

İçerik (Danıştay kararları) Türkiye Cumhuriyeti kamu kaynaklıdır. Bu repo
yalnızca araç katmanını içerir.
