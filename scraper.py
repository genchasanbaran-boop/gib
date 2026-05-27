"""
GİB Özelge Scraper
API: POST https://gib.gov.tr/api/gibportal/mevzuat/ozelge/list
"""

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, asdict, field, fields
from datetime import datetime
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)

# ── Sabitler ──────────────────────────────────────────────────────────────────
API_URL    = "https://gib.gov.tr/api/gibportal/mevzuat/ozelge/list"
PAGE_SIZE  = int(os.getenv("PAGE_SIZE",  "100"))
MAX_RECORDS= int(os.getenv("MAX_RECORDS", "0"))      # 0 = tümü
DELAY      = float(os.getenv("REQUEST_DELAY", "0.8")) # saniye
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")

BASE_BODY  = {"status": 2, "deleted": False, "ktype": 99}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/147.0.0.0 Safari/537.36"
    ),
    "Accept":       "application/json, text/plain, */*",
    "Content-Type": "application/json",
    "Referer":      "https://www.gib.gov.tr/",
}


# ── Veri Modeli ───────────────────────────────────────────────────────────────
@dataclass
class Ozelge:
    id:          int    = 0
    ozelge_no:   str    = ""   # API: ozelgeNo
    tarih:       str    = ""   # API: ozelgeTarih  (ISO)
    baslik:      str    = ""   # API: title
    konu:        str    = ""   # description HTML'den parse
    kanun_no:    str    = ""   # API: kanunNo
    kanun_adi:   str    = ""   # API: kanunTitle
    ilgili_maddeler: str = ""  # maddeList'ten
    url:         str    = ""   # API: siteLink
    icerik_html: str    = ""   # API: description (ham HTML)
    icerik_metin:str    = ""   # description'dan düz metin


# ── Konu ayrıştırma (HTML description'dan) ────────────────────────────────────
def _parse_description(html: str) -> tuple[str, str]:
    """HTML description'dan (konu, düz metin) döndürür."""
    if not html:
        return "", ""
    soup = BeautifulSoup(html, "lxml")
    konu = ""
    for row in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in row.find_all("td")]
        if cells and "Konu" in cells[0]:
            # ['Konu', ':', '<konu metni>', ...]
            idx = next((i for i, c in enumerate(cells) if c == ":"), None)
            if idx is not None and idx + 1 < len(cells):
                konu = cells[idx + 1]
            break
    metin = soup.get_text(separator="\n", strip=True)
    return konu, metin


def _format_maddeler(madde_list: list) -> str:
    if not madde_list:
        return ""
    return "; ".join(
        m.get("title", "").strip()
        for m in madde_list
        if m.get("title")
    )


# ── API çağrısı ────────────────────────────────────────────────────────────────
def fetch_page(
    session:    requests.Session,
    page:       int,
    body:       dict,
    retries:    int = 5,
) -> dict:
    """Tek bir sayfanın resultContainer verisini döndürür."""
    params = {
        "page":          page,
        "size":          PAGE_SIZE,
        "sortFieldName": "ozelgeTarih",
        "sortType":      "DESC",
    }
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(
                API_URL, params=params, json=body,
                headers=HEADERS, timeout=35,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != 200:
                raise ValueError(f"API hatası: {data.get('statusMessage')}")
            return data["resultContainer"]
        except Exception as exc:
            if attempt == retries:
                raise
            wait_time = 2 ** attempt
            log.warning("Sayfa %d, deneme %d/%d başarısız. %d saniye bekleniyor... Hata: %s", 
                        page, attempt, retries, wait_time, exc)
            time.sleep(wait_time)


# ── Satıra dönüştürme ─────────────────────────────────────────────────────────
def _item_to_ozelge(item: dict) -> Ozelge:
    konu, metin = _parse_description(item.get("description", ""))
    tarih_raw = item.get("ozelgeTarih", "")
    tarih = tarih_raw[:10] if tarih_raw else ""  # "2026-04-16T00:00:00" → "2026-04-16"

    return Ozelge(
        id            = item.get("id", 0),
        ozelge_no     = item.get("ozelgeNo", "") or "",
        tarih         = tarih,
        baslik        = item.get("title", "") or "",
        konu          = konu,
        kanun_no      = str(item.get("kanunNo", "") or ""),
        kanun_adi     = item.get("kanunTitle", "") or "",
        ilgili_maddeler = _format_maddeler(item.get("maddeList") or []),
        url           = item.get("siteLink", "") or "",
        icerik_html   = item.get("description", "") or "",
        icerik_metin  = metin,
    )


# ── Ana çekme fonksiyonu ──────────────────────────────────────────────────────
def _safe_filename(name: str) -> str:
    """Windows için güvenli dosya adı üretir; geçersiz karakter ve boşluk temizler."""
    # Kontrol karakterleri (tab, newline, vb.) ve Windows'ta yasak karakterler
    bad = set(r'\/:*?"<>|') | set(range(32))
    result = "".join(
        "_" if (ord(c) in bad or c in bad) else c
        for c in name
    )
    return result.strip("_ ") or "unnamed"


def _save_txt_files(records: list[Ozelge], txt_dir: str) -> None:
    """Her özelgeyi ayrı bir .txt dosyası olarak kaydeder."""
    os.makedirs(txt_dir, exist_ok=True)
    for rec in records:
        # Dosya adı: önce ozelge_no, yoksa id
        raw_name = rec.ozelge_no.strip() if rec.ozelge_no.strip() else str(rec.id)
        safe_name = _safe_filename(raw_name)
        path = os.path.join(txt_dir, f"{safe_name}.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"Özelge No   : {rec.ozelge_no}\n")
            fh.write(f"Tarih       : {rec.tarih}\n")
            fh.write(f"Başlık      : {rec.baslik}\n")
            fh.write(f"Konu        : {rec.konu}\n")
            fh.write(f"Kanun No    : {rec.kanun_no}\n")
            fh.write(f"Kanun Adı   : {rec.kanun_adi}\n")
            fh.write(f"Maddeler    : {rec.ilgili_maddeler}\n")
            fh.write(f"URL         : {rec.url}\n")
            fh.write("\n" + "─" * 60 + "\n\n")
            fh.write(rec.icerik_metin)
    log.info("TXT dosyaları kaydedildi: %s  (%d dosya)", txt_dir, len(records))


def run(
    start_date:  Optional[str] = None,   # "YYYY-MM-DD"
    end_date:    Optional[str] = None,   # "YYYY-MM-DD"
    kanun_id:    Optional[int] = None,
    max_records: int = MAX_RECORDS,
    save_txt:    bool = False,
    start_page:  int = 0,
    end_page:    Optional[int] = None,   # dahil; None = tümü
) -> tuple:
    """
    Özelgeleri çeker ve DataFrame döndürür.

    Args:
        start_date:  Başlangıç tarihi (dahil), ör. "2024-01-01"
        end_date:    Bitiş tarihi (dahil), ör. "2026-04-27"
        kanun_id:    Belirli bir kanuna filtrele (ör. 440 = Veraset Kanunu)
        max_records: En fazla kaç kayıt çekilsin (0 = tümü)
        save_txt:    Her özelgeyi ayrı .txt dosyası olarak kaydet
        start_page:  Başlangıç sayfa numarası (0-indexed)
        end_page:    Bitiş sayfa numarası dahil (None = tümü)
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # POST body hazırla
    body = dict(BASE_BODY)
    if start_date:
        body["ozelgeStartDate"] = f"{start_date}T00:00:00"
    if end_date:
        body["ozelgeEndDate"] = f"{end_date}T23:59:59"
    if kanun_id:
        body["kanunId"] = kanun_id

    session = requests.Session()

    # İlk (veya belirtilen başlangıç) sayfadan toplam bilgiyi al
    log.info("İlk sayfa çekiliyor…")
    first_rc = fetch_page(session, page=start_page, body=body)
    total_elements = first_rc["totalElements"]
    total_pages    = first_rc["totalPages"]

    # Sayfa aralığını hesapla
    page_end = (end_page + 1) if end_page is not None else total_pages
    page_end = min(page_end, total_pages)

    if max_records and max_records < total_elements:
        max_pages = start_page + (max_records + PAGE_SIZE - 1) // PAGE_SIZE
        page_end  = min(page_end, max_pages)
        log.info(
            "Toplam %d özelge; MAX_RECORDS=%d, sayfa %d-%d çekilecek.",
            total_elements, max_records, start_page, page_end - 1,
        )
    else:
        log.info(
            "Toplam %d özelge, %d sayfa. Çekilecek: %d-%d.",
            total_elements, total_pages, start_page, page_end - 1,
        )

    records: list[Ozelge] = []
    records.extend(_item_to_ozelge(item) for item in first_rc["content"])

    for page in tqdm(range(start_page + 1, page_end), desc="Sayfalar", unit="sayfa"):
        if max_records and len(records) >= max_records:
            break
        time.sleep(DELAY)
        try:
            rc = fetch_page(session, page=page, body=body)
            records.extend(_item_to_ozelge(item) for item in rc["content"])
        except Exception as exc:
            log.error("Sayfa %d atlandı: %s", page, exc)

    if max_records:
        records = records[:max_records]

    df = pd.DataFrame([asdict(r) for r in records])

    # CSV + JSON kaydet
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"ozelgeler_{ts}"
    csv_path  = os.path.join(OUTPUT_DIR, f"{stem}.csv")
    json_path = os.path.join(OUTPUT_DIR, f"{stem}.json")

    df.to_csv(csv_path,  index=False, encoding="utf-8-sig")
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)
    log.info("Kaydedildi: %s  (%d kayıt)", csv_path, len(df))

    # İsteğe bağlı: her özelge ayrı .txt
    if save_txt:
        txt_dir = os.path.join(OUTPUT_DIR, f"{stem}_txt")
        _save_txt_files(records, txt_dir)

    return df, csv_path


# ── CLI ───────────────────────────────────────────────────────────────────────
def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GİB özelge veri tabanını çeker ve CSV/JSON olarak kaydeder."
    )
    p.add_argument("--start-date", metavar="YYYY-MM-DD", help="Başlangıç tarihi")
    p.add_argument("--end-date",   metavar="YYYY-MM-DD", help="Bitiş tarihi")
    p.add_argument("--kanun-id",   type=int, metavar="ID", help="Kanun ID filtresi")
    p.add_argument("--max",        type=int, default=MAX_RECORDS, metavar="N",
                   help="En fazla N kayıt çek (varsayılan: 0 = tümü)")
    p.add_argument("--page-size",  type=int, default=PAGE_SIZE, metavar="N",
                   help=f"Sayfa başına kayıt (varsayılan: {PAGE_SIZE})")
    p.add_argument("--start-page", type=int, default=0, metavar="N",
                   help="Başlangıç sayfa numarası (0-indexed, varsayılan: 0)")
    p.add_argument("--end-page",   type=int, default=None, metavar="N",
                   help="Bitiş sayfa numarası dahil (varsayılan: son sayfa)")
    p.add_argument(
        "--save-txt",
        action="store_true",
        help="Her özelgeyi ozelge_no.txt olarak output/<stem>_txt/ dizinine kaydet",
    )
    p.add_argument(
        "--from-csv",
        metavar="CSV",
        help="Yeni çekim yapmadan mevcut CSV'den .txt dosyaları üret",
    )
    p.add_argument(
        "--summarize",
        action="store_true",
        help="Çekilen özelgeleri Claude Batches API ile özetle (varsayılan)",
    )
    p.add_argument(
        "--summarize-streaming",
        action="store_true",
        help="Batches API yerine streaming ile tek tek özetle (küçük setler için)",
    )
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()

    # Sadece mevcut CSV'den txt üret, yeni çekim yapma
    if args.from_csv:
        df = pd.read_csv(args.from_csv, encoding="utf-8-sig")
        txt_dir = args.from_csv.replace(".csv", "_txt")
        int_fields = {"id"}
        records_from_csv = [
            Ozelge(**{
                f.name: (int(row[f.name]) if f.name in int_fields else str(row[f.name] or ""))
                for f in fields(Ozelge)
            })
            for _, row in df.iterrows()
        ]
        _save_txt_files(records_from_csv, txt_dir)
        import sys; sys.exit(0)

    PAGE_SIZE = args.page_size   # global override
    df, csv_path = run(
        start_date  = args.start_date,
        end_date    = args.end_date,
        kanun_id    = args.kanun_id,
        max_records = args.max,
        save_txt    = args.save_txt,
        start_page  = args.start_page,
        end_page    = args.end_page,
    )
    print(df[["id", "ozelge_no", "tarih", "baslik", "kanun_no"]].head(10).to_string(index=False))

    if args.summarize or args.summarize_streaming:
        from summarizer import summarize_csv
        use_batch = not args.summarize_streaming
        out = summarize_csv(csv_path, use_batch=use_batch)
        print(f"\nÖzet kaydedildi: {out}")
