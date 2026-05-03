"""VDDK karar scraper'ı (karararama.danistay.gov.tr).

Resmî siteyi nazikçe sorgular, bulduğu Vergi Dava Daireleri Kurulu kararlarını
yerel SQLite veritabanına işler.

Kullanım:
    python scraper/danistay_scraper.py --pages 5
    python scraper/danistay_scraper.py --keyword "transfer fiyatlandırması" --pages 3
    python scraper/danistay_scraper.py --year-from 2020 --year-to 2024 --pages 50

Notlar:
    - İstekler arasına `--delay` saniye bekleme konulur (varsayılan 1.5 sn).
    - Site arayüzü değişebileceğinden, JSON cevap çözümlenemediğinde HTML
      cevap için BeautifulSoup ile yedek parser çalışır.
    - Yalnızca Vergi Dava Daireleri Kurulu (VDDK) kararları kaydedilir.
    - Toplu indirme kararları yayınlandığı resmî sitenin politikasına tabidir;
      kullanım yükümlülüğü tarayıcıyı çalıştırana aittir.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import requests
from bs4 import BeautifulSoup

# server/db.py modülüne erişim için path ekle
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from db import init_db, upsert_decision  # noqa: E402

BASE        = "https://karararama.danistay.gov.tr"
SEARCH_URL  = f"{BASE}/aramalist"
DETAIL_URL  = f"{BASE}/karar"
DAIRE_VDDK  = "Vergi Dava Daireleri Kurulu"

DEFAULT_HEADERS = {
    "User-Agent": (
        "VDDK-Search-Indexer/0.1 "
        "(+https://github.com/genchasanbaran-boop/gib; egitim/aratirma amacli)"
    ),
    "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
    "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.5",
    "Origin": BASE,
    "Referer": BASE + "/",
}


@dataclass
class ScrapeOptions:
    keyword: str = ""
    year_from: int | None = None
    year_to: int | None = None
    pages: int = 1
    page_size: int = 20
    delay: float = 1.5
    timeout: int = 30


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)
    # CSRF token / session cookie almak için ana sayfayı bir kez ziyaret et
    s.get(BASE + "/", timeout=30)
    return s


def build_payload(opts: ScrapeOptions, page: int) -> dict:
    """Karararama'nın bilinen aramalist payload şeması."""
    payload = {
        "data": {
            "arananKelime": opts.keyword,
            "BirimHrsId": [],
            "BirimHrsAdi": DAIRE_VDDK,
            "EsasYil": "",
            "EsasNoBaslangic": "",
            "EsasNoBitis": "",
            "KararYil": "",
            "KararNoBaslangic": "",
            "KararNoBitis": "",
            "TumKelimeleriIcer": opts.keyword,
            "BirebirAra": "",
            "Bulunmasin": "",
            "EsasYilSira": "",
            "KararYilSira": "",
            "AcikKararYilSira": "",
            "siralama": "1",
            "siralamaDirection": "desc",
            "pageSize": opts.page_size,
            "pageNumber": page,
        }
    }
    if opts.year_from:
        payload["data"]["KararYilBaslangic"] = opts.year_from
    if opts.year_to:
        payload["data"]["KararYilBitis"] = opts.year_to
    return payload


def parse_decision(item: dict) -> dict | None:
    """Liste cevabındaki tek kalemi normalize et."""
    daire = (item.get("birimAdi") or item.get("Birim") or "").strip()
    if DAIRE_VDDK.lower() not in daire.lower():
        return None

    esas_yil  = _to_int(item.get("esasYil")  or item.get("EsasYil"))
    esas_no   = _to_int(item.get("esasNo")   or item.get("EsasNo"))
    karar_yil = _to_int(item.get("kararYil") or item.get("KararYil"))
    karar_no  = _to_int(item.get("kararNo")  or item.get("KararNo"))
    tarih_raw = item.get("kararTarihi") or item.get("KararTarihi") or ""
    karar_tarihi = _normalize_date(str(tarih_raw))

    konu = (item.get("konu")     or item.get("kararKonu") or item.get("Konu") or "").strip()
    ozet = (item.get("ozet")     or item.get("kararOzeti") or "").strip()
    metin = (item.get("kararMetni") or item.get("KararMetni") or "").strip()
    mevzuat = (item.get("mevzuat") or item.get("Mevzuat") or "").strip()

    karar_id = item.get("id") or item.get("kararId") or item.get("Id")
    kaynak_url = f"{DETAIL_URL}?id={karar_id}" if karar_id else BASE + "/"

    if not (esas_yil and esas_no and karar_yil and karar_no):
        return None

    return {
        "daire": DAIRE_VDDK,
        "esas_yil": esas_yil, "esas_no": esas_no,
        "karar_yil": karar_yil, "karar_no": karar_no,
        "karar_tarihi": karar_tarihi,
        "konu": konu or _build_konu(esas_yil, esas_no, karar_yil, karar_no),
        "ozet": ozet,
        "metin": metin,
        "mevzuat": mevzuat,
        "kaynak_url": kaynak_url,
    }


def parse_html_fallback(html: str) -> Iterator[dict]:
    """Site JSON yerine HTML dönerse bunu satır-satır çözümle."""
    soup = BeautifulSoup(html, "lxml")
    for row in soup.select("tr.karar-row, .karar-item, .resultRow"):
        text = row.get_text(" ", strip=True)
        m = re.search(r"E\.\s*(\d{4})\s*/\s*(\d+).*?K\.\s*(\d{4})\s*/\s*(\d+)", text)
        if not m:
            continue
        esas_yil, esas_no, karar_yil, karar_no = (int(m.group(i)) for i in (1, 2, 3, 4))
        date_match = re.search(r"(\d{2})[./-](\d{2})[./-](\d{4})", text)
        karar_tarihi = (
            f"{date_match.group(3)}-{date_match.group(2)}-{date_match.group(1)}"
            if date_match else ""
        )
        yield {
            "daire": DAIRE_VDDK,
            "esas_yil": esas_yil, "esas_no": esas_no,
            "karar_yil": karar_yil, "karar_no": karar_no,
            "karar_tarihi": karar_tarihi,
            "konu": _build_konu(esas_yil, esas_no, karar_yil, karar_no),
            "ozet": text[:500],
            "metin": "",
            "mevzuat": "",
            "kaynak_url": BASE + "/",
        }


def fetch_page(session: requests.Session, opts: ScrapeOptions, page: int) -> tuple[list[dict], int]:
    payload = build_payload(opts, page)
    resp = session.post(SEARCH_URL, json=payload, timeout=opts.timeout)
    resp.raise_for_status()

    items: Iterable[dict] = []
    total = 0
    try:
        body = resp.json()
        if isinstance(body, dict):
            data = body.get("data") or body
            items = data.get("data") or data.get("results") or data.get("items") or []
            total = data.get("recordsTotal") or data.get("total") or 0
        elif isinstance(body, list):
            items = body
    except json.JSONDecodeError:
        items = list(parse_html_fallback(resp.text))

    parsed: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        norm = parse_decision(it)
        if norm:
            parsed.append(norm)
    return parsed, int(total or 0)


def fetch_detail(session: requests.Session, kararid: str | int, opts: ScrapeOptions) -> str:
    """İlgili kararın tam metnini çek (mümkünse)."""
    try:
        resp = session.get(DETAIL_URL, params={"id": kararid}, timeout=opts.timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        node = soup.select_one("#kararMetni, .karar-metni, article, .content")
        return node.get_text("\n", strip=True) if node else ""
    except requests.RequestException:
        return ""


def _to_int(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _normalize_date(value: str) -> str:
    """Çeşitli tarih biçimlerini ISO 'YYYY-MM-DD'ye çevir."""
    value = value.strip()
    if not value:
        return ""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", value)
    if m:
        return m.group(0)
    m = re.match(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{4})$", value)
    if m:
        return f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    return value


def _build_konu(esas_yil, esas_no, karar_yil, karar_no) -> str:
    return f"VDDK · E. {esas_yil}/{esas_no} · K. {karar_yil}/{karar_no}"


def run(opts: ScrapeOptions) -> int:
    init_db()
    session = make_session()
    saved = 0
    for page in range(1, opts.pages + 1):
        try:
            rows, total = fetch_page(session, opts, page)
        except requests.RequestException as exc:
            print(f"[hata] sayfa {page}: {exc}", file=sys.stderr)
            break
        if not rows:
            print(f"[bilgi] sayfa {page}: sonuç yok, durduruluyor.")
            break
        for row in rows:
            upsert_decision(row)
            saved += 1
        print(f"[ok] sayfa {page}/{opts.pages} işlendi · {len(rows)} kayıt "
              f"(toplam ~{total or '?'})")
        time.sleep(opts.delay)
    print(f"\nToplam {saved} VDDK kararı veritabanına yazıldı.")
    return saved


def main() -> int:
    p = argparse.ArgumentParser(description="VDDK (Vergi Dava Daireleri Kurulu) scraper'ı")
    p.add_argument("--keyword", default="", help="Aranacak anahtar kelime")
    p.add_argument("--year-from", type=int, default=None, help="Karar yılı başlangıcı")
    p.add_argument("--year-to",   type=int, default=None, help="Karar yılı bitişi")
    p.add_argument("--pages",     type=int, default=1,    help="İndirilecek sayfa sayısı")
    p.add_argument("--page-size", type=int, default=20,   help="Sayfa başına kayıt")
    p.add_argument("--delay",     type=float, default=1.5, help="İstekler arası bekleme (sn)")
    args = p.parse_args()
    opts = ScrapeOptions(
        keyword=args.keyword,
        year_from=args.year_from,
        year_to=args.year_to,
        pages=args.pages,
        page_size=args.page_size,
        delay=args.delay,
    )
    run(opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
