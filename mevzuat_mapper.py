"""
Mevzuat Mapper — Özelgelerden mevzuat referanslarını çıkarır ve haritalandırır.

Özelge verisindeki kanun_no, kanun_adi, ilgili_maddeler alanlarından
ve metin içindeki referanslardan mevzuat haritası oluşturur.

Çıktı: output/mevzuat_map.json
  {
    "kanunlar": { "213": { "ad": "VUK", "tam_ad": "...", "ozelge_sayisi": 500, ... } },
    "maddeler": { "213-mükerrer_257": { "kanun_no": "213", "madde": "mükerrer 257", ... } },
    "ozelge_ref": { "0": ["213-11", "213-mükerrer_257"], ... }
  }

Kullanım:
    python mevzuat_mapper.py           # haritayı oluştur
    python mevzuat_mapper.py --stats   # istatistikleri göster
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd
from dotenv import load_dotenv

load_dotenv(override=True)
sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
MAP_FILE = os.path.join(OUTPUT_DIR, "mevzuat_map.json")

KANUN_ALIASES = {
    "VUK": "213",
    "GVK": "193",
    "KVK": "5520",
    "KDV": "3065",
    "KDVK": "3065",
    "ÖTV": "4760",
    "ÖTVK": "4760",
    "DVK": "488",
    "HK": "492",
    "HARÇLAR": "492",
    "EVK": "1319",
    "MVK": "7338",
    "VİVK": "7338",
    "VERASET": "7338",
    "AATUHK": "6183",
    "AMME ALACAKLARI": "6183",
    "ÇVÖ": "ÇVÖA",
}

_SAYILI_RE = re.compile(
    r"(\d{1,5})\s*sayılı\s+(.{5,80}?)(?:Kanun|Kanunu|Kararname)",
    re.IGNORECASE,
)
_MADDE_RE = re.compile(
    r"(?:madde|md\.?)\s*((?:mükerrer\s+)?(\d{1,4})(?:\s*/\s*(\d{1,3}))?)",
    re.IGNORECASE,
)
_GECICI_MADDE_RE = re.compile(
    r"geçici\s+(?:madde|md\.?)\s*(\d{1,3})",
    re.IGNORECASE,
)


def _normalize_madde(raw: str) -> str:
    raw = raw.strip().lower()
    raw = re.sub(r"\s+", " ", raw)
    return raw


def extract_madde_refs(text: str) -> list[str]:
    refs = []
    for m in _MADDE_RE.finditer(text):
        refs.append(_normalize_madde(m.group(1)))
    for m in _GECICI_MADDE_RE.finditer(text):
        refs.append(f"geçici {m.group(1)}")
    return refs


def extract_kanun_refs(text: str) -> list[tuple[str, str]]:
    refs = []
    for m in _SAYILI_RE.finditer(text):
        no = m.group(1)
        ad = m.group(2).strip().rstrip(" -–—,;")
        refs.append((no, ad))
    return refs


def load_csv() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_tam_*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_*.csv")))
    if not files:
        sys.exit("HATA: output/ klasöründe CSV bulunamadı")
    return pd.read_csv(files[-1], encoding="utf-8-sig").fillna("")


def build_map(df: pd.DataFrame) -> dict:
    kanunlar: dict[str, dict] = {}
    maddeler: dict[str, dict] = defaultdict(lambda: {
        "kanun_no": "", "madde": "", "ozelge_idx": [],
    })
    ozelge_ref: dict[str, list[str]] = {}

    kanun_ozelge_count: dict[str, int] = Counter()

    for idx, row in df.iterrows():
        kanun_no = str(row.get("kanun_no", "") or "").strip()
        kanun_adi = str(row.get("kanun_adi", "") or "").strip()
        ilgili = str(row.get("ilgili_maddeler", "") or "").strip()
        metin = str(row.get("icerik_metin", "") or "")

        refs_for_doc = []

        if kanun_no and kanun_no != "nan":
            if kanun_no not in kanunlar:
                kanunlar[kanun_no] = {
                    "no": kanun_no,
                    "ad": kanun_adi if kanun_adi and kanun_adi != "nan" else "",
                    "ozelge_sayisi": 0,
                    "ornek_ozelgeler": [],
                }
            kanunlar[kanun_no]["ozelge_sayisi"] += 1
            if len(kanunlar[kanun_no]["ornek_ozelgeler"]) < 5:
                kanunlar[kanun_no]["ornek_ozelgeler"].append(int(idx))

            if ilgili and ilgili != "nan":
                for part in re.split(r"[,;/]", ilgili):
                    part = part.strip()
                    if part:
                        madde_key = f"{kanun_no}-{_normalize_madde(part)}"
                        maddeler[madde_key]["kanun_no"] = kanun_no
                        maddeler[madde_key]["madde"] = part.strip()
                        maddeler[madde_key]["ozelge_idx"].append(int(idx))
                        refs_for_doc.append(madde_key)

        text_kanun_refs = extract_kanun_refs(metin[:3000])
        for kno, kad in text_kanun_refs:
            if kno not in kanunlar:
                kanunlar[kno] = {
                    "no": kno,
                    "ad": kad,
                    "ozelge_sayisi": 0,
                    "ornek_ozelgeler": [],
                }

        text_madde_refs = extract_madde_refs(metin[:3000])
        for mref in text_madde_refs:
            if kanun_no and kanun_no != "nan":
                madde_key = f"{kanun_no}-{mref}"
                if madde_key not in [r for r in refs_for_doc]:
                    maddeler[madde_key]["kanun_no"] = kanun_no
                    maddeler[madde_key]["madde"] = mref
                    if int(idx) not in maddeler[madde_key]["ozelge_idx"]:
                        maddeler[madde_key]["ozelge_idx"].append(int(idx))
                    refs_for_doc.append(madde_key)

        if refs_for_doc:
            ozelge_ref[str(idx)] = refs_for_doc

    maddeler_clean = {}
    for k, v in maddeler.items():
        maddeler_clean[k] = {
            "kanun_no": v["kanun_no"],
            "madde": v["madde"],
            "ozelge_sayisi": len(v["ozelge_idx"]),
            "ozelge_idx": v["ozelge_idx"][:20],
        }

    return {
        "kanunlar": kanunlar,
        "maddeler": maddeler_clean,
        "ozelge_ref": ozelge_ref,
        "meta": {
            "toplam_ozelge": len(df),
            "haritalanan_ozelge": len(ozelge_ref),
            "kanun_sayisi": len(kanunlar),
            "madde_sayisi": len(maddeler_clean),
        },
    }


def save_map(data: dict) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Mevzuat haritası kaydedildi: {MAP_FILE}")


def print_stats(data: dict) -> None:
    meta = data["meta"]
    print(f"\n{'═'*50}")
    print(f"  Toplam özelge       : {meta['toplam_ozelge']:,}")
    print(f"  Haritalanan özelge  : {meta['haritalanan_ozelge']:,}")
    print(f"  Kanun sayısı        : {meta['kanun_sayisi']}")
    print(f"  Madde referansı     : {meta['madde_sayisi']}")
    print(f"{'═'*50}")

    print("\nEn çok referans edilen kanunlar:")
    sorted_k = sorted(
        data["kanunlar"].values(),
        key=lambda x: x["ozelge_sayisi"],
        reverse=True,
    )
    for k in sorted_k[:15]:
        print(f"  {k['no']:>6} | {k['ad'][:45]:<45} | {k['ozelge_sayisi']:>5} özelge")

    print("\nEn çok referans edilen maddeler:")
    sorted_m = sorted(
        data["maddeler"].values(),
        key=lambda x: x["ozelge_sayisi"],
        reverse=True,
    )
    for m in sorted_m[:15]:
        kanun_ad = data["kanunlar"].get(m["kanun_no"], {}).get("ad", "?")
        print(f"  {kanun_ad[:25]:<25} md.{m['madde']:<15} | {m['ozelge_sayisi']:>4} özelge")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stats", action="store_true", help="Sadece istatistikleri göster")
    args = p.parse_args()

    if args.stats and os.path.exists(MAP_FILE):
        with open(MAP_FILE, encoding="utf-8") as f:
            data = json.load(f)
        print_stats(data)
        return

    print("CSV yükleniyor…")
    df = load_csv()
    print(f"{len(df):,} özelge yüklendi.")

    print("Mevzuat haritası oluşturuluyor…")
    data = build_map(df)
    save_map(data)
    print_stats(data)


if __name__ == "__main__":
    main()
