"""
GİB Özelge → Obsidian Vault Aktarıcı

Vault yapısı:
  vault/
  └── GİB Özelgeler/
      ├── _Kanun Hubs/
      │   ├── Gelir Vergisi Kanunu.md   ← hub: tüm özelge linkleri
      │   └── KDV Kanunu.md
      └── Gelir Vergisi Kanunu/
          ├── E-12345678-120-001.md     ← özelge notu
          └── ...

Her özelge notu:
  - YAML frontmatter (tarih, kanun, maddeler, url, tags)
  - [[Kanun Hub]] wikilink'i
  - Talep / Mevzuat / Sonuç bölümleri (varsa)
  - AI özet (cache'deyse)
  - Tam metin

Kullanım (CLI):
  python obsidian_export.py --vault "C:/Obsidian/GİB" --kanun "Gelir Vergisi Kanunu"
  python obsidian_export.py --vault "C:/Obsidian/GİB" --all
  python obsidian_export.py --vault "C:/Obsidian/GİB" --list
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")


# ── Yardımcılar ───────────────────────────────────────────────────────────────

def _safe(name: str) -> str:
    """Obsidian dosya/klasör adı için geçersiz karakterleri temizler."""
    cleaned = re.sub(r'[\\/:*?"<>|#^[\]]', "_", str(name))
    return cleaned.strip(". ") or "unnamed"


def _load_df() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_tam_*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "ozelgeler_*.csv")))
    if not files:
        sys.exit("CSV bulunamadı. Önce python scraper.py çalıştırın.")
    df = pd.read_csv(files[-1], encoding="utf-8-sig").fillna("")
    print(f"Veri: {files[-1]}  ({len(df):,} özelge)")
    return df


def _load_ai_cache() -> dict:
    f = os.path.join(OUTPUT_DIR, "ai_summaries.json")
    if os.path.exists(f):
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _get_full_text(row: pd.Series) -> str:
    """TXT dosyasından tam metni okur; bulamazsa CSV içeriğini döner."""
    name = str(row.get("ozelge_no", "")).strip()
    if not name or name == "nan":
        name = str(int(row["id"]))
    fname = _safe(name)
    dirs  = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*_txt")))
    if dirs:
        path = os.path.join(dirs[-1], fname + ".txt")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                content = fh.read()
            lines = content.split("\n")
            for i, ln in enumerate(lines):
                if "─" in ln:
                    return "\n".join(lines[i + 2:]).strip()
            return content.strip()
    return str(row.get("icerik_metin", ""))


_MEVZUAT_RE = re.compile(r"\d+\s*sayılı", re.IGNORECASE)
_SECTION_HDR_RE = re.compile(
    r"KANUNU?\s+YÖNÜNDEN|VERGİ\w*\s+KANUNU|USUL\s+KANUNU|ÇİFTE\s+VERGİLENDİRME",
    re.IGNORECASE,
)
_SONUC_STARTERS = (
    "buna göre", "bu hüküm", "yukarıda yer alan", "bu açıklamalar",
    "sonuç olarak", "bu itibarla", "yukarıda yapılan",
)

def _parse_sections(text: str) -> dict:
    """Metni Talep / Mevzuat / Sonuç bölümlerine ayırır."""
    empty = {"talep": "", "mevzuat": "", "sonuc": "", "diger": ""}
    if not text:
        return empty
    lines = [ln.rstrip() for ln in text.split("\n")]
    talep_start = mevzuat_start = sonuc_start = None

    for i, ln in enumerate(lines):
        low = ln.lower().strip()
        if talep_start is None and (
            "ilgide kayıtlı" in low or "özelge talep formu" in low
            or low.startswith("ilgi:") or ("tarafımıza" in low and "başvuru" in low)
        ):
            talep_start = i
            continue
        if talep_start is not None and mevzuat_start is None and i > talep_start:
            if _MEVZUAT_RE.search(low) or _SECTION_HDR_RE.search(ln):
                mevzuat_start = i
        if mevzuat_start is not None and i > mevzuat_start:
            if any(low.startswith(p) for p in _SONUC_STARTERS):
                sonuc_start = i

    s = dict(empty)
    if talep_start is None:
        s["diger"] = text.strip()
        return s
    if mevzuat_start is None:
        if sonuc_start and sonuc_start > talep_start:
            s["talep"] = "\n".join(lines[talep_start:sonuc_start]).strip()
            s["sonuc"] = "\n".join(lines[sonuc_start:]).strip()
        else:
            s["talep"] = "\n".join(lines[talep_start:]).strip()
        return s
    s["talep"]   = "\n".join(lines[talep_start:mevzuat_start]).strip()
    if sonuc_start and sonuc_start > mevzuat_start:
        s["mevzuat"] = "\n".join(lines[mevzuat_start:sonuc_start]).strip()
        s["sonuc"]   = "\n".join(lines[sonuc_start:]).strip()
    else:
        s["mevzuat"] = "\n".join(lines[mevzuat_start:]).strip()
    return s


# ── Not Üreticiler ────────────────────────────────────────────────────────────

def _ozelge_note(row: pd.Series, hub_fname: str, ai_cache: dict) -> str:
    """Tek özelge için Obsidian Markdown notu üretir."""
    oid      = str(int(row["id"]))
    no       = str(row.get("ozelge_no",       "") or "")
    tarih    = str(row.get("tarih",           "") or "")[:10]
    baslik   = str(row.get("baslik",          "") or "")
    konu     = str(row.get("konu",            "") or "")
    kanun_ad = str(row.get("kanun_adi",       "") or "")
    kanun_no = str(row.get("kanun_no",        "") or "")
    maddeler = str(row.get("ilgili_maddeler", "") or "")
    url      = str(row.get("url",             "") or "")

    # Etiketler ve Maddeleri listeye çevir
    tags = ["gib-ozelge"]
    if kanun_ad:
        clean_tag = re.sub(r"[^\w\s]", "", kanun_ad.lower())
        clean_tag = re.sub(r"\s+", "-", clean_tag).strip("-")
        tags.append(clean_tag[:30])
    if tarih:
        tags.append(f"yil-{tarih[:4]}")

    maddeler_list = []
    if maddeler and maddeler != "nan":
        maddeler_list = [f'"{m.strip()}"' for m in re.split(r"[,;]", maddeler) if m.strip()]

    frontmatter = (
        "---\n"
        f'aliases: ["{no}"]\n'
        f'ozelge_no: "{no}"\n'
        f"tarih: {tarih}\n"
        f'kanun: "{kanun_ad}"\n'
        f'kanun_no: "{kanun_no}"\n'
        f'maddeler: [{", ".join(maddeler_list)}]\n'
        f'url: "{url}"\n'
        "tags:\n"
        + "\n".join(f"  - {t}" for t in tags) + "\n"
        "---\n"
    )

    # Hub wikilink'i
    hub_link = f"[[{hub_fname}]]" if hub_fname else ""

    # AI özet - Obsidian Callout formatında
    ai = ai_cache.get(oid, {})
    ai_block = ""
    if ai.get("ozet_olay") or ai.get("ozet_gib"):
        ai_block = (
            "\n> [!info] ✨ Yapay Zeka Özeti\n"
            f"> **Olayın Özeti:** {ai.get('ozet_olay', '')}\n>\n"
            f"> **GİB Temel Görüşü:** {ai.get('ozet_gib', '')}\n>\n"
            f"> **Dayanak Maddeler:** {ai.get('ozet_dayanak', '')}\n\n"
            "---\n"
        )

    # Konu - Obsidian Callout formatında
    konu_block = f"\n> [!quote] Konu\n> {konu}\n" if konu and konu != "nan" else ""

    # Tam metin → bölümlere ayır
    full_text = _get_full_text(row)
    sections  = _parse_sections(full_text)
    metin_block = ""
    if sections["talep"] or sections["mevzuat"] or sections["sonuc"]:
        metin_block = "\n## 📄 Özelge Metni\n\n"
        if sections["talep"]:
            metin_block += f"### 📨 Talep / Olay\n\n{sections['talep']}\n\n"
        if sections["mevzuat"]:
            metin_block += f"### 📚 Mevzuat ve Değerlendirme\n\n{sections['mevzuat']}\n\n"
        if sections["sonuc"]:
            metin_block += f"### ✅ Sonuç\n\n{sections['sonuc']}\n\n"
    elif sections["diger"]:
        metin_block = f"\n## 📄 Özelge Metni\n\n{sections['diger']}\n\n"
    elif full_text:
        metin_block = f"\n## 📄 Özelge Metni\n\n{full_text}\n\n"

    # Meta veriler callout
    meta_callout = (
        "> [!meta] Hukuki Künye\n"
        f"> - 📅 **Tarih:** {tarih}\n"
        f"> - 🔢 **Özelge No:** {no}\n"
        f"> - 📚 **Kanun:** {kanun_ad} ({kanun_no})\n"
        f"> - 📌 **İlgili Maddeler:** {maddeler}\n"
    )
    if url and url != "nan":
        meta_callout += f"> - 🔗 **Kaynak:** [GİB Portali]({url})\n"

    return (
        f"{frontmatter}\n"
        f"# {baslik or no}\n\n"
        f"{hub_link}\n\n"
        f"{meta_callout}\n"
        f"{konu_block}"
        f"{ai_block}"
        f"{metin_block}"
    )


def _hub_note(kanun_adi: str, rows: pd.DataFrame, ai_cache: dict,
              notes_dir_name: str) -> str:
    """Kanun hub notu üretir — tüm özelgelere [[wikilink]]."""
    total = len(rows)

    # Yıllık dağılım
    yil_sayim = rows["tarih"].str[:4].replace("", pd.NA).dropna().value_counts().sort_index()
    yil_ozet  = "  ".join(f"`{y}: {c}`" for y, c in yil_sayim.items())

    # Madde referansları (en çok geçenler)
    madde_sayim: dict[str, int] = {}
    for mad_str in rows["ilgili_maddeler"].dropna():
        for m in str(mad_str).split(","):
            m = m.strip()
            if m:
                madde_sayim[m] = madde_sayim.get(m, 0) + 1
    top_maddeler = sorted(madde_sayim, key=madde_sayim.get, reverse=True)[:15]  # type: ignore
    madde_block  = (
        "\n### En Sık Atıfta Bulunulan Maddeler\n\n"
        + "\n".join(f"- `{m}` ({madde_sayim[m]})" for m in top_maddeler)
        + "\n"
    ) if top_maddeler else ""

    # Özelge listesi (tarih azalan)
    link_lines = []
    for _, r in rows.sort_values("tarih", ascending=False).iterrows():
        no    = str(r.get("ozelge_no", "") or "")
        tarih = str(r.get("tarih",     "") or "")[:10]
        bas   = str(r.get("baslik",    "") or "")
        oid   = str(int(r["id"]))
        ai    = ai_cache.get(oid, {})
        ozet  = (ai.get("ozet_olay") or str(r.get("konu", "")) or "")[:100]
        fname = _safe(no or bas)
        link_lines.append(f"- [[{notes_dir_name}/{fname}|{no or bas[:60]}]] ({tarih}) — {ozet}")

    return (
        "---\n"
        f'type: kanun-hub\n'
        f'kanun: "{kanun_adi}"\n'
        f'ozelge_sayisi: {total}\n'
        f'tags: [kanun-hub, gib-ozelge]\n'
        "---\n\n"
        f"# 📚 {kanun_adi}\n\n"
        f"**Toplam Özelge:** {total}  \n"
        f"**Yıllık Dağılım:** {yil_ozet}\n"
        f"{madde_block}\n"
        "---\n\n"
        "## Özelgeler\n\n"
        + "\n".join(link_lines)
        + "\n"
    )


# ── Dışa Aktarma ─────────────────────────────────────────────────────────────

def export_kanun(vault_path: str, kanun_adi: str,
                 df: pd.DataFrame, ai_cache: dict,
                 verbose: bool = True) -> tuple[int, int]:
    """
    Belirtilen kanuna ait tüm özelgeleri vault'a yazar.
    Returns: (başarılı_sayısı, hatalı_sayısı)
    """
    vault      = Path(vault_path)
    hub_dir    = vault / "GİB Özelgeler" / "_Kanun Hubs"
    notes_dir  = vault / "GİB Özelgeler" / _safe(kanun_adi)
    hub_dir.mkdir(parents=True, exist_ok=True)
    notes_dir.mkdir(parents=True, exist_ok=True)

    mask = df["kanun_adi"].str.strip() == kanun_adi.strip()
    rows = df[mask]
    if rows.empty:
        print(f"  '{kanun_adi}' kanununa ait özelge bulunamadı.")
        return 0, 0

    hub_fname  = _safe(kanun_adi)
    notes_name = _safe(kanun_adi)   # hub'dan özelgelere tam path wikilink için

    # Hub notu
    hub_path = hub_dir / f"{hub_fname}.md"
    hub_path.write_text(
        _hub_note(kanun_adi, rows, ai_cache, notes_name), encoding="utf-8"
    )
    if verbose:
        print(f"✓ Hub → {hub_path.name}  ({len(rows)} özelge bağlantısı)")

    # Özelge notları
    ok = err = 0
    for i, (_, row) in enumerate(rows.iterrows(), 1):
        try:
            no    = str(row.get("ozelge_no", "") or "")
            bas   = str(row.get("baslik",    "") or "")
            fname = _safe(no or bas or str(int(row["id"])))
            note  = _ozelge_note(row, hub_fname, ai_cache)
            (notes_dir / f"{fname}.md").write_text(note, encoding="utf-8")
            ok += 1
            if verbose and i % 200 == 0:
                print(f"  {i}/{len(rows)} yazıldı…")
        except Exception as exc:
            print(f"  [HATA] {row.get('ozelge_no', 'id=' + str(row.get('id')))}: {exc}")
            err += 1

    if verbose:
        print(f"✅ '{kanun_adi}' tamamlandı → {ok} not, {err} hata\n")
    return ok, err


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="GİB özelgelerini Obsidian vault'una aktarır"
    )
    p.add_argument("--vault",  required=True,
                   help="Obsidian vault klasörü tam yolu")
    p.add_argument("--kanun",  default=None,
                   help="Aktarılacak kanun adı (tam eşleşme)")
    p.add_argument("--all",    action="store_true",
                   help="Tüm kanunları aktar")
    p.add_argument("--list",   action="store_true",
                   help="Mevcut kanunları ve özelge sayılarını listele")
    args = p.parse_args()

    df       = _load_df()
    ai_cache = _load_ai_cache()

    kanunlar = (
        df["kanun_adi"]
        .dropna()
        .loc[lambda s: s.str.strip().ne("") & (s != "nan")]
        .value_counts()
    )

    if args.list:
        print(f"\n{'Özelge':>7}  Kanun")
        print("-" * 55)
        for kanun, cnt in kanunlar.items():
            print(f"{cnt:>7}  {kanun}")
        print(f"\nToplam {len(kanunlar)} farklı kanun, {kanunlar.sum():,} özelge")
        return

    if args.all:
        total_ok = total_err = 0
        for kanun in kanunlar.index:
            ok, err = export_kanun(args.vault, kanun, df, ai_cache)
            total_ok += ok
            total_err += err
        print(f"\n🏁 Tümü tamamlandı: {total_ok} not, {total_err} hata")
    elif args.kanun:
        export_kanun(args.vault, args.kanun, df, ai_cache)
    else:
        print("--kanun <ad> veya --all belirtin. --list ile kanunları görebilirsiniz.")
        sys.exit(1)


if __name__ == "__main__":
    main()
