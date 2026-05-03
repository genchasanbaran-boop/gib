"""Veritabanı şemasını ilk defa oluşturur (idempotent)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from db import DB_PATH, init_db  # noqa: E402

if __name__ == "__main__":
    init_db()
    print(f"[ok] Veritabanı hazır: {DB_PATH}")
