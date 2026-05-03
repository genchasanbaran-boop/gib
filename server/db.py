import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.environ.get(
    "VDDK_DB_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "decisions.db"),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    daire         TEXT    NOT NULL DEFAULT 'Vergi Dava Daireleri Kurulu',
    esas_yil      INTEGER,
    esas_no       INTEGER,
    karar_yil     INTEGER,
    karar_no      INTEGER,
    karar_tarihi  TEXT,
    konu          TEXT,
    ozet          TEXT,
    metin         TEXT,
    mevzuat       TEXT,
    kaynak_url    TEXT,
    eklenme_tarihi TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(daire, esas_yil, esas_no, karar_yil, karar_no)
);

CREATE VIRTUAL TABLE IF NOT EXISTS decisions_fts USING fts5(
    konu, ozet, metin, mevzuat,
    content='decisions',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS decisions_ai AFTER INSERT ON decisions BEGIN
    INSERT INTO decisions_fts(rowid, konu, ozet, metin, mevzuat)
    VALUES (new.id, new.konu, new.ozet, new.metin, new.mevzuat);
END;

CREATE TRIGGER IF NOT EXISTS decisions_ad AFTER DELETE ON decisions BEGIN
    INSERT INTO decisions_fts(decisions_fts, rowid, konu, ozet, metin, mevzuat)
    VALUES('delete', old.id, old.konu, old.ozet, old.metin, old.mevzuat);
END;

CREATE TRIGGER IF NOT EXISTS decisions_au AFTER UPDATE ON decisions BEGIN
    INSERT INTO decisions_fts(decisions_fts, rowid, konu, ozet, metin, mevzuat)
    VALUES('delete', old.id, old.konu, old.ozet, old.metin, old.mevzuat);
    INSERT INTO decisions_fts(rowid, konu, ozet, metin, mevzuat)
    VALUES (new.id, new.konu, new.ozet, new.metin, new.mevzuat);
END;

CREATE INDEX IF NOT EXISTS idx_karar_tarihi ON decisions(karar_tarihi);
CREATE INDEX IF NOT EXISTS idx_esas         ON decisions(esas_yil, esas_no);
CREATE INDEX IF NOT EXISTS idx_karar        ON decisions(karar_yil, karar_no);
"""


def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with connect() as conn:
        conn.executescript(SCHEMA)
        conn.commit()


@contextmanager
def cursor():
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_decision(row: dict) -> int:
    keys = ("daire", "esas_yil", "esas_no", "karar_yil", "karar_no",
            "karar_tarihi", "konu", "ozet", "metin", "mevzuat", "kaynak_url")
    values = [row.get(k) for k in keys]
    placeholders = ",".join("?" for _ in keys)
    columns = ",".join(keys)
    update_clause = ",".join(f"{k}=excluded.{k}" for k in keys if k != "daire")
    sql = (
        f"INSERT INTO decisions ({columns}) VALUES ({placeholders}) "
        f"ON CONFLICT(daire, esas_yil, esas_no, karar_yil, karar_no) "
        f"DO UPDATE SET {update_clause} "
        f"RETURNING id"
    )
    with cursor() as conn:
        cur = conn.execute(sql, values)
        return cur.fetchone()[0]
