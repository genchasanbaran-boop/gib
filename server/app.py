from __future__ import annotations

import re
from flask import Flask, abort, jsonify, render_template, request

from db import connect, init_db

app = Flask(__name__, template_folder="templates", static_folder="static")

PAGE_SIZE = 20


def _fts_query(text: str) -> str:
    """Convert free-form Turkish input into a safe FTS5 MATCH expression."""
    tokens = re.findall(r"[\wçğıöşüÇĞİÖŞÜ]+", text, flags=re.UNICODE)
    if not tokens:
        return ""
    return " AND ".join(f'"{t.lower()}"*' for t in tokens)


def _parse_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _search(args) -> tuple[list[dict], int]:
    q          = (args.get("q") or "").strip()
    esas_yil   = _parse_int(args.get("esas_yil"))
    esas_no    = _parse_int(args.get("esas_no"))
    karar_yil  = _parse_int(args.get("karar_yil"))
    karar_no   = _parse_int(args.get("karar_no"))
    tarih_baslangic = (args.get("tarih_baslangic") or "").strip()
    tarih_bitis     = (args.get("tarih_bitis") or "").strip()
    mevzuat    = (args.get("mevzuat") or "").strip()
    sort       = (args.get("sort") or "tarih_desc").strip()
    page       = max(1, _parse_int(args.get("page")) or 1)

    where = ["d.daire = 'Vergi Dava Daireleri Kurulu'"]
    params: list = []
    join = ""
    select_extra = ""

    fts_expr = _fts_query(q) if q else ""
    if fts_expr:
        join = "JOIN decisions_fts f ON f.rowid = d.id"
        where.append("decisions_fts MATCH ?")
        params.append(fts_expr)
        select_extra = ", bm25(decisions_fts) AS rank"

    if esas_yil is not None:
        where.append("d.esas_yil = ?"); params.append(esas_yil)
    if esas_no is not None:
        where.append("d.esas_no = ?"); params.append(esas_no)
    if karar_yil is not None:
        where.append("d.karar_yil = ?"); params.append(karar_yil)
    if karar_no is not None:
        where.append("d.karar_no = ?"); params.append(karar_no)
    if tarih_baslangic:
        where.append("d.karar_tarihi >= ?"); params.append(tarih_baslangic)
    if tarih_bitis:
        where.append("d.karar_tarihi <= ?"); params.append(tarih_bitis)
    if mevzuat:
        where.append("d.mevzuat LIKE ?"); params.append(f"%{mevzuat}%")

    order_map = {
        "tarih_desc": "d.karar_tarihi DESC",
        "tarih_asc":  "d.karar_tarihi ASC",
        "esas_desc":  "d.esas_yil DESC, d.esas_no DESC",
        "esas_asc":   "d.esas_yil ASC, d.esas_no ASC",
        "karar_desc": "d.karar_yil DESC, d.karar_no DESC",
        "karar_asc":  "d.karar_yil ASC, d.karar_no ASC",
        "ilgi":       "rank ASC" if fts_expr else "d.karar_tarihi DESC",
    }
    order_by = order_map.get(sort, order_map["tarih_desc"])

    where_sql = " AND ".join(where)
    base = f"FROM decisions d {join} WHERE {where_sql}"

    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
        offset = (page - 1) * PAGE_SIZE
        sql = (
            f"SELECT d.id, d.daire, d.esas_yil, d.esas_no, d.karar_yil, "
            f"d.karar_no, d.karar_tarihi, d.konu, d.ozet, d.mevzuat"
            f"{select_extra} {base} ORDER BY {order_by} LIMIT ? OFFSET ?"
        )
        rows = conn.execute(sql, [*params, PAGE_SIZE, offset]).fetchall()
        return [dict(r) for r in rows], total


@app.route("/")
def index():
    rows, total = _search(request.args)
    page = max(1, _parse_int(request.args.get("page")) or 1)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    return render_template(
        "index.html",
        rows=rows,
        total=total,
        page=page,
        pages=pages,
        page_size=PAGE_SIZE,
        params=request.args,
    )


@app.route("/karar/<int:decision_id>")
def detail(decision_id: int):
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM decisions WHERE id = ?", (decision_id,)
        ).fetchone()
    if row is None:
        abort(404)
    return render_template("decision.html", d=dict(row))


@app.route("/api/search")
def api_search():
    rows, total = _search(request.args)
    return jsonify({"total": total, "results": rows})


@app.route("/api/stats")
def api_stats():
    with connect() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM decisions WHERE daire='Vergi Dava Daireleri Kurulu'"
        ).fetchone()[0]
        years = conn.execute(
            "SELECT karar_yil, COUNT(*) c FROM decisions "
            "WHERE daire='Vergi Dava Daireleri Kurulu' AND karar_yil IS NOT NULL "
            "GROUP BY karar_yil ORDER BY karar_yil DESC"
        ).fetchall()
    return jsonify({
        "total": total,
        "by_year": [{"yil": y["karar_yil"], "adet": y["c"]} for y in years],
    })


@app.template_filter("tr_date")
def tr_date(value: str | None) -> str:
    if not value:
        return "—"
    parts = value.split("-")
    if len(parts) == 3:
        return f"{parts[2]}.{parts[1]}.{parts[0]}"
    return value


if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=int(__import__("os").environ.get("PORT", "5000")), debug=True)
