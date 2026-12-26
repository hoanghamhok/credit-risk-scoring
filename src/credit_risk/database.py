"""Tải dữ liệu, nạp vào SQLite và chạy các file .sql."""
import hashlib
import re
import sqlite3
import urllib.request

import pandas as pd

from .config import CONFIG, DATABASE, RAW_CSV, SQL_DIR


def download_raw() -> None:
    """Tải file CSV gốc nếu chưa có, rồi kiểm tra mã băm để chắc chắn đúng dữ liệu."""
    if not RAW_CSV.exists():
        print(f"Đang tải {CONFIG['data']['url']}")
        urllib.request.urlretrieve(CONFIG["data"]["url"], RAW_CSV)
    digest = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    if digest != CONFIG["data"]["sha256"]:
        raise ValueError(f"{RAW_CSV.name} không đúng mã băm mong đợi, hãy xoá file và tải lại")


def connect() -> sqlite3.Connection:
    return sqlite3.connect(DATABASE)


def run_script(con: sqlite3.Connection, filename: str) -> None:
    con.executescript((SQL_DIR / filename).read_text(encoding="utf-8"))
    con.commit()


def named_queries(filename: str) -> dict[str, str]:
    """Tách file .sql thành các truy vấn theo dòng đánh dấu '-- name: ...'."""
    text = (SQL_DIR / filename).read_text(encoding="utf-8")
    parts = re.split(r"^-- name: *(\w+) *$", text, flags=re.MULTILINE)
    return dict(zip(parts[1::2], (sql.strip() for sql in parts[2::2])))


def run_named_queries(con: sqlite3.Connection, filename: str) -> dict[str, pd.DataFrame]:
    return {name: pd.read_sql_query(sql, con) for name, sql in named_queries(filename).items()}


def build_database() -> None:
    """CSV -> bảng tạm -> 6 bảng quan hệ -> bảng dữ liệu mô hình."""
    raw = pd.read_csv(RAW_CSV, low_memory=False)
    raw.columns = [
        re.sub(r" \((\w+)\)", lambda m: {"numeric": "_num", "Alpha": "_alpha", "percentage": "_pct"}[m[1]], col)
        for col in raw.columns
    ]
    params = pd.DataFrame([{**CONFIG["target"], "oot_start": CONFIG["split"]["oot_start"]}])

    con = connect()
    try:
        raw.to_sql("stg_prosper", con, if_exists="replace", index=False)
        params.to_sql("params", con, if_exists="replace", index=False)
        for script in ("01_schema.sql", "02_load.sql", "03_modeling_dataset.sql"):
            run_script(con, script)
    finally:
        con.close()
