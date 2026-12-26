"""Đọc config.yaml và khai báo đường dẫn dùng chung."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
SEED = CONFIG["seed"]

RAW_CSV = ROOT / "data" / "raw" / "prosperLoanData.csv"
DATABASE = ROOT / "data" / "processed" / "credit.db"
DATASET = ROOT / "data" / "processed" / "dataset.parquet"

SQL_DIR = ROOT / "sql"
MODEL_DIR = ROOT / "models"
TABLE_DIR = ROOT / "reports" / "tables"
FIGURE_DIR = ROOT / "reports" / "figures"

for folder in (DATABASE.parent, RAW_CSV.parent, MODEL_DIR, TABLE_DIR, FIGURE_DIR):
    folder.mkdir(parents=True, exist_ok=True)
