from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
MODELS_DIR = ROOT / "models"

TABLE_NAMES = [
    "customers",
    "products",
    "sessions",
    "events",
    "orders",
    "order_items",
    "reviews",
]


EXPECTED_ROWS = {
    "customers": 20_000,
    "products": 1_197,
    "sessions": 120_000,
    "events": 760_958,
    "orders": 33_580,
    "order_items": 59_163,
    "reviews": 10_780,
}


REFERENCE_END = "2022-01-01"
TRAIN_END = "2024-01-01"
VALID_END = "2025-01-01"


RANDOM_SEED = 42
