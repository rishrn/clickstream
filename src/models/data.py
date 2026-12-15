import pandas as pd

from src.config import GOLD_DIR

NUMERIC = [
    "price_usd", "margin_pct", "product_hist_views", "product_hist_rate",
    "position_in_session", "prior_views", "prior_cart_adds", "prior_views_same_product",
    "secs_since_prev_event", "secs_since_session_start", "hour", "day_of_week",
    "age", "marketing_opt_in",
]
CATEGORICAL = ["category", "device", "source", "session_country"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "label"
SPLITS = ("train", "valid", "test")


def load(path=None):
    path = path or (GOLD_DIR / "view_features")
    df = pd.read_parquet(path)
    return prepare(df)


def prepare(df):
    df = df.copy()
    for col in CATEGORICAL:
        df[col] = df[col].astype("category")
    return df


def split(df):
    return {name: df[df["split"] == name].reset_index(drop=True) for name in SPLITS}
