import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR

DEFAULT_CHANGES = (-30, -20, -10, 0, 10, 20, 30)


class Predictor:
    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        self.card = json.loads((models_dir / "model_card.json").read_text())
        self.model = joblib.load(models_dir / "view_to_cart_model.joblib")
        self.features = self.card["features"]
        self.categories = self.card["categories"]["category"]
        self.price_min, self.price_max = self.card["price_range_usd"]

    def check(self, price_usd, category):
        if category not in self.categories:
            raise ValueError(f"unknown category {category!r}; choose one of {self.categories}")
        if not price_usd > 0:
            raise ValueError("price_usd must be greater than 0")


    def frame(self, prices, category):
        data = pd.DataFrame({
            "price_usd": [float(p) for p in prices],
            "category": pd.Categorical([category] * len(prices), categories=self.categories),
        })
        return data[self.features]

    def probability(self, price_usd, category):
        self.check(price_usd, category)
        return float(self.model.predict_proba(self.frame([price_usd], category))[:, 1][0])

    def predict(self, price_usd, category):
        return {
            "probability": round(self.probability(price_usd, category), 4),
            "price_usd": float(price_usd),
            "category": category,
            "in_training_price_range": bool(self.price_min <= price_usd <= self.price_max),
            "model": self.card["selected_model"],
        }


    def what_if(self, price_usd, category, changes_pct=DEFAULT_CHANGES):
        self.check(price_usd, category)
        prices = [price_usd * (1 + c / 100) for c in changes_pct]
        if any(p <= 0 for p in prices):
            raise ValueError("a price change would make the price zero or negative")
        probs = self.model.predict_proba(self.frame(prices, category))[:, 1]
        current = float(self.model.predict_proba(self.frame([price_usd], category))[:, 1][0])
        return [
            {
                "price_change_pct": float(c),
                "price_usd": round(float(p), 2),
                "probability": round(float(q), 4),
                "relative_to_current": round(float(q) / current, 4),
                "in_training_price_range": bool(self.price_min <= p <= self.price_max),
            }
            for c, p, q in zip(changes_pct, prices, probs)
        ]

    def info(self):
        keys = ("task", "selected_model", "estimator", "features", "categories",
                "price_range_usd", "train_period", "validation_period", "test_period",
                "test_metrics")
        return {k: self.card[k] for k in keys}
