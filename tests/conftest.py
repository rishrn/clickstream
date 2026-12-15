import numpy as np
import pandas as pd
import pytest

from src.app.predictor import Predictor
from src.models import pipelines, train

CATEGORIES = ["Beauty", "Books", "Electronics", "Toys"]


def make_views(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    category = pd.Categorical(rng.choice(CATEGORIES, n), categories=CATEGORIES)
    price = np.round(rng.uniform(5, 500, n), 2)
    chance = 0.55 - 0.0009 * price
    label = (rng.random(n) < chance).astype(int)
    return pd.DataFrame({"price_usd": price, "category": category, "label": label})


@pytest.fixture(scope="session")
def views():
    return make_views()


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory, views):
    path = tmp_path_factory.mktemp("models")
    params = {"learning_rate": 0.1, "max_leaf_nodes": 15}
    model = pipelines.boosted(params).fit(views[["price_usd", "category"]], views["label"])
    metrics = pd.DataFrame([{
        "model": "Boosting: price + category", "split": "test",
        "roc_auc": 0.6, "pr_auc": 0.3, "log_loss": 0.56, "brier": 0.19,
    }])
    train.save_model(model, "Boosting: price + category", ["price_usd", "category"],
                     views, metrics, params, path)
    return path


@pytest.fixture(scope="session")
def predictor(models_dir):
    return Predictor(models_dir)
