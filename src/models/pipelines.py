from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED
from src.models.data import CATEGORICAL, NUMERIC


def prior_baseline():
    return DummyClassifier(strategy="prior")


def logistic():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    prep = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=300))])


def boosted(params=None):
    return HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        max_iter=150,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
        **(params or {}),
    )
