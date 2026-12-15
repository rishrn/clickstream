import numpy as np
import pandas as pd
import pytest

from src.models import evaluate


def test_score_is_perfect_when_ranking_is_perfect():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    result = evaluate.score(y, p)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["pr_auc"] == pytest.approx(1.0)
    assert 0 < result["brier"] < 0.1


def test_score_is_chance_for_a_constant_prediction():
    y = np.array([0, 1] * 50)
    p = np.full(100, 0.5)
    assert evaluate.score(y, p)["roc_auc"] == pytest.approx(0.5)


def test_lift_table_has_ten_equal_deciles_and_ordered_rates():
    rng = np.random.default_rng(1)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    table = evaluate.lift_table(y, p)
    assert len(table) == 10
    assert table["views"].sum() == 1000
    assert table["cart_rate"].iloc[0] > table["cart_rate"].iloc[-1]
    assert (table["lift"] * y.mean()).round(6).equals(table["cart_rate"].round(6))


def test_calibration_table_tracks_a_calibrated_model():
    rng = np.random.default_rng(2)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    table = evaluate.calibration_table(y, p)
    gap = (table["mean_predicted"] - table["observed_rate"]).abs().max()
    assert gap < 0.05
