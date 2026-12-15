import pytest


def test_probability_is_between_zero_and_one(predictor):
    p = predictor.predict(50.0, "Books")
    assert 0 < p["probability"] < 1
    assert p["model"] == "Boosting: price + category"
    assert p["in_training_price_range"] is True


def test_lower_price_gives_higher_probability(predictor):
    assert predictor.probability(20.0, "Toys") > predictor.probability(450.0, "Toys")


def test_unknown_category_is_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict(50.0, "Cars")


def test_non_positive_price_is_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict(0, "Books")


def test_price_outside_training_range_is_flagged(predictor):
    assert predictor.predict(5000.0, "Books")["in_training_price_range"] is False


def test_what_if_is_neutral_at_zero_and_falls_as_price_rises(predictor):
    rows = predictor.what_if(100.0, "Books", [-80, -20, 0, 300])
    assert rows[2]["relative_to_current"] == pytest.approx(1.0)
    assert rows[0]["probability"] > rows[3]["probability"]
    assert rows[1]["price_usd"] == pytest.approx(80.0)


def test_what_if_rejects_a_change_that_makes_the_price_negative(predictor):
    with pytest.raises(ValueError):
        predictor.what_if(100.0, "Books", [-100])


def test_info_exposes_the_model_card(predictor):
    info = predictor.info()
    assert info["features"] == ["price_usd", "category"]
    assert "Books" in info["categories"]["category"]
