import pandas as pd

from src import config
from src.models import data


def test_split_dates_are_in_order():
    assert config.REFERENCE_END < config.TRAIN_END < config.VALID_END


def test_expected_row_counts_cover_every_table():
    assert set(config.EXPECTED_ROWS) == set(config.TABLE_NAMES)


def test_feature_lists_do_not_overlap_and_exclude_the_target():
    assert not set(data.NUMERIC) & set(data.CATEGORICAL)
    assert data.TARGET not in data.FEATURES


def test_prepare_turns_text_columns_into_categories():
    frame = pd.DataFrame({c: ["a", "b"] for c in data.CATEGORICAL})
    prepared = data.prepare(frame)
    assert all(str(prepared[c].dtype) == "category" for c in data.CATEGORICAL)


def test_split_ignores_the_reference_period():
    frame = pd.DataFrame({"split": ["reference", "train", "valid", "test", "train"]})
    parts = data.split(frame)
    assert set(parts) == {"train", "valid", "test"}
    assert [len(parts[k]) for k in ("train", "valid", "test")] == [2, 1, 1]
