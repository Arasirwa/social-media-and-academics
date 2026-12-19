import pandas as pd

from social_media_academics import config, data


def test_standardise_columns():
    df = pd.DataFrame(columns=[" Student_ID", "Avg Daily-Usage Hours"])
    assert list(data.standardise_columns(df).columns) == ["student_id", "avg_daily_usage_hours"]


def test_raw_data_is_valid(raw):
    assert data.validate(raw) == []
    assert raw.shape == (705, 13)


def test_validate_catches_out_of_range_and_bad_target(raw):
    bad = raw.copy()
    bad.loc[0, "avg_daily_usage_hours"] = 30
    bad.loc[1, config.TARGET_RAW] = "Maybe"
    problems = data.validate(bad)
    assert any("avg_daily_usage_hours" in p for p in problems)
    assert any("unexpected target" in p for p in problems)


def test_validate_reports_missing_columns(raw):
    assert "missing columns" in data.validate(raw.drop(columns=["age"]))[0]


def test_clean_removes_duplicate_response_ignoring_id(raw):
    cleaned = data.clean(raw)
    assert len(cleaned) == len(raw) - 1
    assert not cleaned.drop(columns=config.ID_COL).duplicated().any()


def test_clean_encodes_target(raw):
    cleaned = data.clean(raw)
    expected = (cleaned[config.TARGET_RAW] == "Yes").astype(int)
    assert cleaned[config.TARGET].equals(expected)


def test_iqr_outliers_flags_only_usage(raw):
    summary = data.iqr_outlier_summary(raw, config.NUMERIC_COLS)
    assert summary.loc["avg_daily_usage_hours", "n_outliers"] == 3
    assert summary.drop(index="avg_daily_usage_hours")["n_outliers"].sum() == 0
