"""Loading, validating and cleaning the raw survey data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case, strip and snake_case column names."""
    out = df.copy()
    out.columns = (
        out.columns.str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    )
    return out


def load_raw(path: str | Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and standardise its column names."""
    return standardise_columns(pd.read_csv(path))


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, nulls, unique values and an example value."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_null": df.isna().sum(),
            "pct_null": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(),
            "example": df.iloc[0],
        }
    )


def iqr_outlier_summary(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    """Count values outside [Q1 - k*IQR, Q3 + k*IQR] for each column."""
    rows = {}
    for col in cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        mask = (df[col] < lo) | (df[col] > hi)
        rows[col] = {
            "lower_bound": lo,
            "upper_bound": hi,
            "n_outliers": int(mask.sum()),
            "pct_outliers": round(mask.mean() * 100, 2),
        }
    return pd.DataFrame(rows).T


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable data problems (empty list = clean).

    Checks the domain ranges stated in the survey design so that a new
    batch of data with, say, 30 hours of daily usage is caught early.
    """
    problems: list[str] = []
    expected = set(config.NUMERIC_COLS + config.CATEGORICAL_COLS + [config.ID_COL])
    missing = expected - set(df.columns)
    if missing:
        problems.append(f"missing columns: {sorted(missing)}")
        return problems

    ranges = {
        "age": (10, 100),
        "avg_daily_usage_hours": (0, 24),
        "sleep_hours_per_night": (0, 24),
        "mental_health_score": (1, 10),
        "conflicts_over_social_media": (0, 10),
        "addicted_score": (1, 10),
    }
    for col, (lo, hi) in ranges.items():
        bad = (~df[col].between(lo, hi)).sum()
        if bad:
            problems.append(f"{col}: {bad} values outside [{lo}, {hi}]")

    if df[config.ID_COL].duplicated().any():
        problems.append("duplicate student_id values")
    n_null = int(df.isna().sum().sum())
    if n_null:
        problems.append(f"{n_null} null values")
    bad_target = set(df[config.TARGET_RAW].unique()) - {"Yes", "No"}
    if bad_target:
        problems.append(f"unexpected target values: {bad_target}")
    return problems


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning rules: trim strings, drop exact duplicates, encode target.

    The current dataset needs almost nothing, but the steps are kept so the
    pipeline is safe to rerun on future survey waves.
    """
    out = df.copy()
    str_cols = out.select_dtypes(include="object").columns
    out[str_cols] = out[str_cols].apply(lambda s: s.str.strip())
    out = out.drop_duplicates(subset=[c for c in out.columns if c != config.ID_COL])
    out[config.TARGET] = out[config.TARGET_RAW].map({"Yes": 1, "No": 0}).astype(int)
    return out.reset_index(drop=True)
