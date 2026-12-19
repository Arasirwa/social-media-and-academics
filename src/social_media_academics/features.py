"""Feature engineering shared by EDA, hypothesis testing and modelling."""

from __future__ import annotations

import pandas as pd

from . import config


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """18-19 (early college), 20-21 (mid), 22-24 (final stretch / graduate)."""
    out = df.copy()
    out["age_group"] = pd.cut(
        out["age"], bins=[0, 19, 21, 120], labels=config.AGE_GROUP_ORDER, right=True
    )
    return out


def add_usage_bin(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["usage_bin"] = pd.cut(
        out["avg_daily_usage_hours"],
        bins=[0, 3, 5, 7, 24],
        labels=config.USAGE_BIN_ORDER,
        right=False,
    )
    return out


def add_sleep_bin(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sleep_bin"] = pd.cut(
        out["sleep_hours_per_night"],
        bins=[0, 6, 7, 8, 24],
        labels=config.SLEEP_BIN_ORDER,
        right=False,
    )
    return out


def add_addiction_level(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["addiction_level"] = pd.cut(
        out["addicted_score"], bins=[0, 4, 6, 10], labels=config.ADDICTION_LEVEL_ORDER
    )
    return out


def add_platform_grouped(
    df: pd.DataFrame, min_count: int = config.MIN_PLATFORM_COUNT, keep: list[str] | None = None
) -> pd.DataFrame:
    """Collapse rare platforms into "Other".

    `keep` lets a fitted pipeline reuse the platform list learned on the
    training data instead of recomputing it on new data.
    """
    out = df.copy()
    if keep is None:
        counts = out["most_used_platform"].value_counts()
        keep = counts[counts >= min_count].index.tolist()
    out["platform_grouped"] = out["most_used_platform"].where(
        out["most_used_platform"].isin(keep), "Other"
    )
    return out


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Usage-to-sleep ratio: hours online per hour asleep."""
    out = df.copy()
    out["usage_sleep_ratio"] = out["avg_daily_usage_hours"] / out["sleep_hours_per_night"]
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply every engineered feature in one call."""
    out = df
    for step in (
        add_age_group,
        add_usage_bin,
        add_sleep_bin,
        add_addiction_level,
        add_platform_grouped,
        add_ratios,
    ):
        out = step(out)
    return out
