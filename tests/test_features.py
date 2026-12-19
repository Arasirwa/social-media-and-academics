import pandas as pd

from social_media_academics import config, features


def test_age_group_bin_edges():
    df = pd.DataFrame({"age": [18, 19, 20, 21, 22, 24]})
    out = features.add_age_group(df)["age_group"].astype(str).tolist()
    assert out == ["18-19", "18-19", "20-21", "20-21", "22-24", "22-24"]


def test_usage_and_sleep_bins_are_left_closed():
    df = pd.DataFrame({"avg_daily_usage_hours": [2.9, 3.0, 5.0, 7.0],
                       "sleep_hours_per_night": [5.9, 6.0, 7.0, 8.0]})
    assert features.add_usage_bin(df)["usage_bin"].tolist() == config.USAGE_BIN_ORDER
    assert features.add_sleep_bin(df)["sleep_bin"].tolist() == config.SLEEP_BIN_ORDER


def test_platform_grouping_respects_keep_list():
    df = pd.DataFrame({"most_used_platform": ["Instagram", "TikTok", "Myspace"]})
    out = features.add_platform_grouped(df, keep=["Instagram", "TikTok"])
    assert out["platform_grouped"].tolist() == ["Instagram", "TikTok", "Other"]


def test_build_features_has_no_missing_bins(prepared):
    for col in ["age_group", "usage_bin", "sleep_bin", "addiction_level", "platform_grouped"]:
        assert prepared[col].notna().all(), col
