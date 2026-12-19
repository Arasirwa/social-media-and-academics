import numpy as np
import pandas as pd
import pytest

from social_media_academics import stats as st


def test_cohens_d_known_value():
    a = np.array([2.0, 4.0, 6.0])
    b = np.array([0.0, 2.0, 4.0])
    assert st.cohens_d(a, b) == pytest.approx(1.0)


def test_rank_biserial_extremes():
    assert st.rank_biserial(u_stat=100, n1=10, n2=10) == pytest.approx(1.0)
    assert st.rank_biserial(u_stat=0, n1=10, n2=10) == pytest.approx(-1.0)


def test_cramers_v_bounds():
    independent = pd.DataFrame([[50, 50], [50, 50]])
    perfect = pd.DataFrame([[100, 0], [0, 100]])
    assert st.cramers_v(independent) == pytest.approx(0.0)
    assert st.cramers_v(perfect) == pytest.approx(1.0)


def test_magnitude_labels():
    assert st.magnitude(0.05, "r") == "negligible"
    assert st.magnitude(-0.6, "r") == "large"
    assert st.magnitude(0.5, "d") == "medium"


def test_two_group_test_direction(prepared):
    res = st.compare_two_groups(prepared, "avg_daily_usage_hours", "affects_academic_performance",
                                "Yes", "No", alternative="greater")
    assert res["p_value"] < 0.001 and res["effect_size"] > 0.5


def test_adjust_pvalues_holm_is_monotone_and_conservative():
    rows = [{"id": i, "p_value": p} for i, p in enumerate([0.01, 0.02, 0.04, 0.5])]
    out = st.adjust_pvalues(rows)
    assert (out["p_adjusted"] >= out["p_value"]).all()
    assert out["decision"].tolist() == ["Reject H0", "Fail to reject H0", "Fail to reject H0",
                                        "Fail to reject H0"]
