import numpy as np

from social_media_academics import clustering


def test_segments_are_ordered_by_risk(prepared):
    out = clustering.PersonaSegmenter().fit(prepared).assign(prepared)
    means = out.groupby("segment")[["addicted_score", "sleep_hours_per_night"]].mean()
    assert means["addicted_score"].is_monotonic_increasing
    assert means["sleep_hours_per_night"].is_monotonic_decreasing
    assert out["persona"].notna().all() and out["intervention"].notna().all()


def test_segmentation_is_deterministic(prepared):
    a = clustering.PersonaSegmenter().fit(prepared).predict(prepared)
    b = clustering.PersonaSegmenter().fit(prepared).predict(prepared)
    assert np.array_equal(a, b)
