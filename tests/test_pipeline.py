import pytest

from social_media_academics import config, pipeline


def test_prepare_rejects_invalid_data(raw):
    bad = raw.copy()
    bad.loc[0, "sleep_hours_per_night"] = -1
    with pytest.raises(ValueError, match="sleep_hours_per_night"):
        pipeline.prepare(bad)


def test_train_and_score_end_to_end(raw, tmp_path, monkeypatch):
    # Redirect every output into a temporary folder
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(config, "PROCESSED_DATA_PATH", tmp_path / "clean.csv")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "BUNDLE_PATH", tmp_path / "bundle.joblib")
    monkeypatch.setattr(pipeline, "METRICS_PATH", tmp_path / "metrics.json")

    summary = pipeline.train()
    assert summary["holdout_metrics"]["roc_auc"] > 0.9
    assert (tmp_path / "bundle.joblib").exists()

    scored = pipeline.score(raw.head(50), bundle_path=tmp_path / "bundle.joblib")
    assert len(scored) == 50
    assert scored["risk_probability"].between(0, 1).all()
    assert set(scored["early_warning_flag"]) <= {0, 1}
