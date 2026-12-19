import pytest

from social_media_academics import config, modeling


def test_behavioural_set_excludes_survey_scales():
    numeric, categorical = modeling.feature_columns("behavioural")
    for leaky in ["addicted_score", "conflicts_over_social_media", "mental_health_score"]:
        assert leaky not in numeric + categorical


def test_split_is_stratified(prepared):
    train, test = modeling.split(prepared)
    assert len(train) + len(test) == len(prepared)
    assert train[config.TARGET].mean() == pytest.approx(test[config.TARGET].mean(), abs=0.01)


@pytest.mark.filterwarnings("ignore:Found unknown categories")
def test_pipeline_beats_baseline_and_handles_unseen_platform(prepared):
    train, test = modeling.split(prepared)
    pipe = modeling.make_pipeline(modeling.candidate_models()["Logistic Regression"], "behavioural")
    pipe.fit(train, train[config.TARGET])
    assert modeling.evaluate(pipe, test)["roc_auc"] > 0.85

    new = test.head(3).copy()
    new["most_used_platform"] = "BrandNewApp"
    proba = pipe.predict_proba(new)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_choose_threshold_meets_recall_floor(prepared):
    train, _ = modeling.split(prepared)
    pipe = modeling.make_pipeline(modeling.candidate_models()["Logistic Regression"], "behavioural")
    thr, table = modeling.choose_threshold(pipe, train, min_recall=0.9)
    assert table.loc[table["threshold"] == thr, "recall"].iloc[0] >= 0.9
