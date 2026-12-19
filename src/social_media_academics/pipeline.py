"""End-to-end pipeline: train the early-warning model and score new survey data.

Usage
-----
    python -m social_media_academics train
    python -m social_media_academics score --input new_survey.csv --output scored.csv

``train`` rebuilds the processed dataset, fits the early-warning classifier
and the persona segmenter, and saves them as one bundle in ``models/``.
``score`` applies that bundle to a new survey file and writes, for every
student, a risk probability, a flag, a persona and a recommended
intervention.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from . import clustering, config, data, features, modeling

BUNDLE_PATH = config.MODELS_DIR / "early_warning_bundle.joblib"
METRICS_PATH = config.REPORTS_DIR / "model_metrics.json"

# Chosen in notebook 05: the "behavioural" feature set uses only data a
# university can collect without a psychological questionnaire (so it
# does not simply restate the addiction scale), and gradient boosting had
# the best cross-validated ROC AUC on it with the lowest variance.
DEPLOY_FEATURE_SET = "behavioural"
DEPLOY_MODEL = "Gradient Boosting"
MIN_RECALL = 0.90


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw survey -> clean, feature-engineered frame (used by every phase)."""
    problems = data.validate(df)
    if problems:
        raise ValueError("Data validation failed:\n  - " + "\n  - ".join(problems))
    return features.build_features(data.clean(df))


def train(raw_path: Path = config.RAW_DATA_PATH) -> dict:
    df = prepare(data.load_raw(raw_path))
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)

    train_df, test_df = modeling.split(df)
    model = modeling.candidate_models()[DEPLOY_MODEL]
    pipe = modeling.make_pipeline(model, DEPLOY_FEATURE_SET)
    threshold, _ = modeling.choose_threshold(pipe, train_df, min_recall=MIN_RECALL)
    pipe.fit(train_df, train_df[config.TARGET])
    test_metrics = modeling.evaluate(pipe, test_df, threshold=threshold)

    # Refit on all data for deployment once performance is estimated
    final_pipe = modeling.make_pipeline(model, DEPLOY_FEATURE_SET).fit(df, df[config.TARGET])
    segmenter = clustering.PersonaSegmenter().fit(df)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": final_pipe,
            "threshold": threshold,
            "feature_set": DEPLOY_FEATURE_SET,
            "model_name": DEPLOY_MODEL,
            "segmenter": segmenter,
        },
        BUNDLE_PATH,
    )
    summary = {
        "feature_set": DEPLOY_FEATURE_SET,
        "model": DEPLOY_MODEL,
        "threshold": threshold,
        "holdout_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
        "n_train": len(train_df),
        "n_test": len(test_df),
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(summary, indent=2))
    return summary


def score(df_raw: pd.DataFrame, bundle_path: Path = BUNDLE_PATH) -> pd.DataFrame:
    bundle = joblib.load(bundle_path)
    df = prepare(df_raw)
    out = bundle["segmenter"].assign(df)
    out["risk_probability"] = bundle["classifier"].predict_proba(df)[:, 1].round(3)
    out["early_warning_flag"] = (out["risk_probability"] >= bundle["threshold"]).astype(int)
    cols = [
        config.ID_COL,
        "risk_probability",
        "early_warning_flag",
        "persona",
        "risk_tier",
        "intervention",
    ]
    return out[cols].sort_values("risk_probability", ascending=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="social_media_academics", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="fit and save the model bundle")
    p_train.add_argument("--raw", type=Path, default=config.RAW_DATA_PATH)

    p_score = sub.add_parser("score", help="score a survey CSV with the saved bundle")
    p_score.add_argument("--input", type=Path, required=True)
    p_score.add_argument("--output", type=Path, default=config.REPORTS_DIR / "scored_students.csv")

    args = parser.parse_args(argv)
    if args.command == "train":
        print(json.dumps(train(args.raw), indent=2))
        print(f"Saved bundle -> {BUNDLE_PATH}")
    else:
        scored = score(data.load_raw(args.input))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.output, index=False)
        print(f"Scored {len(scored)} students -> {args.output}")
        print(scored["persona"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
