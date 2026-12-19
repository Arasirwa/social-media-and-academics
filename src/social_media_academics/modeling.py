"""Supervised modelling: predicting self-reported academic impact."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

SCORING = {
    "roc_auc": "roc_auc",
    "avg_precision": "average_precision",
    "f1": "f1",
    "recall": "recall",
    "precision": "precision",
    "balanced_accuracy": "balanced_accuracy",
}


def feature_columns(feature_set: str) -> tuple[list[str], list[str]]:
    spec = config.FEATURE_SETS[feature_set]
    return spec["numeric"], spec["categorical"]


def build_preprocessor(feature_set: str) -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categoricals.

    ``min_frequency=0.03`` folds platforms used by <3% of the training
    students into a single "infrequent" column; unseen categories at
    scoring time are mapped there too.
    """
    numeric, categorical = feature_columns(feature_set)
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.03,
                    sparse_output=False,
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def candidate_models() -> dict:
    """Models compared in notebook 05, from trivial to flexible."""
    rs = config.RANDOM_STATE
    return {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=rs),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=rs, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.05, random_state=rs
        ),
    }


def make_pipeline(model, feature_set: str) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(feature_set)), ("model", clone(model))])


def split(df: pd.DataFrame, test_size: float = 0.25):
    """Stratified hold-out split. Returns train_df, test_df."""
    return train_test_split(
        df, test_size=test_size, stratify=df[config.TARGET], random_state=config.RANDOM_STATE
    )


def cv_splitter(n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)


def compare_models(train_df: pd.DataFrame, feature_sets=None, models=None) -> pd.DataFrame:
    """Five-fold stratified CV of every model on every feature set."""
    feature_sets = feature_sets or list(config.FEATURE_SETS)
    models = models or candidate_models()
    y = train_df[config.TARGET]
    rows = []
    for fs in feature_sets:
        for name, model in models.items():
            scores = cross_validate(
                make_pipeline(model, fs), train_df, y, cv=cv_splitter(), scoring=SCORING
            )
            row = {"feature_set": fs, "model": name}
            for metric in SCORING:
                vals = scores[f"test_{metric}"]
                row[metric] = vals.mean()
                row[f"{metric}_std"] = vals.std()
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate(pipe: Pipeline, df: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Hold-out metrics for a fitted pipeline at a given probability threshold."""
    y = df[config.TARGET]
    proba = pipe.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y, proba),
        "avg_precision": average_precision_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "brier": brier_score_loss(y, proba),
    }


def choose_threshold(
    pipe: Pipeline, train_df: pd.DataFrame, min_recall: float = 0.90
) -> tuple[float, pd.DataFrame]:
    """Pick a decision threshold from *out-of-fold* training predictions.

    An early-warning system should miss few at-risk students, so we take
    the highest threshold that still reaches ``min_recall`` (fewest false
    alarms subject to the recall floor). Using out-of-fold predictions keeps
    the test set untouched.
    """
    y = train_df[config.TARGET]
    oof = cross_val_predict(pipe, train_df, y, cv=cv_splitter(), method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    table = pd.DataFrame(
        [
            {
                "threshold": t,
                "precision": precision_score(y, oof >= t, zero_division=0),
                "recall": recall_score(y, oof >= t),
                "f1": f1_score(y, oof >= t),
                "flagged_pct": (oof >= t).mean() * 100,
            }
            for t in grid
        ]
    )
    ok = table[table["recall"] >= min_recall]
    best = float(ok["threshold"].max()) if len(ok) else 0.5
    return best, table


def permutation_importance_table(
    pipe: Pipeline, df: pd.DataFrame, n_repeats: int = 30
) -> pd.DataFrame:
    """Permutation importance on raw input columns (drop in ROC AUC)."""
    numeric, categorical = (
        pipe.named_steps["prep"].transformers_[0][2],
        pipe.named_steps["prep"].transformers_[1][2],
    )
    cols = list(numeric) + list(categorical)
    res = permutation_importance(
        pipe,
        df[cols],
        df[config.TARGET],
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=config.RANDOM_STATE,
    )
    return (
        pd.DataFrame({"feature": cols, "importance": res.importances_mean, "std": res.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def logistic_coefficients(pipe: Pipeline) -> pd.DataFrame:
    """Odds ratios per standardised unit / category for a logistic pipeline."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_.ravel()
    return (
        pd.DataFrame({"feature": names, "coef": coef, "odds_ratio": np.exp(coef)})
        .sort_values("coef", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )
