"""Unsupervised segmentation of students into behavioural personas.

KMeans label ids are arbitrary (cluster "0" in one run can be cluster "2"
in the next), so after fitting we **re-order clusters by a risk index**
and attach persona names and interventions to that rank. This makes the
persona → intervention mapping deterministic and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config

N_CLUSTERS = 4

# Ordered from lowest to highest risk (index = risk rank)
PERSONAS = [
    {
        "persona": "Mindful Minimalists",
        "risk_tier": "Low",
        "intervention": "Recruit as peer wellness mentors; no action needed",
    },
    {
        "persona": "Balanced Scrollers",
        "risk_tier": "Watch",
        "intervention": "Light-touch awareness: screen-time nudges and self-check tools",
    },
    {
        "persona": "Strained Socialites",
        "risk_tier": "Elevated",
        "intervention": "Digital-wellbeing workshops and sleep-hygiene programme",
    },
    {
        "persona": "Burnouts in Progress",
        "risk_tier": "High",
        "intervention": "Proactive outreach: counselling referral and personal digital-detox plan",
    },
]

# Direction of "risk" for each clustering feature (+1 = higher is worse)
RISK_DIRECTION = {
    "avg_daily_usage_hours": 1,
    "sleep_hours_per_night": -1,
    "mental_health_score": -1,
    "addicted_score": 1,
    "conflicts_over_social_media": 1,
}


def k_selection_table(X: np.ndarray, k_range=range(2, 9)) -> pd.DataFrame:
    """Inertia (elbow), silhouette and Davies-Bouldin for each k."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(X)
        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X, km.labels_),
                "davies_bouldin": davies_bouldin_score(X, km.labels_),
                "smallest_cluster": np.bincount(km.labels_).min(),
            }
        )
    return pd.DataFrame(rows)


def stability(X: np.ndarray, k: int, n_runs: int = 20, sample_frac: float = 0.8) -> float:
    """Mean adjusted Rand index between a reference fit and fits on subsamples.

    Values near 1 mean the segmentation is reproducible, not a random
    artefact of initialisation or of the particular students sampled.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    ref = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(X)
    scores = []
    for i in range(n_runs):
        idx = rng.choice(len(X), int(sample_frac * len(X)), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=i).fit(X[idx])
        scores.append(adjusted_rand_score(ref.labels_[idx], km.labels_))
    return float(np.mean(scores))


@dataclass
class PersonaSegmenter:
    """Scaler + KMeans + risk-ordered persona labelling, usable at scoring time."""

    n_clusters: int = N_CLUSTERS
    features: list[str] = field(default_factory=lambda: list(config.CLUSTER_NUMERIC))

    def fit(self, df: pd.DataFrame) -> "PersonaSegmenter":
        self.scaler_ = StandardScaler().fit(df[self.features])
        X = self.scaler_.transform(df[self.features])
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, n_init=20, random_state=config.RANDOM_STATE
        ).fit(X)
        # Risk index of each centroid: signed mean of standardised features
        direction = np.array([RISK_DIRECTION[f] for f in self.features])
        risk = (self.kmeans_.cluster_centers_ * direction).mean(axis=1)
        # raw kmeans label -> risk rank (0 = lowest risk)
        self.rank_of_label_ = {int(lbl): int(r) for r, lbl in enumerate(np.argsort(risk))}
        self.centroid_risk_ = np.sort(risk)
        return self

    def transform_scaled(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(df[self.features])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return the risk-ordered segment id (0 = lowest risk)."""
        raw = self.kmeans_.predict(self.transform_scaled(df))
        return np.array([self.rank_of_label_[int(r)] for r in raw])

    def assign(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add segment id, persona, risk tier and recommended intervention."""
        if self.n_clusters != len(PERSONAS):
            raise ValueError(
                f"PERSONAS defines {len(PERSONAS)} names but n_clusters={self.n_clusters}"
            )
        out = df.copy()
        out["segment"] = self.predict(df)
        lookup = pd.DataFrame(PERSONAS)
        for col in lookup.columns:
            out[col] = out["segment"].map(lookup[col])
        out["persona"] = pd.Categorical(
            out["persona"], categories=[p["persona"] for p in PERSONAS], ordered=True
        )
        return out


def profile(df: pd.DataFrame, by: str = "persona") -> pd.DataFrame:
    """Mean behaviour per segment plus size and share reporting academic impact."""
    g = df.groupby(by, observed=True)
    out = g[config.CLUSTER_NUMERIC].mean().round(2)
    out["n_students"] = g.size()
    out["pct_of_students"] = (out["n_students"] / len(df) * 100).round(1)
    out["pct_academic_impact"] = (g[config.TARGET].mean() * 100).round(1)
    return out
