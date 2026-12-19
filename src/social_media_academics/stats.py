"""Hypothesis-testing helpers.

Every public test function returns a plain ``dict`` with the same keys so
results can be stacked into one tidy table and corrected for multiple
comparisons with :func:`adjust_pvalues`.

Choice of tests
---------------
Most variables here are bounded, discrete survey scales (e.g. 2-9) that
fail normality checks, so the *primary* test is non-parametric
(Mann-Whitney U, Kruskal-Wallis, Spearman). The parametric equivalent is
reported alongside as a robustness check, together with an effect size,
because with n = 705 even trivial differences can be "significant".
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from . import config


# --------------------------------------------------------------------------- #
# Effect sizes
# --------------------------------------------------------------------------- #
def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with pooled standard deviation (a minus b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation from Mann-Whitney U (range -1..1).

    Positive means group 1 tends to have larger values than group 2.
    """
    return float(2 * u_stat / (n1 * n2) - 1)


def cramers_v(table: pd.DataFrame) -> float:
    """Cramér's V for a contingency table (0 = independent, 1 = perfect)."""
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def epsilon_squared(h_stat: float, n: int) -> float:
    """Effect size for Kruskal-Wallis H (share of rank variance explained)."""
    return float(h_stat / ((n**2 - 1) / (n + 1)))


def magnitude(effect: float, kind: str) -> str:
    """Label an effect size using conventional (Cohen-style) thresholds."""
    e = abs(effect)
    cut = {
        "d": (0.2, 0.5, 0.8),
        "r": (0.1, 0.3, 0.5),  # correlations, rank-biserial, Cramér's V (df=1)
        "eps2": (0.01, 0.08, 0.26),
    }[kind]
    if e < cut[0]:
        return "negligible"
    if e < cut[1]:
        return "small"
    if e < cut[2]:
        return "medium"
    return "large"


# --------------------------------------------------------------------------- #
# Assumption checks
# --------------------------------------------------------------------------- #
def assumption_checks(df: pd.DataFrame, value: str, group: str) -> pd.DataFrame:
    """Shapiro-Wilk normality per group and Levene's test for equal variance."""
    groups = {k: g[value].to_numpy() for k, g in df.groupby(group, observed=True)}
    rows = [
        {
            "group": k,
            "n": len(v),
            "skew": stats.skew(v),
            "shapiro_W": stats.shapiro(v).statistic,
            "shapiro_p": stats.shapiro(v).pvalue,
        }
        for k, v in groups.items()
    ]
    out = pd.DataFrame(rows)
    out["levene_p"] = stats.levene(*groups.values()).pvalue
    out["normal?"] = out["shapiro_p"] > config.ALPHA
    return out


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def _result(hid, hypothesis, test, stat, p, effect, effect_name, effect_kind, **extra):
    return {
        "id": hid,
        "hypothesis": hypothesis,
        "test": test,
        "statistic": float(stat),
        "p_value": float(p),
        "effect_size": float(effect),
        "effect_metric": effect_name,
        "magnitude": magnitude(effect, effect_kind),
        **extra,
    }


def compare_two_groups(
    df: pd.DataFrame,
    value: str,
    group: str,
    g1,
    g2,
    hid: str = "",
    hypothesis: str = "",
    alternative: str = "two-sided",
) -> dict:
    """Mann-Whitney U (primary) + Welch's t-test (robustness) for g1 vs g2.

    ``alternative`` follows SciPy: "greater" tests whether g1 > g2.
    """
    a = df.loc[df[group] == g1, value].to_numpy()
    b = df.loc[df[group] == g2, value].to_numpy()
    mw = stats.mannwhitneyu(a, b, alternative=alternative)
    welch = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
    return _result(
        hid,
        hypothesis,
        "Mann-Whitney U",
        mw.statistic,
        mw.pvalue,
        rank_biserial(mw.statistic, len(a), len(b)),
        "rank-biserial r",
        "r",
        detail=(
            f"median {g1}={np.median(a):.2f} vs {g2}={np.median(b):.2f}; "
            f"mean {a.mean():.2f} vs {b.mean():.2f}; "
            f"Cohen's d={cohens_d(a, b):.2f}; Welch p={welch.pvalue:.2e}"
        ),
    )


def compare_k_groups(
    df: pd.DataFrame, value: str, group: str, hid: str = "", hypothesis: str = ""
) -> dict:
    """Kruskal-Wallis H (primary) + one-way ANOVA (robustness)."""
    samples = [g[value].to_numpy() for _, g in df.groupby(group, observed=True)]
    kw = stats.kruskal(*samples)
    anova = stats.f_oneway(*samples)
    medians = df.groupby(group, observed=True)[value].median().round(2).to_dict()
    return _result(
        hid,
        hypothesis,
        "Kruskal-Wallis H",
        kw.statistic,
        kw.pvalue,
        epsilon_squared(kw.statistic, len(df)),
        "epsilon²",
        "eps2",
        detail=f"medians {medians}; ANOVA p={anova.pvalue:.2e}",
    )


def pairwise_mannwhitney(df: pd.DataFrame, value: str, group: str) -> pd.DataFrame:
    """Post-hoc pairwise Mann-Whitney tests with Holm correction."""
    levels = [k for k, _ in df.groupby(group, observed=True)]
    rows = []
    for a, b in itertools.combinations(levels, 2):
        x = df.loc[df[group] == a, value]
        y = df.loc[df[group] == b, value]
        res = stats.mannwhitneyu(x, y)
        rows.append(
            {
                "group_a": a,
                "group_b": b,
                "median_a": x.median(),
                "median_b": y.median(),
                "p_value": res.pvalue,
                "rank_biserial": rank_biserial(res.statistic, len(x), len(y)),
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    out["significant"] = out["p_holm"] < config.ALPHA
    return out


def chi_square(df: pd.DataFrame, a: str, b: str, hid: str = "", hypothesis: str = "") -> dict:
    """Pearson chi-square test of independence with Cramér's V."""
    table = pd.crosstab(df[a], df[b])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    return _result(
        hid,
        hypothesis,
        "Chi-square",
        chi2,
        p,
        cramers_v(table),
        "Cramér's V",
        "r",
        detail=f"dof={dof}; min expected count={expected.min():.1f}",
    )


def correlation(
    df: pd.DataFrame,
    x: str,
    y: str,
    hid: str = "",
    hypothesis: str = "",
    alternative: str = "two-sided",
) -> dict:
    """Spearman rank correlation (primary) + Pearson (robustness)."""
    sp = stats.spearmanr(df[x], df[y], alternative=alternative)
    pe = stats.pearsonr(df[x], df[y])  # two-sided, so the CI is a proper interval
    ci = pe.confidence_interval(0.95)
    return _result(
        hid,
        hypothesis,
        "Spearman rho",
        sp.statistic,
        sp.pvalue,
        sp.statistic,
        "rho",
        "r",
        detail=f"Pearson r={pe.statistic:.2f} (95% CI {ci.low:.2f} to {ci.high:.2f})",
    )


# --------------------------------------------------------------------------- #
# Multivariable inference
# --------------------------------------------------------------------------- #
def adjusted_odds_ratios(df: pd.DataFrame, formula: str):
    """Fit a logistic regression and return (model, odds-ratio table, VIF table).

    Univariate tests can't tell whether usage matters *independently of*
    sleep. A multivariable logit answers "holding the others constant".
    """
    import statsmodels.formula.api as smf
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    model = smf.logit(formula, data=df).fit(disp=0)
    ci = model.conf_int()
    table = pd.DataFrame(
        {
            "odds_ratio": np.exp(model.params),
            "ci_low": np.exp(ci[0]),
            "ci_high": np.exp(ci[1]),
            "p_value": model.pvalues,
        }
    ).drop(index="Intercept")
    table["significant"] = table["p_value"] < config.ALPHA

    X = model.model.exog
    names = model.model.exog_names
    vif = pd.DataFrame(
        {
            "feature": names,
            "VIF": [variance_inflation_factor(X, i) for i in range(X.shape[1])],
        }
    ).query("feature != 'Intercept'")
    return model, table.round(4), vif.round(2)


# --------------------------------------------------------------------------- #
# Multiple comparisons
# --------------------------------------------------------------------------- #
def adjust_pvalues(results: list[dict] | pd.DataFrame, method: str = "holm") -> pd.DataFrame:
    """Stack results, add Holm-adjusted p-values and a plain-English decision."""
    out = pd.DataFrame(results).copy()
    out["p_adjusted"] = multipletests(out["p_value"], alpha=config.ALPHA, method=method)[1]
    out["decision"] = np.where(
        out["p_adjusted"] < config.ALPHA, "Reject H0", "Fail to reject H0"
    )
    return out
