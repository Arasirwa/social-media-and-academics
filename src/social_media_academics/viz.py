"""Reusable, consistently styled plotting helpers (matplotlib / seaborn).

Static figures are used throughout so notebooks render on GitHub; every
helper returns the Axes so callers can tweak titles or labels.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure to reports/figures/<name>.png."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", bbox_inches="tight", dpi=150)


def _ax(ax):
    return ax if ax is not None else plt.subplots(figsize=(7, 4))[1]


def count_bar(df, col, order=None, ax=None, color=config.PRIMARY, horizontal=False, title=None,
              show_pct=True):
    """Bar chart of category counts annotated with n (and % of rows if show_pct)."""
    ax = _ax(ax)
    counts = df[col].value_counts()
    order = order or counts.index.tolist()
    counts = counts.reindex(order)
    if horizontal:
        ax.barh(counts.index.astype(str), counts.values, color=color)
        ax.invert_yaxis()
        for i, v in enumerate(counts.values):
            label = f" {v} ({v / len(df):.0%})" if show_pct else f" {v}"
            ax.text(v, i, label, va="center", fontsize=9)
        ax.set_xlabel("Students")
    else:
        ax.bar(counts.index.astype(str), counts.values, color=color)
        for i, v in enumerate(counts.values):
            label = f"{v}\n({v / len(df):.0%})" if show_pct else f"{v}"
            ax.text(i, v, label, ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Students")
        ax.margins(y=0.2)
    ax.set_title(title or col.replace("_", " ").title())
    return ax


def hist(df, col, ax=None, bins=20, color=config.PRIMARY, discrete=False, title=None):
    """Histogram with KDE and a dashed median line."""
    ax = _ax(ax)
    sns.histplot(
        df[col], bins=bins, kde=not discrete, discrete=discrete, color=color, ax=ax, alpha=0.75
    )
    med = df[col].median()
    ax.axvline(med, color="black", ls="--", lw=1)
    ax.text(med, ax.get_ylim()[1] * 0.95, f" median {med:g}", fontsize=9)
    ax.set_title(title or col.replace("_", " ").title())
    ax.set_xlabel("")
    return ax


def box_by(df, value, group, order=None, palette=None, ax=None, title=None):
    """Box plot of a numeric variable split by a category."""
    ax = _ax(ax)
    sns.boxplot(
        data=df, x=group, y=value, hue=group, order=order, palette=palette, legend=False, ax=ax
    )
    ax.set_title(title or f"{value.replace('_', ' ').title()} by {group.replace('_', ' ')}")
    ax.set_xlabel("")
    return ax


def rate_by(df, group, target=config.TARGET, order=None, ax=None, color=config.PRIMARY, title=None):
    """Share of students reporting academic impact per category, with n."""
    ax = _ax(ax)
    g = df.groupby(group, observed=True)[target].agg(["mean", "size"])
    if order is not None:
        g = g.reindex(order)
    ax.bar(g.index.astype(str), g["mean"] * 100, color=color)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, m * 100, f"{m:.0%}\nn={n}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("% reporting academic impact")
    ax.set_xlabel("")
    ax.set_title(title or f"Academic impact by {group.replace('_', ' ')}")
    return ax


def corr_heatmap(df, cols, method="spearman", ax=None, title=None):
    ax = ax if ax is not None else plt.subplots(figsize=(7, 6))[1]
    corr = df[cols].corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
        square=True, cbar_kws={"shrink": 0.7}, ax=ax,
    )
    ax.set_title(title or f"{method.title()} correlation")
    return ax


def grouped_mean_heatmap(df, row, col, value, ax=None, title=None, fmt=".1f", cmap="RdYlGn"):
    """Mean of `value` across two categorical dimensions, annotated with n."""
    ax = ax if ax is not None else plt.subplots(figsize=(7, 5))[1]
    pivot = df.pivot_table(index=row, columns=col, values=value, aggfunc="mean", observed=True)
    sns.heatmap(pivot, annot=True, fmt=fmt, cmap=cmap, ax=ax, cbar_kws={"label": value})
    ax.set_title(title or f"Mean {value} by {row} and {col}")
    return ax


def stacked_share(df, group, hue, order=None, ax=None, palette=None, title=None):
    """100% stacked bar of `hue` within each `group`."""
    ax = _ax(ax)
    ct = pd.crosstab(df[group], df[hue], normalize="index") * 100
    if order is not None:
        ct = ct.reindex(order)
    ct.plot(kind="bar", stacked=True, ax=ax, color=palette, width=0.75, edgecolor="white")
    ax.set_ylabel("% of students")
    ax.set_xlabel("")
    ax.legend(title=hue, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=0)
    ax.set_title(title or f"{hue} within {group}")
    return ax
