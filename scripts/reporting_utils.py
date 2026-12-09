"""Shared summary table and figure utilities for WBCD and Pima analyses.

Ensures exact 4-decimal rounding consistency between Table 3, Supplementary
Tables S1/S2, and the condition heatmaps (Figs. 4 and 6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCALING_ORDER = ["none", "standard", "robust"]
SCALING_LABELS = {
    "none": "No scaling",
    "standard": "Standard",
    "robust": "Robust",
}

IMPUTATION_LABELS = {
    "mean": "Mean",
    "median": "Median",
    "iterative_single": "Single iterative",
    "single_iterative": "Single iterative",
    "mice": "MICE",
}

CLASSIFIER_ORDER = ["logistic_regression", "random_forest", "rbf_svm"]
CLASSIFIER_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "rbf_svm": "RBF-SVM",
}


def resolve_scaling_order(present_levels: Iterable[str]) -> list[str]:
    """Return scaling levels in canonical Table 3 order."""
    present = set(str(x) for x in present_levels)
    ordered = [s for s in SCALING_ORDER if s in present]
    extras = sorted(s for s in present if s not in SCALING_ORDER)
    return ordered + extras


def resolve_imputation_order(present_levels: Iterable[str]) -> list[str]:
    """Return imputation levels in canonical order, retaining any 4th iterative level."""
    present = list(dict.fromkeys(str(x) for x in present_levels))
    ordered = [x for x in ["mean", "median"] if x in present]
    middle = sorted(x for x in present if x not in {"mean", "median", "mice"})
    ordered.extend(middle)
    if "mice" in present:
        ordered.append("mice")
    return ordered


def resolve_classifier_order(present_levels: Iterable[str]) -> list[str]:
    """Return classifier levels in canonical order."""
    present = set(str(x) for x in present_levels)
    ordered = [c for c in CLASSIFIER_ORDER if c in present]
    extras = sorted(c for c in present if c not in CLASSIFIER_ORDER)
    return ordered + extras


def format_imputation_label(level: str) -> str:
    """Format an imputation factor level for display in tables and figures."""
    key = str(level)
    if key in IMPUTATION_LABELS:
        return IMPUTATION_LABELS[key]
    return key.replace("_", " ").capitalize()


def format_scaling_label(level: str) -> str:
    """Format a scaling factor level for display in tables and figures."""
    key = str(level)
    return SCALING_LABELS.get(key, key.replace("_", " ").capitalize())


def format_classifier_label(level: str) -> str:
    """Format a classifier factor level for display in tables and figures."""
    key = str(level)
    return CLASSIFIER_LABELS.get(key, key.replace("_", " "))


def summarize_condition_metric(
    df: pd.DataFrame,
    metric: str = "auc",
    factors: list[str] | None = None,
) -> pd.DataFrame:
    """Summarize a performance metric per condition with single-pass 4-dp rounding.

    Computes raw mean, SD, median, and n, then rounds mean and SD once via
    ``np.round(..., 4)`` so that Table 3, Supplementary Tables S1/S2, and the
    heatmap annotations share identical 4-decimal-place values.
    """
    factors = list(factors or ["classifier", "imputation", "scaling"])
    mean_col = f"mean_{metric}"
    sd_col = f"sd_{metric}"
    median_col = f"median_{metric}"
    mean_rnd_col = f"mean_{metric}_rounded"
    sd_rnd_col = f"sd_{metric}_rounded"
    formatted_col = f"{metric}_mean_sd"

    summary = (
        df.groupby(factors, observed=True)[metric]
        .agg(
            **{
                mean_col: "mean",
                sd_col: "std",
                median_col: "median",
                "n": "size",
            }
        )
        .reset_index()
    )
    summary[mean_rnd_col] = np.round(summary[mean_col].to_numpy(dtype=float), 4)
    summary[sd_rnd_col] = np.round(summary[sd_col].to_numpy(dtype=float), 4)
    summary[formatted_col] = [
        f"{m:.4f} ({s:.4f})"
        for m, s in zip(summary[mean_rnd_col], summary[sd_rnd_col])
    ]
    return summary.sort_values(mean_col, ascending=False).reset_index(drop=True)


def build_table3_format(
    summary_df: pd.DataFrame,
    metric: str = "auc",
) -> pd.DataFrame:
    """Format a condition summary DataFrame into wide Table 3 layout.

    Rows follow Classifier x Imputation order; columns are
    ``["Classifier", "Imputation", "No scaling", "Standard", "Robust"]`` with
    values formatted as ``mean (SD)`` using the pre-rounded 4-dp columns.
    """
    formatted_col = f"{metric}_mean_sd"
    if formatted_col not in summary_df.columns:
        raise ValueError(f"Expected column '{formatted_col}' in summary DataFrame.")

    classifiers = resolve_classifier_order(summary_df["classifier"].unique())
    imputations = resolve_imputation_order(summary_df["imputation"].unique())
    scalings = resolve_scaling_order(summary_df["scaling"].unique())

    lookup = {
        (str(r["classifier"]), str(r["imputation"]), str(r["scaling"])): r[formatted_col]
        for _, r in summary_df.iterrows()
    }

    rows = []
    for clf in classifiers:
        for imp in imputations:
            row = {
                "Classifier": format_classifier_label(clf),
                "Imputation": format_imputation_label(imp),
            }
            for sc in scalings:
                row[format_scaling_label(sc)] = lookup.get((clf, imp, sc), "")
            rows.append(row)

    columns = ["Classifier", "Imputation"] + [format_scaling_label(s) for s in scalings]
    return pd.DataFrame(rows, columns=columns)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored markdown table."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_scaling_lines(
    df: pd.DataFrame,
    out_path: Path,
    title: str,
    ylabel: str = "ROC-AUC (mean ± SD)",
) -> None:
    """Plot mean ± SD ROC-AUC across scaling levels, paneled by classifier."""
    classifiers = resolve_classifier_order(df["classifier"].unique())
    scaling_order = resolve_scaling_order(df["scaling"].unique())
    imputation_order = resolve_imputation_order(df["imputation"].unique())
    scaling_labels = [format_scaling_label(s) for s in scaling_order]

    fig, axes = plt.subplots(
        1, len(classifiers), figsize=(5.2 * len(classifiers), 4.5), sharey=True
    )
    if len(classifiers) == 1:
        axes = [axes]

    for ax, clf in zip(axes, classifiers):
        sub = df[df["classifier"] == clf]
        for imp in imputation_order:
            means = (
                sub[sub["imputation"] == imp]
                .groupby("scaling", observed=True)["auc"]
                .agg(["mean", "std"])
                .reindex(scaling_order)
            )
            ax.errorbar(
                np.arange(len(scaling_order)),
                means["mean"],
                yerr=means["std"],
                marker="o",
                capsize=3,
                label=format_imputation_label(imp),
            )
        ax.set_title(format_classifier_label(clf))
        ax.set_xticks(np.arange(len(scaling_order)), scaling_labels, rotation=20)
        ax.set_xlabel("Scaling")
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel(ylabel)
    axes[-1].legend(title="Imputation", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_condition_heatmaps(
    summary_df: pd.DataFrame,
    out_path: Path,
    title: str,
    metric: str = "auc",
) -> None:
    """Plot 3-panel Classifier x Imputation x Scaling heatmaps from shared summary.

    Uses a dedicated far-right colorbar axis so it never overlaps the RBF-SVM
    panel, dynamic text contrast based on cell brightness, Table 3 scaling
    column order (No scaling, Standard, Robust), updated MICE row labels, and
    pre-rounded 4-dp cell means matching Table 3 exactly.
    """
    mean_rnd_col = f"mean_{metric}_rounded"
    if mean_rnd_col not in summary_df.columns:
        raise ValueError(f"Expected column '{mean_rnd_col}' in summary DataFrame.")

    classifiers = resolve_classifier_order(summary_df["classifier"].unique())
    scaling_order = resolve_scaling_order(summary_df["scaling"].unique())
    imputation_order = resolve_imputation_order(summary_df["imputation"].unique())

    scaling_labels = [format_scaling_label(s) for s in scaling_order]
    imputation_labels = [format_imputation_label(imp) for imp in imputation_order]

    all_means = summary_df[mean_rnd_col].to_numpy(dtype=float)
    vmin, vmax = float(all_means.min()), float(all_means.max())
    midpoint = vmin + 0.5 * (vmax - vmin)

    n_clfs = len(classifiers)
    fig, axes = plt.subplots(1, n_clfs, figsize=(5.2 * n_clfs, 4.8), sharey=True)
    if n_clfs == 1:
        axes = [axes]

    fig.subplots_adjust(left=0.08, right=0.87, top=0.85, bottom=0.15, wspace=0.10)
    cbar_ax = fig.add_axes([0.89, 0.15, 0.02, 0.70])

    im = None
    for ax, clf in zip(axes, classifiers):
        sub = summary_df[summary_df["classifier"] == clf]
        matrix = sub.pivot(
            index="imputation", columns="scaling", values=mean_rnd_col
        ).reindex(index=imputation_order, columns=scaling_order)
        im = ax.imshow(matrix.values, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(format_classifier_label(clf))
        ax.set_xticks(range(len(scaling_order)), scaling_labels, rotation=20)
        ax.set_yticks(range(len(imputation_order)), imputation_labels)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = float(matrix.iloc[i, j])
                text_color = "white" if val < midpoint else "black"
                ax.text(
                    j,
                    i,
                    f"{val:.4f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=text_color,
                )
        ax.set_xlabel("Scaling")

    axes[0].set_ylabel("Imputation")
    if im is not None:
        fig.colorbar(im, cax=cbar_ax, label="Mean ROC-AUC")
    fig.suptitle(title, y=0.95)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
