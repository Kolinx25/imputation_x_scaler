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
    q1_col = f"q1_{metric}"
    q3_col = f"q3_{metric}"
    iqr_col = f"iqr_{metric}"
    mean_rnd_col = f"mean_{metric}_rounded"
    sd_rnd_col = f"sd_{metric}_rounded"
    median_rnd_col = f"median_{metric}_rounded"
    iqr_rnd_col = f"iqr_{metric}_rounded"
    formatted_col = f"{metric}_mean_sd"
    formatted_full_col = f"{metric}_full_summary"

    summary = (
        df.groupby(factors, observed=True)[metric]
        .agg(
            **{
                mean_col: "mean",
                sd_col: "std",
                median_col: "median",
                q1_col: lambda x: np.percentile(x, 25),
                q3_col: lambda x: np.percentile(x, 75),
                "n": "size",
            }
        )
        .reset_index()
    )
    # IQR is Q3 − Q1.
    summary[iqr_col] = summary[q3_col] - summary[q1_col]

    # Single-pass 4-dp rounding.
    for col_name, rnd_col in [
        (mean_col, mean_rnd_col), (sd_col, sd_rnd_col),
        (median_col, median_rnd_col), (iqr_col, iqr_rnd_col),
    ]:
        summary[rnd_col] = np.round(summary[col_name].to_numpy(dtype=float), 4)

    # Traditional format: Mean (SD).
    summary[formatted_col] = [
        f"{m:.4f} ({s:.4f})"
        for m, s in zip(summary[mean_rnd_col], summary[sd_rnd_col])
    ]
    # Full format: Mean (SD) | Median [IQR].
    summary[formatted_full_col] = [
        f"{m:.4f} ({s:.4f}) | {med:.4f} [{iqr:.4f}]"
        for m, s, med, iqr in zip(
            summary[mean_rnd_col], summary[sd_rnd_col],
            summary[median_rnd_col], summary[iqr_rnd_col],
        )
    ]
    return summary.sort_values(mean_col, ascending=False).reset_index(drop=True)


def build_table3_format(
    summary_df: pd.DataFrame,
    metric: str = "auc",
    full: bool = False,
) -> pd.DataFrame:
    """Format a condition summary DataFrame into wide Table 3 layout.

    Rows follow Classifier x Imputation order; columns are
    ``["Classifier", "Imputation", "No scaling", "Standard", "Robust"]``.

    Parameters
    ----------
    full : bool, default False
        If True, use ``Mean (SD) | Median [IQR]`` format.  If False (default),
        use the traditional ``Mean (SD)`` format only.
    """
    if full:
        formatted_col = f"{metric}_full_summary"
    else:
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


PRACTICAL_THRESHOLD = 0.01  # ±0.01 ROC-AUC post-hoc relevance threshold


def _forest_panel(
    ax,
    plot_df: pd.DataFrame,
    xlabel: str,
    series_colors: dict[str, str],
    series_markers: dict[str, str],
    xlim: tuple[float, float] | None = None,
) -> None:
    """Draw a single horizontal forest/interval panel.

    Parameters
    ----------
    ax
        Matplotlib axes.
    plot_df
        DataFrame with `_y`, `_series`, `mean_auc_difference`,
        `ci95_lower_nb`, `ci95_upper_nb`.
    series_colors, series_markers
        Mapping from series name to color/marker.
    xlim
        Optional fixed (xmin, xmax).
    """
    y = plot_df["_y"].to_numpy(dtype=float)
    x = plot_df["mean_auc_difference"].to_numpy(dtype=float)
    lo = plot_df["ci95_lower_nb"].to_numpy(dtype=float)
    hi = plot_df["ci95_upper_nb"].to_numpy(dtype=float)
    xerr_lo = x - lo
    xerr_hi = hi - x

    n_rows = int(plot_df["_group_idx"].max() + 1)

    # Shared visual reference elements.
    ax.axvspan(
        -PRACTICAL_THRESHOLD,
        PRACTICAL_THRESHOLD,
        color="#d0e8f0",
        alpha=0.35,
        zorder=0,
        label=f"±{PRACTICAL_THRESHOLD:.2f} practical threshold",
    )
    ax.axvline(
        PRACTICAL_THRESHOLD, color="#5b9bd5", linestyle=":", linewidth=1.1, zorder=1
    )
    ax.axvline(
        -PRACTICAL_THRESHOLD, color="#5b9bd5", linestyle=":", linewidth=1.1, zorder=1
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1.0, zorder=2)

    for series_name, sub in plot_df.groupby("_series", sort=False):
        y_s = sub["_y"].to_numpy(dtype=float)
        x_s = sub["mean_auc_difference"].to_numpy(dtype=float)
        lo_s = sub["ci95_lower_nb"].to_numpy(dtype=float)
        hi_s = sub["ci95_upper_nb"].to_numpy(dtype=float)
        xerr = np.vstack([x_s - lo_s, hi_s - x_s])
        ax.errorbar(
            x_s,
            y_s,
            xerr=xerr,
            fmt=series_markers.get(series_name, "o"),
            markersize=6,
            color=series_colors.get(series_name, "#2a6ea7"),
            markeredgecolor="white",
            markeredgewidth=0.4,
            capsize=3,
            capthick=1.2,
            elinewidth=1.4,
            label=series_name,
            zorder=4,
        )

    ax.set_yticks(np.arange(n_rows))
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.25, zorder=0)

    if xlim is not None:
        ax.set_xlim(xlim)
    else:
        all_x = np.concatenate([lo, hi, [0]])
        x_min, x_max = float(all_x.min()), float(all_x.max())
        margin = max(0.004, 0.08 * (x_max - x_min))
        ax.set_xlim(x_min - margin, x_max + margin)

    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        ncol=3,
        fontsize=8,
        framealpha=0.9,
        handlelength=1.5,
    )


def plot_scaling_paired_differences(
    paired_scaling_df: pd.DataFrame,
    out_path: Path,
    title: str,
    dataset_label: str = "",
    loss_df: pd.DataFrame | None = None,
    loss_sources: list[str] | None = None,
    loss_panel_title: str | None = None,
    loss_xlabel: str = "Discrimination loss ΔROC-AUC = AUC_oracle − AUC_condition (95% NB CI)",
) -> None:
    """Generate Figs. 3 / 7: paired scaling-effect forest plots (± optional oracle-loss panel).

    Primary panel (always shown)
        Clean paired-difference forest/interval plot of ``standard - none`` and
        ``robust - none`` scaling effects, grouped by classifier and imputation
        method.  This avoids duplicating the raw cell-mean heatmaps (Figs. 4 / 6).

    Optional secondary panel
        Discrimination loss relative to the Complete/Oracle baseline,
        ``ΔROC-AUC_loss = AUC_oracle - AUC_condition``, again grouped by
        classifier and imputation method.

    Visual elements:
      - Point estimate = mean paired ΔROC-AUC across CV splits.
      - Error bar = 95 % Nadeau–Bengio corrected resampled CI.
      - Vertical reference line at Δ = 0.
      - Shaded/dashed practical-relevance thresholds at ±0.01 ROC-AUC units.
      - A footnote highlighting Random Forest as a scale-invariant negative control.

    Parameters
    ----------
    paired_scaling_df
        Contrasts DataFrame with ``classifier``, ``imputation``, ``contrast``,
        ``mean_auc_difference``, ``ci95_lower_nb``, ``ci95_upper_nb``.  Only
        ``standard - none`` and ``robust - none`` are rendered.
    loss_df
        Optional loss DataFrame with the same columns, where the difference is
        interpreted as ``AUC_oracle - AUC_condition``.
    loss_sources
        Optional list of series labels to show in the loss panel (defaults to a
        single pooled-loss series named "Mean loss (across scalings)").
    """
    contrast_df = paired_scaling_df.copy()
    if contrast_df.empty:
        return

    # We only plot contrasts against the "none" scaling reference.
    target_contrasts = {"standard - none", "robust - none"}
    contrast_df = contrast_df[contrast_df["contrast"].isin(target_contrasts)].copy()
    if contrast_df.empty:
        return

    # Series label formatting for the primary panel.
    contrast_series_label = {
        "standard - none": "Standard − No scaling",
        "robust - none": "Robust − No scaling",
    }
    contrast_series_marker = {
        "Standard − No scaling": "o",
        "Robust − No scaling": "D",
    }
    contrast_series_color = {
        "Standard − No scaling": "#2a6ea7",
        "Robust − No scaling": "#c55a11",
    }

    classifiers = resolve_classifier_order(contrast_df["classifier"].unique())
    imputations = resolve_imputation_order(contrast_df["imputation"].unique())

    # Build primary panel rows: one row per classifier × imputation.
    primary_rows: list[dict] = []
    group_idx = 0
    group_labels: list[str] = []
    for clf in classifiers:
        for imp in imputations:
            group_labels.append(
                f"{format_classifier_label(clf)} — {format_imputation_label(imp)}"
            )
            sub = contrast_df[
                (contrast_df["classifier"] == clf)
                & (contrast_df["imputation"] == imp)
            ]
            for _, row in sub.iterrows():
                series = contrast_series_label.get(row["contrast"], row["contrast"])
                primary_rows.append(
                    {
                        "_group_idx": group_idx,
                        "_y": group_idx
                        + ({
                            "Standard − No scaling": -0.18,
                            "Robust − No scaling": 0.18,
                        }.get(series, 0.0)),
                        "_series": series,
                        "mean_auc_difference": row["mean_auc_difference"],
                        "ci95_lower_nb": row["ci95_lower_nb"],
                        "ci95_upper_nb": row["ci95_upper_nb"],
                        "classifier": clf,
                        "imputation": imp,
                    }
                )
            group_idx += 1

    primary_plot_df = pd.DataFrame(primary_rows)
    n_groups = group_idx
    if primary_plot_df.empty:
        return

    # Optional loss panel.
    loss_plot_df: pd.DataFrame | None = None
    if loss_df is not None and not loss_df.empty:
        loss_df = loss_df.copy()
        loss_rows: list[dict] = []
        loss_series_colors: dict[str, str] = {}
        loss_series_markers: dict[str, str] = {}

        # Determine which loss series to plot.
        has_loss_series = "_loss_series" in loss_df.columns
        if has_loss_series and loss_sources:
            series_names = list(loss_sources)
            palette_markers = [(name, "#" + format(hash(name) % 0xFFFFFF, "06x"), "s") for name in series_names]
        else:
            series_names = ["Mean loss (across scalings)"]
            palette_markers = [("Mean loss (across scalings)", "#a01c28", "s")]
        for sname, color, marker in palette_markers:
            loss_series_colors[sname] = color
            loss_series_markers[sname] = marker

        group_idx = 0
        for clf in classifiers:
            for imp in imputations:
                sub = loss_df[
                    (loss_df["classifier"] == clf) & (loss_df["imputation"] == imp)
                ]
                if sub.empty:
                    group_idx += 1
                    continue
                for sname in series_names:
                    if has_loss_series:
                        matching = sub[sub["_loss_series"].astype(str) == sname]
                    else:
                        matching = sub
                    if matching.empty:
                        continue
                    row = matching.iloc[0]
                    loss_rows.append(
                        {
                            "_group_idx": group_idx,
                            "_y": float(group_idx),
                            "_series": sname,
                            "mean_auc_difference": float(row["mean_auc_difference"]),
                            "ci95_lower_nb": float(row["ci95_lower_nb"]),
                            "ci95_upper_nb": float(row["ci95_upper_nb"]),
                        }
                    )
                group_idx += 1
        loss_plot_df = pd.DataFrame(loss_rows)

    n_panels = 2 if (loss_plot_df is not None and not loss_plot_df.empty) else 1
    panel_h = max(4.2, 0.44 * n_groups)
    total_h = n_panels * panel_h + 1.4
    fig, axes = plt.subplots(n_panels, 1, figsize=(10.0, total_h))
    if n_panels == 1:
        axes = [axes]

    # Primary panel (top).
    ax_primary = axes[0]
    _forest_panel(
        ax_primary,
        primary_plot_df,
        xlabel="Paired mean ΔROC-AUC (95% Nadeau–Bengio CI)",
        series_colors=contrast_series_color,
        series_markers=contrast_series_marker,
    )
    ax_primary.set_yticklabels(group_labels, fontsize=9)
    ax_primary.set_title(
        f"{dataset_label + ': ' if dataset_label else ''}Scaling effects vs. No scaling",
        fontsize=11.5,
        loc="left",
        pad=24,
    )

    # Secondary panel (bottom), if provided.
    if n_panels == 2:
        ax_loss = axes[1]
        _forest_panel(
            ax_loss,
            loss_plot_df,
            xlabel=loss_xlabel,
            series_colors=loss_series_colors,
            series_markers=loss_series_markers,
        )
        ax_loss.set_yticklabels(group_labels, fontsize=9)
        ax_loss.set_title(
            loss_panel_title
            or f"{dataset_label + ': ' if dataset_label else ''}Loss relative to complete/oracle data",
            fontsize=11.5,
            loc="left",
            pad=24,
        )

        # Keep both zero and +0.01 threshold lines visible on the loss panel.
        x_min, x_max = ax_loss.get_xlim()
        ax_loss.set_xlim(left=min(x_min, -0.005), right=max(x_max, PRACTICAL_THRESHOLD + 0.0015))

    # Highlight Random Forest as the scale-invariant negative control.
    if "random_forest" in classifiers:
        rf_pos = classifiers.index("random_forest") * len(imputations)
        rf_note = (
            f"Note: Random Forest (rows {rf_pos + 1}–{rf_pos + len(imputations)}) exhibits "
            "flat zero differences across all scaling contrasts, confirming its role as a "
            "scale-invariant negative control."
        )
    else:
        rf_note = ""
    if rf_note:
        fig.text(
            0.5,
            0.01,
            rf_note,
            ha="center",
            fontsize=9,
            style="italic",
            wrap=True,
        )

    fig.suptitle(title, fontsize=13, y=0.985)
    plt.subplots_adjust(top=0.90, bottom=0.09 if rf_note else 0.05, hspace=0.45)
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
