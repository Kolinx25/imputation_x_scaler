"""Update calibration summary CSVs for the iterative_single condition.

Reads the standalone iterative_single result files:
    results/final_4imputation/item1_20pct/wisconsin_mar20_all_classifiers.csv
    results/final_4imputation/item1_20pct/pima_mar20_all_classifiers.csv

Aggregates calibration metrics (Brier score, log-loss, calibration slope/intercept)
for probability-emitting classifiers (logistic regression, random forest) and
writes the formatted summaries to:
    results/calibration_metrics/wbcd_calibration_summary_mar20.csv
    results/calibration_metrics/pima_calibration_summary_mar20.csv
    results/calibration_metrics/wbcd_calibration_summary.csv
    results/calibration_metrics/pima_calibration_summary.csv

Also copies these to the final_4imputation calibration_metrics folder.
"""

from __future__ import annotations

from pathlib import Path
from functools import reduce

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"
F4 = RESULTS / "final_4imputation" / "item1_20pct"
OUT = RESULTS / "calibration_metrics"
OUT.mkdir(parents=True, exist_ok=True)

CAL_METRICS = [
    "brier_score", "log_loss", "calibration_slope",
    "calibration_intercept", "calibration_intercept_fixed_slope",
]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    available = [m for m in CAL_METRICS if m in df.columns]
    if not available:
        raise ValueError("No calibration metric columns found in input.")
    # Keep only rows with at least one finite calibration metric.
    df = df.dropna(subset=available, how="all")
    summaries = []
    for metric in available:
        agg = (
            df.groupby(["classifier", "imputation", "scaling"], observed=True)[metric]
            .agg(["mean", "std", "median", lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
            .reset_index()
        )
        agg.columns = ["classifier", "imputation", "scaling",
                       f"{metric}_mean", f"{metric}_sd",
                       f"{metric}_median", f"{metric}_q1", f"{metric}_q3"]
        agg[f"{metric}_iqr"] = agg[f"{metric}_q3"] - agg[f"{metric}_q1"]
        agg[f"{metric}_formatted"] = [
            f"{m:.4f} ({s:.4f})"
            for m, s in zip(agg[f"{metric}_mean"], agg[f"{metric}_sd"])
        ]
        agg[f"{metric}_full"] = [
            f"{m:.4f} ({s:.4f}) | {med:.4f} [{iqr:.4f}]"
            for m, s, med, iqr in zip(
                agg[f"{metric}_mean"], agg[f"{metric}_sd"],
                agg[f"{metric}_median"], agg[f"{metric}_iqr"])
        ]
        summaries.append(agg)
    merged = reduce(lambda l, r: pd.merge(l, r, on=["classifier", "imputation", "scaling"], how="outer"), summaries)
    return merged


def merge_with_existing(new_summary: pd.DataFrame, existing_path: Path) -> pd.DataFrame:
    """Replace iterative_single rows in an existing summary; keep other imputations."""
    if not existing_path.exists():
        return new_summary
    existing = pd.read_csv(existing_path)
    existing = existing[existing["imputation"] != "iterative_single"]
    return pd.concat([existing, new_summary], ignore_index=True, sort=False)


def main() -> None:
    for name, src_path, out_prefix in [
        ("WBCD", F4 / "wisconsin_mar20_all_classifiers.csv", "wbcd_calibration_summary"),
        ("Pima", F4 / "pima_mar20_all_classifiers.csv", "pima_calibration_summary"),
    ]:
        df = pd.read_csv(src_path)
        new_summary = build_summary(df)
        for out_path in [
            OUT / f"{out_prefix}_mar20.csv",
            OUT / f"{out_prefix}.csv",
            F4 / "calibration_metrics" / f"{out_prefix}_mar20.csv",
            F4 / "calibration_metrics" / f"{out_prefix}.csv",
        ]:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            merged = merge_with_existing(new_summary, out_path)
            merged.to_csv(out_path, index=False)
        print(f"{name}: {len(new_summary)} new iterative_single calibration rows merged")


if __name__ == "__main__":
    main()
