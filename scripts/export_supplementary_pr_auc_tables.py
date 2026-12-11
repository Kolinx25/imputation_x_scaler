"""Export Supplementary Tables S1 & S2 (PR-AUC by condition) for WBCD and Pima.

Reads the existing main experiment CSVs:
    results/wisconsin_mar20_all_classifiers.csv
    results/pima_mar20_all_classifiers.csv

Generates Table 3-formatted mean (SD) | Median [IQR] PR-AUC tables in:
    results/supplementary_tables/
        table_s1_wbcd_pr_auc_by_condition.csv
        table_s1_wbcd_pr_auc_by_condition.md
        table_s2_pima_pr_auc_by_condition.csv
        table_s2_pima_pr_auc_by_condition.md
        supplementary_pr_auc_tables.md

Replaces the old fixed-threshold F1-score tables with threshold-free
average_precision_score (PR-AUC), addressing Reviewer 5's metric comment.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reporting_utils import (
    build_table3_format,
    dataframe_to_markdown,
    summarize_condition_metric,
)

WBCD_CSV = PROJECT_ROOT / "results" / "wisconsin_mar20_all_classifiers.csv"
PIMA_CSV = PROJECT_ROOT / "results" / "pima_mar20_all_classifiers.csv"
OUT_DIR = PROJECT_ROOT / "results" / "supplementary_tables"


def export_dataset_pr_auc_table(
    csv_path: Path,
    out_csv: Path,
    out_md: Path,
    heading: str,
) -> pd.DataFrame:
    """Summarize PR-AUC per condition and export CSV + Markdown in Table 3 layout."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing experiment results file: {csv_path}")
    df = pd.read_csv(csv_path)
    if "pr_auc" not in df.columns:
        raise ValueError(f"Column 'pr_auc' not found in {csv_path}. Re-run the experiment script to generate PR-AUC.")

    summary = summarize_condition_metric(df, metric="pr_auc")
    table = build_table3_format(summary, metric="pr_auc")
    table.to_csv(out_csv, index=False)
    out_md.write_text(
        f"# {heading}\n\n" + dataframe_to_markdown(table) + "\n",
        encoding="utf-8",
    )
    return table


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    table_s1 = export_dataset_pr_auc_table(
        csv_path=WBCD_CSV,
        out_csv=OUT_DIR / "table_s1_wbcd_pr_auc_by_condition.csv",
        out_md=OUT_DIR / "table_s1_wbcd_pr_auc_by_condition.md",
        heading="Supplementary Table S1 (WBCD): Mean (SD) PR-AUC by Condition",
    )
    table_s2 = export_dataset_pr_auc_table(
        csv_path=PIMA_CSV,
        out_csv=OUT_DIR / "table_s2_pima_pr_auc_by_condition.csv",
        out_md=OUT_DIR / "table_s2_pima_pr_auc_by_condition.md",
        heading="Supplementary Table S2 (Pima): Mean (SD) PR-AUC by Condition",
    )

    combined_md = "\n".join([
        "# Supplementary Tables S1 & S2: PR-AUC by Condition",
        "",
        "Values are `mean (SD)` across n = 75 matched evaluation units "
        "(25 repeated 5-fold CV splits × 3 MAR masks, 20% target missingness). "
        "MICE uses M = 5 imputations with probability pooling before computing "
        "`sklearn.metrics.average_precision_score` (threshold-free PR-AUC).",
        "",
        "## Supplementary Table S1: Wisconsin Diagnostic Breast Cancer (WBCD)",
        "",
        dataframe_to_markdown(table_s1),
        "",
        "## Supplementary Table S2: Pima Indians Diabetes",
        "",
        dataframe_to_markdown(table_s2),
        "",
    ])
    (OUT_DIR / "supplementary_pr_auc_tables.md").write_text(combined_md, encoding="utf-8")
    print(f"Exported Supplementary Tables S1 & S2 (PR-AUC) to: {OUT_DIR}")


if __name__ == "__main__":
    main()
