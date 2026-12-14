"""Update only the iterative_single rows in the existing PR-AUC supplementary tables.

Reads the standalone iterative_single result files and recomputes PR-AUC summaries
for that condition, then replaces the corresponding rows in the existing
results/supplementary_tables/table_s1_wbcd_pr_auc_by_condition.csv and
table_s2_pima_pr_auc_by_condition.csv files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from reporting_utils import build_table3_format, dataframe_to_markdown, summarize_condition_metric

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUPP = PROJECT_ROOT / "results" / "supplementary_tables"
F4 = PROJECT_ROOT / "results" / "final_4imputation" / "item1_20pct"


def update_pr_auc_table(csv_path: Path, src_path: Path) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(src_path)
    if "pr_auc" not in df.columns:
        raise ValueError(f"No pr_auc in {src_path}")
    summary = summarize_condition_metric(df, metric="pr_auc")
    full = "_full" in csv_path.name
    new_table = build_table3_format(summary, metric="pr_auc", full=full)

    existing = pd.read_csv(csv_path)
    # Replace rows where Imputation == "Single iterative".
    existing = existing[existing["Imputation"] != "Single iterative"]
    combined = pd.concat([existing, new_table[new_table["Imputation"] == "Single iterative"]], ignore_index=True)

    # Preserve canonical row order.
    clf_order = ["Logistic regression", "Random forest", "RBF-SVM"]
    imp_order = ["Mean", "Median", "Single iterative", "MICE"]
    combined["_clf_idx"] = combined["Classifier"].apply(lambda x: clf_order.index(x))
    combined["_imp_idx"] = combined["Imputation"].apply(lambda x: imp_order.index(x))
    combined = combined.sort_values(["_clf_idx", "_imp_idx"]).drop(columns=["_clf_idx", "_imp_idx"]).reset_index(drop=True)

    combined.to_csv(csv_path, index=False)
    md_path = csv_path.with_suffix(".md")
    md_path.write_text(
        md_path.read_text(encoding="utf-8").split("\n\n")[0] + "\n\n" +
        dataframe_to_markdown(combined) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    for csv_name in ["table_s1_wbcd_pr_auc_by_condition.csv", "table_s1_wbcd_pr_auc_full.csv"]:
        update_pr_auc_table(SUPP / csv_name, F4 / "wisconsin_mar20_all_classifiers.csv")
    for csv_name in ["table_s2_pima_pr_auc_by_condition.csv", "table_s2_pima_pr_auc_full.csv"]:
        update_pr_auc_table(SUPP / csv_name, F4 / "pima_mar20_all_classifiers.csv")
    print("PR-AUC supplementary tables updated for iterative_single.")


if __name__ == "__main__":
    main()
