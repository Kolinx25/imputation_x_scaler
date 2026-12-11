"""
Complete ROC-AUC analysis for the Wisconsin MAR missingness experiment.

Input:
    results/wisconsin_mar20_all_classifiers.csv

Outputs:
    results/analysis/
        factorial_wald_tests.csv
        factorial_coefficients.csv
        auc_condition_summary.csv
        paired_main_effects.csv
        paired_scaling_by_classifier.csv
        paired_imputation_by_classifier_scaling.csv
        robustness_by_repeat.csv
        robustness_by_mask_seed.csv
        robustness_key_contrasts.csv
        plots/*.png

Notes:
- Uses the existing model evaluation results; does not rerun model training.
- Joint factorial tests use a restricted wild cluster bootstrap (WCR) with
  Rademacher weights at the split level because the 27-parameter OLS model is
  estimated with only G=25 split clusters (CRV1 covariance is rank-deficient).
- Paired contrasts use the Nadeau & Bengio (2003) corrected resampled t-test,
  which accounts for overlap between training sets across CV splits.
- Repeat number is inferred from split order: splits 1-5 = repeat 1, 6-10 = repeat 2,
  ..., 21-25 = repeat 5. This assumes the experiment saved splits in that order.
"""

from pathlib import Path
import itertools
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import patsy
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import t as t_dist
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reporting_utils import (
    build_table3_format,
    dataframe_to_markdown,
    format_classifier_label,
    plot_condition_heatmaps,
    plot_scaling_lines,
    plot_scaling_paired_differences,
    resolve_classifier_order,
    summarize_condition_metric,
)

# ---------------------------- Configuration ----------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT = PROJECT_ROOT / "results" / "wisconsin_mar20_all_classifiers.csv"
OUT = PROJECT_ROOT / "results" / "analysis"
PLOT_DIR = OUT / "plots"
N_BOOT = 5000
BOOT_SEED = 20261021
N_FOLDS = 5

# Small-sample / overlapping-CV corrections
WCR_B = 9999
WCR_SEED = 20261021
NB_RHO = 0.25  # n_test / n_train for 5-fold CV
NB_DF = 25 - 1  # J - 1, where J = number of CV splits
T_975 = float(t_dist.ppf(0.975, NB_DF))

FACTORS = ["classifier", "imputation", "scaling"]
RNG = np.random.default_rng(BOOT_SEED)

# Oracle/complete baseline uses the same seeds as the original experiment.
MASTER_SEED = 2026
SEED_CV_ORACLE = MASTER_SEED + 2
SEED_MODEL_ORACLE = MASTER_SEED + 4


def load_wbcd_complete(path: Path):
    """Load the original complete WBCD data used to generate the MAR experiment."""
    ws = pd.read_csv(path, header=None)
    base_features = [
        "radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
    ]
    suffixes = ["mean", "se", "worst"]
    column_names = ["id", "diagnosis"] + [
        f"{feat}_{sfx}" for feat in base_features for sfx in suffixes
    ]
    ws.columns = column_names
    ws["diagnosis"] = ws["diagnosis"].map({"M": 1, "B": 0})
    ws = ws.drop(columns="id")
    X = ws.drop(columns="diagnosis")
    y = ws["diagnosis"]
    return X, y


def make_scaler(method: str):
    if method == "none":
        return None
    if method == "standard":
        return StandardScaler()
    if method == "robust":
        return RobustScaler()
    raise ValueError(f"Unknown scaling method: {method}")


def make_classifier(name: str):
    if name == "logistic_regression":
        return LogisticRegression(solver="liblinear", random_state=SEED_MODEL_ORACLE, max_iter=10000)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=SEED_MODEL_ORACLE, n_jobs=1)
    if name == "rbf_svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED_MODEL_ORACLE)
    raise ValueError(f"Unknown classifier: {name}")


def compute_oracle_auc_wbcd(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """ROC-AUC on the complete (unmasked) WBCD data for each split/classifier/scaling."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED_CV_ORACLE)
    splits = list(cv.split(X, y))
    records = []
    for split_number, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        for scaling in ["none", "standard", "robust"]:
            for clf_name in ["logistic_regression", "random_forest", "rbf_svm"]:
                scaler = make_scaler(scaling)
                Xt = X_train if scaler is None else scaler.fit_transform(X_train)
                Xv = X_val if scaler is None else scaler.transform(X_val)
                model = make_classifier(clf_name)
                model.fit(Xt, y_train)
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(Xv)[:, 1]
                else:
                    scores = model.decision_function(Xv)
                records.append({
                    "split": split_number,
                    "classifier": clf_name,
                    "scaling": scaling,
                    "auc_oracle": roc_auc_score(y_val, scores),
                })
    return pd.DataFrame(records)

# ---------------------------- Load/check data ---------------------------

if not INPUT.exists():
    raise FileNotFoundError(
        f"Cannot find {INPUT.resolve()}. Run this script from the project "
        "root containing the results folder."
    )

OUT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

required = {
    "split", "mask_id", "mask_seed", "unit_id",
    "imputation", "scaling", "classifier", "auc"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

if df["auc"].isna().any():
    raise ValueError("AUC contains missing values; investigate before analysis.")

expected_conditions = (
    df["classifier"].nunique()
    * df["imputation"].nunique()
    * df["scaling"].nunique()
)
unit_counts = df.groupby("unit_id").size()
if not unit_counts.eq(expected_conditions).all():
    raise ValueError(
        "Not every unit has all factor combinations. "
        f"Expected {expected_conditions} rows/unit; observed counts: "
        f"{unit_counts.value_counts().to_dict()}"
    )

# Assumes splits 1-25 were stored in repeat-major order, five folds per repeat.
df["repeat"] = ((df["split"].astype(int) - 1) // N_FOLDS) + 1
df["fold"] = ((df["split"].astype(int) - 1) % N_FOLDS) + 1

print(f"Loaded: {INPUT}")
print(f"Rows: {len(df)} | units: {df['unit_id'].nunique()} | splits: {df['split'].nunique()}")
print(f"Factor combinations per unit: {expected_conditions}")
print("Levels:", {c: sorted(df[c].astype(str).unique()) for c in FACTORS})

# ---------------------------- Correction helpers ----------------------------


def wild_cluster_bootstrap_f_table(
    data: pd.DataFrame,
    formula: str,
    split_col: str = "split",
    y_col: str = "auc",
    B: int = WCR_B,
    seed: int = WCR_SEED,
) -> pd.DataFrame:
    """
    Restricted wild cluster bootstrap (Rademacher weights at split level) for
    every main effect and interaction term in a sum-coded factorial OLS model.
    Returns a table with OLS F-statistic, df, and WCR p-value per term.
    """
    y, X = patsy.dmatrices(formula, data, return_type="dataframe")
    splits = data[split_col].to_numpy()
    y_arr = y.iloc[:, 0].to_numpy(dtype=float)
    X_arr = X.to_numpy(dtype=float)
    n, p_full = X_arr.shape
    design_info = X.design_info

    P_full = np.linalg.pinv(X_arr)
    resid_full = y_arr - X_arr @ (P_full @ y_arr)
    ssr_full = float(np.sum(resid_full ** 2))
    df_resid = n - p_full

    unique_splits = np.unique(splits)
    split_to_idx = {s: i for i, s in enumerate(unique_splits)}
    split_idx = np.vectorize(split_to_idx.get)(splits)
    G = len(unique_splits)

    rng = np.random.default_rng(seed)
    rows = []
    terms = [t for t in design_info.term_name_slices if t != "Intercept"]

    for term in terms:
        cols = X.columns[design_info.term_name_slices[term]].tolist()
        q = len(cols)
        X_r = X.drop(columns=cols).to_numpy(dtype=float)
        P_r = np.linalg.pinv(X_r)
        beta_r = P_r @ y_arr
        y_hat0 = X_r @ beta_r
        e0 = y_arr - y_hat0
        ssr_r = float(np.sum(e0 ** 2))
        f_obs = max(ssr_r - ssr_full, 0.0) / q / (ssr_full / df_resid)

        f_boot = np.empty(B)
        for b in range(B):
            w = rng.choice(np.array([-1.0, 1.0]), size=G)
            w_row = w[split_idx]
            y_star = y_hat0 + w_row * e0
            resid_full_b = y_star - X_arr @ (P_full @ y_star)
            ssr_full_b = float(np.sum(resid_full_b ** 2))
            resid_r_b = y_star - X_r @ (P_r @ y_star)
            ssr_r_b = float(np.sum(resid_r_b ** 2))
            f_boot[b] = max(ssr_r_b - ssr_full_b, 0.0) / q / (ssr_full_b / df_resid)

        p_wcb = float((1 + np.sum(f_boot >= f_obs)) / (B + 1))
        rows.append({"term": term, "df": q, "f_stat": f_obs, "p_wcb": p_wcb})

    return pd.DataFrame(rows)


def nadeau_bengio_stats(differences: np.ndarray, rho: float = NB_RHO) -> dict | None:
    """Nadeau & Bengio (2003) corrected resampled t-test for CV split differences."""
    diffs = np.asarray(differences, dtype=float)
    J = diffs.shape[0]
    if J < 2:
        return None
    dbar = float(diffs.mean())
    var = float(diffs.var(ddof=1))
    se = float(np.sqrt((1.0 / J + rho) * var))
    t_stat = dbar / se if se > 1e-12 else 0.0
    df = J - 1
    p_value = float(2 * t_dist.sf(abs(t_stat), df=df))
    ci_lower = float(dbar - t_dist.ppf(0.975, df) * se)
    ci_upper = float(dbar + t_dist.ppf(0.975, df) * se)
    return {
        "mean_auc_difference": dbar,
        "se_nb": se,
        "t_nb": t_stat,
        "df": df,
        "p_nb": p_value,
        "ci95_lower_nb": ci_lower,
        "ci95_upper_nb": ci_upper,
    }


#  Step 1: factorial AUC analysis

# Full factorial OLS with sum coding; cluster-robust covariance by split.
formula = (
    "auc ~ C(classifier, Sum) * "
    "C(imputation, Sum) * "
    "C(scaling, Sum)"
)
fit = smf.ols(formula, data=df).fit(
    cov_type="cluster",
    cov_kwds={"groups": df["split"], "use_correction": True}
)

(OUT / "factorial_model_summary.txt").write_text(
    fit.summary().as_text(), encoding="utf-8"
)

# Wild cluster bootstrap joint tests (Reviewer 2 small-sample correction).
wcb_table = wild_cluster_bootstrap_f_table(df, formula, B=WCR_B, seed=WCR_SEED)

# Retain the original CRV1 p-values only as a reference comparison.
old_wald = fit.wald_test_terms(skip_single=False)
old_p = old_wald.table["pvalue"].to_dict()
wcb_table["p_crv1"] = wcb_table["term"].map(old_p)
wcb_table = wcb_table[["term", "df", "f_stat", "p_wcb", "p_crv1"]]
wcb_table.to_csv(OUT / "factorial_wald_tests.csv", index=False)

coef_ci = fit.conf_int()
coef = pd.DataFrame({
    "term": fit.params.index,
    "estimate": fit.params.values,
    "cluster_robust_se": fit.bse.values,
    "ci95_lower": coef_ci[0].values,
    "ci95_upper": coef_ci[1].values,
    "p_value": fit.pvalues.values,
})
coef.to_csv(OUT / "factorial_coefficients.csv", index=False)

cell_summary = summarize_condition_metric(df, metric="auc", factors=FACTORS)
cell_summary.to_csv(OUT / "auc_condition_summary.csv", index=False)

table3_wbcd = build_table3_format(cell_summary, metric="auc")
table3_wbcd.to_csv(OUT / "table3_wbcd_auc_by_condition.csv", index=False)
(OUT / "table3_wbcd_auc_by_condition.md").write_text(
    "# Table 3 (WBCD): Mean (SD) ROC-AUC by Condition\n\n"
    + dataframe_to_markdown(table3_wbcd)
    + "\n",
    encoding="utf-8",
)

# Full format: Mean (SD) | Median [IQR] — for transparency of heavy-tailed cells.
table3_wbcd_full = build_table3_format(cell_summary, metric="auc", full=True)
table3_wbcd_full.to_csv(OUT / "table3_wbcd_auc_full.csv", index=False)
(OUT / "table3_wbcd_auc_full.md").write_text(
    "# Table 3 (WBCD): Mean (SD) | Median [IQR] ROC-AUC by Condition\n\n"
    + dataframe_to_markdown(table3_wbcd_full)
    + "\n",
    encoding="utf-8",
)

if "pr_auc" in df.columns:
    supp_dir = PROJECT_ROOT / "results" / "supplementary_tables"
    supp_dir.mkdir(parents=True, exist_ok=True)
    prauc_summary_wbcd = summarize_condition_metric(df, metric="pr_auc", factors=FACTORS)
    table_s1 = build_table3_format(prauc_summary_wbcd, metric="pr_auc")
    table_s1.to_csv(supp_dir / "table_s1_wbcd_pr_auc_by_condition.csv", index=False)
    (supp_dir / "table_s1_wbcd_pr_auc_by_condition.md").write_text(
        "# Supplementary Table S1 (WBCD): Mean (SD) PR-AUC by Condition\n\n"
        + dataframe_to_markdown(table_s1)
        + "\n",
        encoding="utf-8",
    )
    # Full format.
    table_s1_full = build_table3_format(prauc_summary_wbcd, metric="pr_auc", full=True)
    table_s1_full.to_csv(supp_dir / "table_s1_wbcd_pr_auc_full.csv", index=False)
    (supp_dir / "table_s1_wbcd_pr_auc_full.md").write_text(
        "# Supplementary Table S1 (WBCD): Mean (SD) | Median [IQR] PR-AUC by Condition\n\n"
        + dataframe_to_markdown(table_s1_full)
        + "\n",
        encoding="utf-8",
    )

print("\nSTEP 1: Joint factorial tests (wild cluster bootstrap)")
print(wcb_table.to_string(index=False))
print("\nTop AUC condition means:")
print(cell_summary.head(10).to_string(index=False))

#  Step 2: paired contrasts + uncertainty 

def unit_level_means(data, factor, extra_grouping=None):
    """
    Mean AUC per matched unit and requested factor level.
    Other factors are averaged over. extra_grouping preserves subgroup analyses.
    """
    extra_grouping = list(extra_grouping or [])
    group_cols = ["split", "unit_id"] + extra_grouping + [factor]
    return (
        data.groupby(group_cols, observed=True)["auc"]
            .mean()
            .reset_index()
    )

def contrast_table(data, factor, extra_grouping=None, baseline=None):
    """
    Pairwise level contrasts, matched within unit.

    Inference uses the Nadeau & Bengio (2003) corrected resampled t-test to
    account for overlap between CV training sets. Positive differences favour
    level_a (or the non-baseline level when ``baseline`` is supplied).

    Parameters
    ----------
    baseline : str | None
        If provided, only contrasts of ``level - baseline`` are computed.
        This is used for Fig. 3 / 7 scaling effects, where the reference is
        ``none`` and the rendered contrasts are ``standard - none`` and
        ``robust - none``.
    """
    extra_grouping = list(extra_grouping or [])
    means = unit_level_means(data, factor, extra_grouping)
    level_list = sorted(means[factor].astype(str).unique())
    outputs = []

    if baseline is not None and baseline in level_list:
        pairs = [(level, baseline) for level in level_list if level != baseline]
    else:
        pairs = list(itertools.combinations(level_list, 2))

    for a, b in pairs:
        sub = means[means[factor].astype(str).isin([a, b])]
        idx_cols = ["split", "unit_id"] + extra_grouping
        wide = sub.pivot(index=idx_cols, columns=factor, values="auc").reset_index()
        if a not in wide.columns or b not in wide.columns:
            continue
        wide["difference"] = wide[a] - wide[b]

        group_iter = (
            wide.groupby(extra_grouping, observed=True, dropna=False)
            if extra_grouping else [((), wide)]
        )

        for group_key, g in group_iter:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            # Average the three mask units within each split first.
            split_diffs = g.groupby("split")["difference"].mean().dropna()
            vals = split_diffs.to_numpy()
            if len(vals) < 2:
                continue

            nb = nadeau_bengio_stats(vals)
            if nb is None:
                continue

            row = {
                "factor": factor,
                "level_a": a,
                "level_b": b,
                "contrast": f"{a} - {b}",
                "n_splits": int(len(vals)),
                **nb,
            }
            row.update(dict(zip(extra_grouping, group_key)))
            outputs.append(row)

    result = pd.DataFrame(outputs)
    if not result.empty:
        result["holm_p_nb"] = multipletests(result["p_nb"], method="holm")[1]
    return result

paired_main = pd.concat(
    [contrast_table(df, factor) for factor in FACTORS],
    ignore_index=True
)
paired_main.to_csv(OUT / "paired_main_effects.csv", index=False)

paired_scaling = contrast_table(
    df, "scaling", extra_grouping=["classifier"], baseline="none"
)
paired_scaling.to_csv(OUT / "paired_scaling_by_classifier.csv", index=False)

paired_scaling_by_imputation = contrast_table(
    df, "scaling", extra_grouping=["classifier", "imputation"], baseline="none"
)
paired_scaling_by_imputation.to_csv(
    OUT / "paired_scaling_by_classifier_imputation.csv", index=False
)

paired_imputation = contrast_table(
    df, "imputation", extra_grouping=["classifier", "scaling"]
)
paired_imputation.to_csv(
    OUT / "paired_imputation_by_classifier_scaling.csv", index=False
)

# Complete/oracle baseline for secondary loss panel.
X_wbcd, y_wbcd = load_wbcd_complete(PROJECT_ROOT / "data" / "raw" / "wdbc.data")
oracle_wbcd = compute_oracle_auc_wbcd(X_wbcd, y_wbcd)
df_loss = df.merge(oracle_wbcd, on=["split", "classifier", "scaling"], how="left")
df_loss["auc_loss"] = df_loss["auc_oracle"] - df_loss["auc"]
loss_split_wbcd = (
    df_loss.groupby(["split", "classifier", "imputation"], observed=True)["auc_loss"]
    .mean()
    .reset_index()
)
loss_rows_wbcd = []
for (clf, imp), g in loss_split_wbcd.groupby(["classifier", "imputation"], observed=True):
    vals = g.groupby("split")["auc_loss"].mean().sort_index().to_numpy()
    if len(vals) < 2:
        continue
    nb = nadeau_bengio_stats(vals)
    if nb is None:
        continue
    row = {"classifier": clf, "imputation": imp, **nb}
    loss_rows_wbcd.append(row)
loss_wbcd_df = pd.DataFrame(loss_rows_wbcd)
if not loss_wbcd_df.empty:
    loss_wbcd_df.to_csv(OUT / "discrimination_loss_vs_oracle.csv", index=False)

print("\nSTEP 2: Paired main-effect comparisons")
print(paired_main.to_string(index=False))
print("\nSTEP 2: Scaling contrasts within classifier")
print(paired_scaling.to_string(index=False))
print("\nSTEP 2: Scaling contrasts within classifier × imputation")
print(paired_scaling_by_imputation.to_string(index=False))

#  Step 3: plots

# Fig. 3: paired-difference forest plot for scaling effects + optional oracle-loss panel.
# Does NOT show raw cell means; those are reserved for Fig. 4.
if not paired_scaling_by_imputation.empty:
    plot_scaling_paired_differences(
        paired_scaling_by_imputation,
        loss_df=loss_wbcd_df if not loss_wbcd_df.empty else None,
        out_path=PLOT_DIR / "fig3_scaling_paired_differences.png",
        title="WBCD: Scaling effects and complete-data oracle loss",
        dataset_label="WBCD",
    )

# Keep the original mean±SD line plot available as a supplementary figure.
plot_scaling_lines(
    df,
    out_path=PLOT_DIR / "supp_scaling_mean_sd_lines.png",
    title="WBCD: ROC-AUC by scaling, classifier, and imputation (mean ± SD)",
    ylabel="ROC-AUC (mean ± SD across evaluations)",
)

# Fig. 4: 3×3 heatmap of cell means per classifier from shared summary.
plot_condition_heatmaps(
    cell_summary,
    out_path=PLOT_DIR / "auc_condition_heatmaps.png",
    title="Mean ROC-AUC across all matched evaluation units",
    metric="auc",
)

# Supplementary: distribution of AUC across all condition evaluations by classifier.
classifiers = resolve_classifier_order(df["classifier"].unique())
fig, ax = plt.subplots(figsize=(8, 5))
box_data = [df.loc[df["classifier"] == c, "auc"].to_numpy() for c in classifiers]
ax.boxplot(
    box_data,
    tick_labels=[format_classifier_label(c) for c in classifiers],
    showfliers=False,
)
ax.set_ylabel("ROC-AUC")
ax.set_title("ROC-AUC distributions by classifier (all conditions)")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(PLOT_DIR / "auc_distributions_by_classifier.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nSTEP 3: Plots saved in {PLOT_DIR.resolve()}")

# ---------------- Step 4: robustness across repeats/masks ---------------

def summarize_group(group, group_name):
    means = (
        group.groupby(FACTORS, observed=True)["auc"]
             .mean()
             .reset_index()
             .sort_values("auc", ascending=False)
    )
    best = means.iloc[0]
    return {
        group_name: group[group_name].iloc[0],
        "n_evaluations": len(group),
        "best_classifier": best["classifier"],
        "best_imputation": best["imputation"],
        "best_scaling": best["scaling"],
        "best_mean_auc": float(best["auc"]),
        "worst_mean_auc": float(means.iloc[-1]["auc"]),
        "best_minus_worst_auc": float(best["auc"] - means.iloc[-1]["auc"]),
    }

repeat_rows = [
    summarize_group(g, "repeat")
    for _, g in df.groupby("repeat", observed=True)
]
repeat_summary = pd.DataFrame(repeat_rows)
repeat_summary.to_csv(OUT / "robustness_by_repeat.csv", index=False)

mask_rows = []
for seed, g in df.groupby("mask_seed", observed=True):
    row = summarize_group(g, "mask_seed")
    row["mask_seed"] = seed
    mask_rows.append(row)
mask_summary = pd.DataFrame(mask_rows)
mask_summary.to_csv(OUT / "robustness_by_mask_seed.csv", index=False)

# Track three useful contrasts across repeat and mask seed:
# standard vs none for SVM; standard vs none for logistic regression;
# Iterative-Bayesian single imputation vs mean averaged over all classifier/scaling conditions.
key_contrasts = []

contrast_specs = [
    ("scaling", "standard", "none", {"classifier": "rbf_svm"}),
    ("scaling", "standard", "none", {"classifier": "logistic_regression"}),
    ("imputation", "mice", "mean", {}),
]

for factor, a, b, filters in contrast_specs:
    for axis in ["repeat", "mask_seed"]:
        for value, group in df.groupby(axis, observed=True):
            for col, wanted in filters.items():
                group = group[group[col] == wanted]

            means = unit_level_means(group, factor)
            wide = means.pivot(index=["split", "unit_id"], columns=factor, values="auc")
            if a not in wide.columns or b not in wide.columns:
                continue
            diff = wide[a] - wide[b]
            per_split = diff.groupby(level="split").mean()
            key_contrasts.append({
                "contrast": f"{a} - {b}",
                "factor": factor,
                "subgroup_filter": str(filters),
                "group_axis": axis,
                "group_value": value,
                "mean_auc_difference": float(per_split.mean()),
                "n_splits": int(per_split.size),
                "direction": "positive" if per_split.mean() > 0 else
                             ("negative" if per_split.mean() < 0 else "zero")
            })

key_contrasts_df = pd.DataFrame(key_contrasts)
key_contrasts_df.to_csv(OUT / "robustness_key_contrasts.csv", index=False)

print("\nSTEP 4: Best/worst conditions by CV repeat")
print(repeat_summary.to_string(index=False))
print("\nSTEP 4: Best/worst conditions by mask seed")
print(mask_summary.to_string(index=False))
print("\nSTEP 4: Key contrast direction by repeat/mask seed")
print(key_contrasts_df.to_string(index=False))

# Human-readable run report.
report = [
    "ROC-AUC analysis completed.",
    f"Input: {INPUT}",
    f"Rows: {len(df)}",
    f"Units: {df['unit_id'].nunique()}",
    f"Splits: {df['split'].nunique()}",
    "",
    "Interpretation cautions:",
    "- Joint factorial tests use a restricted wild cluster bootstrap (Rademacher",
    "  weights at the split level, B=9999, seed=20261021).",
    "- Paired contrasts use the Nadeau & Bengio (2003) corrected resampled t-test",
    "  (rho = n_test/n_train = 0.25 for 5-fold CV; df = 24).",
    "- There are only 25 split clusters, and CV training sets overlap across splits;",
    "  corrected p-values are still best treated as supportive, not definitive.",
    "- Repeat mapping assumes splits were stored as five consecutive folds per repeat.",
    "- Mask-seed analyses are descriptive robustness checks, not independent validation.",
]
(OUT / "README_analysis.txt").write_text("\n".join(report), encoding="utf-8")

print("\nAll analysis outputs saved under:", OUT.resolve())
