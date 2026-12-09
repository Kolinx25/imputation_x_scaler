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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import patsy
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import t as t_dist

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

cell_summary = (
    df.groupby(FACTORS, observed=True)["auc"]
      .agg(mean_auc="mean", sd_auc="std", median_auc="median", n="size")
      .reset_index()
      .sort_values("mean_auc", ascending=False)
)
cell_summary.to_csv(OUT / "auc_condition_summary.csv", index=False)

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

def contrast_table(data, factor, extra_grouping=None):
    """
    Pairwise level contrasts, matched within unit.

    Inference uses the Nadeau & Bengio (2003) corrected resampled t-test to
    account for overlap between CV training sets. Positive differences favour
    level_a.
    """
    extra_grouping = list(extra_grouping or [])
    means = unit_level_means(data, factor, extra_grouping)
    level_list = sorted(means[factor].astype(str).unique())
    outputs = []

    for a, b in itertools.combinations(level_list, 2):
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
    df, "scaling", extra_grouping=["classifier"]
)
paired_scaling.to_csv(OUT / "paired_scaling_by_classifier.csv", index=False)

paired_imputation = contrast_table(
    df, "imputation", extra_grouping=["classifier", "scaling"]
)
paired_imputation.to_csv(
    OUT / "paired_imputation_by_classifier_scaling.csv", index=False
)

print("\nSTEP 2: Paired main-effect comparisons")
print(paired_main.to_string(index=False))
print("\nSTEP 2: Scaling contrasts within classifier")
print(paired_scaling.to_string(index=False))

#  Step 3: plots 

# Plot 1: mean AUC by scaling, separate panel per classifier, line per imputation.
classifiers = sorted(df["classifier"].unique())
fig, axes = plt.subplots(1, len(classifiers), figsize=(5.2 * len(classifiers), 4.5),
                         sharey=True)
if len(classifiers) == 1:
    axes = [axes]

scaling_order = [x for x in ["none", "robust", "standard"] if x in set(df["scaling"])]
imputation_order = [x for x in ["mean", "median", "mice"] if x in set(df["imputation"])]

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
            label=imp
        )
    ax.set_title(clf.replace("_", " "))
    ax.set_xticks(np.arange(len(scaling_order)), scaling_order, rotation=20)
    ax.set_xlabel("Scaling")
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("ROC-AUC (mean ± SD across evaluations)")
axes[-1].legend(title="Imputation", bbox_to_anchor=(1.02, 1), loc="upper left")
fig.suptitle("ROC-AUC by scaling, classifier, and imputation")
fig.tight_layout()
fig.savefig(PLOT_DIR / "auc_scaling_classifier_imputation.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Plot 2: 3x3 heatmap of cell means per classifier.
fig, axes = plt.subplots(1, len(classifiers), figsize=(5.2 * len(classifiers), 4.8),
                         sharey=True)
if len(classifiers) == 1:
    axes = [axes]
all_means = cell_summary["mean_auc"]
vmin, vmax = float(all_means.min()), float(all_means.max())

for ax, clf in zip(axes, classifiers):
    sub = cell_summary[cell_summary["classifier"] == clf]
    matrix = (
        sub.pivot(index="imputation", columns="scaling", values="mean_auc")
           .reindex(index=imputation_order, columns=scaling_order)
    )
    im = ax.imshow(matrix.values, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_title(clf.replace("_", " "))
    ax.set_xticks(range(len(scaling_order)), scaling_order, rotation=25)
    ax.set_yticks(range(len(imputation_order)), imputation_order)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.iloc[i, j]:.4f}", ha="center", va="center", fontsize=9)
    ax.set_xlabel("Scaling")
axes[0].set_ylabel("Imputation")
fig.colorbar(im, ax=axes, label="Mean ROC-AUC", shrink=0.8)
fig.suptitle("Mean ROC-AUC across all matched evaluation units")
fig.tight_layout()
fig.savefig(PLOT_DIR / "auc_condition_heatmaps.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Plot 3: distribution of AUC across all condition evaluations by classifier.
fig, ax = plt.subplots(figsize=(8, 5))
box_data = [df.loc[df["classifier"] == c, "auc"].to_numpy() for c in classifiers]
ax.boxplot(box_data, tick_labels=[c.replace("_", " ") for c in classifiers], showfliers=False)
ax.set_ylabel("ROC-AUC")
ax.set_title("ROC-AUC distributions by classifier (all conditions)")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(PLOT_DIR / "auc_distributions_by_classifier.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Plot 4: paired effect plot for scaling by classifier.
if not paired_scaling.empty:
    p = paired_scaling.copy()
    p["label"] = p["classifier"].astype(str) + ": " + p["contrast"]
    p = p.sort_values(["classifier", "contrast"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.45 * len(p))))
    y = np.arange(len(p))
    x = p["mean_auc_difference"].to_numpy()
    low = x - p["ci95_lower_nb"].to_numpy()
    high = p["ci95_upper_nb"].to_numpy() - x
    ax.errorbar(x, y, xerr=np.vstack([low, high]), fmt="o", capsize=3)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Paired mean ROC-AUC difference (first level − second level)")
    ax.set_title("Scaling contrasts within classifier (95% Nadeau–Bengio intervals)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "paired_scaling_effects.png", dpi=200, bbox_inches="tight")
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
