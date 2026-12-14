"""
Multi-rate MAR factorial experiment — Wisconsin Diagnostic Breast Cancer (WBCD).

Runs the full imputation × scaling × classifier factorial design at three
simulated MAR missingness rates (5 %, 10 %, 20 %) using identical 25 CV
splits (seed 2028) and 3 MAR mask seeds (3001–3003) across all rates.

Design per rate:
    4 imputations (mean, median, iterative_single, mice m=5)
    × 3 scalings (none, standard, robust)
    × 3 classifiers (logistic_regression, random_forest, rbf_svm)
    = 108 conditions per split-mask unit
    × 75 units = 8100 evaluations per rate
    → 24 300 total across 3 rates

Parallelization:
    Split-mask units within each rate are dispatched via joblib.Parallel(n_jobs=-1).
    Each worker processes one unit independently (all imputations × scalings × classifiers).

Outputs (results/multi_rate_mar/wbcd/):
    wisconsin_mar{rate_pct}_all_classifiers.csv   — raw results per rate
    imputation_accuracy_mar{rate_pct}.csv            — imputation RMSE/NRMSE per rate
    robust_scaler_zero_iqr_mar{rate_pct}.csv         — zero-IQR audit per rate
    multi_rate_summary.csv                          — cross-rate comparison table

The 20 % results are ALSO copied to results/wisconsin_mar20_all_classifiers.csv
for backward compatibility with existing analysis scripts.
"""

from __future__ import annotations

from pathlib import Path
import warnings
import time
from functools import reduce

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(SCRIPT_DIR))

from calibration_metrics import compute_classification_metrics

warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================================
# CONFIGURATION
# =====================================================================
MASTER_SEED = 2026
SEED_SPLIT = MASTER_SEED + 0
SEED_MISSING = MASTER_SEED + 1
SEED_CV = MASTER_SEED + 2
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4

MAR_RATES = [0.05, 0.10, 0.20]
MAR_DRIVER = "radius_mean"
MAR_BETA = 0.8
N_INCOMPLETE_PREDICTORS = 10
MASK_SEEDS = [3001, 3002, 3003]
N_MICE_IMPUTATIONS = 5
N_JOBS = -1  # parallelize across all CPU cores

IMPUTATIONS = ["mean", "median", "iterative_single", "mice"]
SCALINGS = ["none", "standard", "robust"]
CLASSIFIERS = ["logistic_regression", "random_forest", "rbf_svm"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MULTI_RATE_DIR = RESULTS_DIR / "multi_rate_mar" / "wbcd"
MULTI_RATE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# LOAD DATA
# =====================================================================
ws_data = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "wdbc.data", header=None)

base_features = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
suffixes = ["mean", "se", "worst"]
column_names = ["id", "diagnosis"] + [
    f"{feat}_{sfx}" for feat in base_features for sfx in suffixes
]
ws_data.columns = column_names
ws_data["diagnosis"] = ws_data["diagnosis"].map({"M": 1, "B": 0})
ws_data = ws_data.drop(columns="id")

X = ws_data.drop(columns="diagnosis")
y = ws_data["diagnosis"]

print("=" * 72)
print("WBCD MULTI-RATE MAR FACTORIAL EXPERIMENT")
print("=" * 72)
print(f"Dataset: {X.shape[0]} rows × {X.shape[1]} features")
print(f"MAR rates: {MAR_RATES}")
print(f"Imputations: {IMPUTATIONS}")
print(f"Scalings: {SCALINGS}")
print(f"Classifiers: {CLASSIFIERS}")
print(f"Conditions per rate: {len(IMPUTATIONS)}×{len(SCALINGS)}×{len(CLASSIFIERS)} = {len(IMPUTATIONS)*len(SCALINGS)*len(CLASSIFIERS)}")
print()

# =====================================================================
# CV SETUP (shared across all rates)
# =====================================================================
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED_CV)
cv_splits = list(cv.split(X, y))
print(f"CV splits: {len(cv_splits)}")

# Predictors subject to simulated missingness (fixed once).
missingness_targets = [c for c in X.columns if c != MAR_DRIVER]
rng_targets = np.random.default_rng(SEED_MISSING)
incomplete_predictors = sorted(
    rng_targets.choice(missingness_targets, size=N_INCOMPLETE_PREDICTORS, replace=False).tolist()
)
print("Missingness targets:", incomplete_predictors)


# =====================================================================
# HELPERS (pure functions, safe for pickling in joblib)
# =====================================================================
def standardize_driver(train_d, val_d):
    m, s = train_d.mean(), train_d.std(ddof=1)
    if not np.isfinite(s) or s == 0:
        raise ValueError("MAR driver has zero or invalid SD.")
    return (train_d - m) / s, (val_d - m) / s


def calibrate_intercept(z, beta, target):
    return brentq(lambda a: float(expit(a + beta * np.asarray(z)).mean() - target), -30, 30)


def generate_mask(index, probs, cols, seed):
    rng = np.random.default_rng(seed)
    p = np.tile(np.asarray(probs)[:, None], (1, len(cols)))
    return pd.DataFrame(rng.random(p.shape) < p, index=index, columns=cols)


def apply_miss(X_part, mask):
    out = X_part.copy()
    for c in mask.columns:
        out.loc[mask[c], c] = np.nan
    return out


def make_imputer(method):
    if method == "mean":
        return SimpleImputer(strategy="mean")
    if method == "median":
        return SimpleImputer(strategy="median")
    if method == "iterative_single":
        return IterativeImputer(
            random_state=SEED_IMPUTE,
            max_iter=40,
            tol=1e-3,
            sample_posterior=False,
            initial_strategy="median",
        )
    if method == "mice":
        return None
    raise ValueError(f"Unknown imputation: {method}")


def make_mice_imputers(n):
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=40,
            tol=1e-3,
            sample_posterior=True,
            initial_strategy="median",
        )
        for m in range(n)
    ]


def make_scaler(method):
    if method == "none":
        return None
    if method == "standard":
        return StandardScaler()
    if method == "robust":
        return RobustScaler()
    raise ValueError(f"Unknown scaler: {method}")


def make_classifier(name):
    if name == "logistic_regression":
        return LogisticRegression(solver="liblinear", random_state=SEED_MODEL, max_iter=10000)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=SEED_MODEL, n_jobs=1)
    if name == "rbf_svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED_MODEL)
    raise ValueError(f"Unknown classifier: {name}")


def evaluate_imputation_accuracy(X_val_imp, X_val_gt, val_mask, features, X_train):
    """Per-feature RMSE/MAE/NRMSE on artificially masked validation cells."""
    records = []
    for j, feat in enumerate(features):
        gt = X_val_gt[feat].to_numpy(dtype=float)
        imp = X_val_imp[:, j]
        midx = np.where(val_mask[feat].to_numpy())[0] if feat in val_mask.columns else np.arange(len(gt))
        if len(midx) == 0:
            continue
        g, i = gt[midx], imp[midx]
        err = i - g
        rmse = float(np.sqrt((err ** 2).mean()))
        tsd = float(X_train[feat].std(ddof=1))
        records.append({
            "feature": feat, "n_masked": len(midx),
            "rmse": round(rmse, 6),
            "nrmse": round(rmse / tsd if tsd > 1e-12 else np.nan, 6),
        })
    return records


def audit_zero_iqr(scaler, X_imp, features):
    """Check which features have IQR ≈ 0 after imputation."""
    records = []
    for j, feat in enumerate(features):
        col = X_imp[:, j]
        q1, q3 = np.percentile(col, [25, 75])
        iqr_val = q3 - q1
        records.append({
            "feature": feat,
            "iqr": round(float(iqr_val), 6),
            "zero_iqr": bool(abs(iqr_val) < 1e-12),
            "scale_used": round(float(scaler.scale_[j]), 6),
        })
    return records


# =====================================================================
# PER-UNIT WORKER (called by joblib Parallel)
# =====================================================================
def process_unit(
    split_number,
    train_idx,
    val_idx,
    X_array,
    y_array,
    X_df,
    target_missing_rate,
    incomplete_preds,
    mar_driver_col,
):
    """Process one (split, mask) unit → returns (results, accuracy, zero_iqr, cal)."""

    X_train_df = X_df.iloc[train_idx].copy()
    X_val_df = X_df.iloc[val_idx].copy()
    y_train = y_array[train_idx]
    y_val = y_array[val_idx]

    # Calibrate MAR intercept.
    train_z, val_z = standardize_driver(X_train_df[mar_driver_col], X_val_df[mar_driver_col])
    alpha = calibrate_intercept(train_z, beta=MAR_BETA, target=target_missing_rate)
    train_prob = expit(alpha + MAR_BETA * train_z).to_numpy()
    val_prob = expit(alpha + MAR_BETA * val_z).to_numpy()

    unit_results: list[dict] = []
    unit_accuracy: list[dict] = []
    unit_zero_iqr: list[dict] = []
    unit_cal: list[dict] = []

    for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
        train_seed = mask_seed + split_number * 1000
        val_seed = train_seed + 100

        train_mask = generate_mask(X_train_df.index, train_prob, incomplete_preds, train_seed)
        val_mask = generate_mask(X_val_df.index, val_prob, incomplete_preds, val_seed)

        X_train_mar = apply_miss(X_train_df, train_mask)
        X_val_mar = apply_miss(X_val_df, val_mask)

        unit_id = f"split_{split_number}_mask_{mask_number}"

        # ---- Imputation loop ----
        for imp_name in IMPUTATIONS:
            if imp_name == "mice":
                mice_imps = make_mice_imputers(N_MICE_IMPUTATIONS)
                X_train_list = [imp.fit_transform(X_train_mar) for imp in mice_imps]
                X_val_list = [imp.transform(X_val_mar) for imp in mice_imps]
                X_val_mice_mean = np.mean(X_val_list, axis=0)
                for r in evaluate_imputation_accuracy(
                    X_val_mice_mean, X_val_df, val_mask, incomplete_preds, X_train_df
                ):
                    r.update(unit_id=unit_id, split=split_number, mask_id=mask_number,
                             imputation="mice", mar_rate=target_missing_rate)
                    unit_accuracy.append(r)
            else:
                imp = make_imputer(imp_name)
                X_train_imp = imp.fit_transform(X_train_mar)
                X_val_imp = imp.transform(X_val_mar)

                if imp_name in ("median", "mean"):
                    rs_audit = RobustScaler().fit(X_train_imp)
                    for zr in audit_zero_iqr(rs_audit, X_train_imp, incomplete_preds):
                        zr.update(unit_id=unit_id, split=split_number, mask_id=mask_number,
                                 imputation=imp_name, mar_rate=target_missing_rate)
                        unit_zero_iqr.append(zr)

                for r in evaluate_imputation_accuracy(
                    X_val_imp, X_val_df, val_mask, incomplete_preds, X_train_df
                ):
                    r.update(unit_id=unit_id, split=split_number, mask_id=mask_number,
                             imputation=imp_name, mar_rate=target_missing_rate)
                    unit_accuracy.append(r)

            # ---- Scaling × Classifier loop ----
            for scaler_name in SCALINGS:
                for clf_name in CLASSIFIERS:
                    if imp_name == "mice":
                        score_list = []
                        uses_prob = False
                        model_for_cal = None
                        for m in range(N_MICE_IMPUTATIONS):
                            scaler = make_scaler(scaler_name)
                            Xt_f = X_train_list[m] if scaler is None else scaler.fit_transform(X_train_list[m])
                            Xv_f = X_val_list[m] if scaler is None else scaler.transform(X_val_list[m])
                            model = make_classifier(clf_name)
                            model.fit(Xt_f, y_train)
                            if hasattr(model, "predict_proba"):
                                score_list.append(model.predict_proba(Xv_f)[:, 1])
                                uses_prob = True
                                model_for_cal = model
                            else:
                                score_list.append(model.decision_function(Xv_f))
                                uses_prob = False
                        scores = np.mean(score_list, axis=0)
                    else:
                        imp_for_this = make_imputer(imp_name)
                        X_train_imp = imp_for_this.fit_transform(X_train_mar)
                        X_val_imp = imp_for_this.transform(X_val_mar)

                        scaler = make_scaler(scaler_name)
                        Xt_f = X_train_imp if scaler is None else scaler.fit_transform(X_train_imp)
                        Xv_f = X_val_imp if scaler is None else scaler.transform(X_val_imp)
                        model = make_classifier(clf_name)
                        model.fit(Xt_f, y_train)
                        if hasattr(model, "predict_proba"):
                            scores = model.predict_proba(Xv_f)[:, 1]
                            uses_prob = True
                        else:
                            scores = model.decision_function(Xv_f)
                            uses_prob = False
                        model_for_cal = model

                    # Compute all metrics via shared module.
                    metrics = compute_classification_metrics(
                        y_val, scores, is_probability=uses_prob
                    )

                    unit_results.append({
                        "dataset": "Wisconsin",
                        "mar_rate": target_missing_rate,
                        "split": split_number,
                        "mask_id": mask_number,
                        "mask_seed": mask_seed,
                        "unit_id": unit_id,
                        "imputation": imp_name,
                        "scaling": scaler_name,
                        "classifier": clf_name,
                        "auc": metrics["roc_auc"],
                        "pr_auc": metrics["pr_auc"],
                        "train_missing_rate": float(train_mask.to_numpy().mean()),
                        "val_missing_rate": float(val_mask.to_numpy().mean()),
                    })

                    # Calibration only for probability-emitting classifiers.
                    if uses_prob:
                        unit_cal.append({
                            "dataset": "Wisconsin",
                            "mar_rate": target_missing_rate,
                            "split": split_number,
                            "mask_id": mask_number,
                            "unit_id": unit_id,
                            "imputation": imp_name,
                            "scaling": scaler_name,
                            "classifier": clf_name,
                            "brier_score": metrics["brier_score"],
                            "log_loss": metrics["log_loss"],
                            "calibration_slope": metrics["calibration_slope"],
                            "calibration_intercept": metrics["calibration_intercept"],
                            "calibration_intercept_fixed_slope": metrics["calibration_intercept_fixed_slope"],
                        })

    return unit_results, unit_accuracy, unit_zero_iqr, unit_cal


# =====================================================================
# MAIN LOOP: rates → parallel units
# =====================================================================
all_results: list[dict] = []
all_accuracy: list[dict] = []
all_zero_iqr: list[dict] = []
all_cal: list[dict] = []

# Pre-extract numpy arrays for fast pickling in workers.
X_np = X.to_numpy(dtype=float)
y_np = y.to_numpy(dtype=int)

grand_start = time.time()

for TARGET_MISSING_RATE in MAR_RATES:
    rate_pct = int(TARGET_MISSING_RATE * 100)
    print(f"\n{'='*72}")
    print(f"RATE: {rate_pct}% MAR missingness")
    print(f"{'='*72}")
    t0 = time.time()

    # Build task list: one entry per (split, train_idx, val_idx).
    tasks = [
        (sn, ti, vi, X_np, y_np, X, TARGET_MISSING_RATE, incomplete_predictors, MAR_DRIVER)
        for sn, (ti, vi) in enumerate(cv_splits, start=1)
    ]

    # Dispatch all 25 split-mask units in parallel.
    raw_outputs = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(process_unit)(*task) for task in tasks
    )

    # Flatten results.
    rate_results: list[dict] = []
    rate_accuracy: list[dict] = []
    rate_zero_iqr: list[dict] = []
    rate_cal: list[dict] = []

    for unit_res, unit_acc, unit_ziqr, unit_c in raw_outputs:
        rate_results.extend(unit_res)
        rate_accuracy.extend(unit_acc)
        rate_zero_iqr.extend(unit_ziqr)
        rate_cal.extend(unit_c)

    # --- Save per-rate results ---
    rate_df = pd.DataFrame(rate_results)
    n_expected = len(cv_splits) * len(MASK_SEEDS) * len(IMPUTATIONS) * len(SCALINGS) * len(CLASSIFIERS)
    assert len(rate_df) == n_expected, f"Expected {n_expected}, got {len(rate_df)}"
    assert rate_df["auc"].between(0, 1).all() and rate_df["pr_auc"].between(0, 1).all()

    rate_file = MULTI_RATE_DIR / f"wisconsin_mar{rate_pct}_all_classifiers.csv"
    rate_df.to_csv(rate_file, index=False)
    all_results.extend(rate_results)
    all_accuracy.extend(rate_accuracy)
    all_zero_iqr.extend(rate_zero_iqr)
    all_cal.extend(rate_cal)

    elapsed = time.time() - t0
    print(f"  [{rate_pct}%] Done in {elapsed:.1f}s -> {rate_file.name} ({n_expected} rows)")

    summary = (
        rate_df.groupby(["classifier", "imputation", "scaling"], observed=True)
        .agg(mean_auc=("auc", "mean"), sd_auc=("auc", "std"), n=("auc", "count"))
        .reset_index()
        .round(4)
    )
    print(f"  [{rate_pct}] Top 5 by mean AUC:")
    print(summary.nlargest(5, "mean_auc").to_string(index=False))


# =====================================================================
# CROSS-RATE SUMMARY & FINAL OUTPUTS
# =====================================================================
total_time = time.time() - grand_start
print(f"\n{'='*72}")
print(f"ALL RATES COMPLETE in {total_time:.1f}s")
print(f"{'='*72}")

combined_df = pd.DataFrame(all_results)
combined_file = MULTI_RATE_DIR / "wisconsin_multi_rate_all_classifiers.csv"
combined_df.to_csv(combined_file, index=False)
print(f"Combined results: {combined_file} ({len(combined_df)} rows)")

pct20 = combined_df[combined_df["mar_rate"] == 0.20].drop(columns=["mar_rate"])
legacy_file = RESULTS_DIR / "wisconsin_mar20_all_classifiers.csv"
pct20.to_csv(legacy_file, index=False)
print(f"Backward-compat 20% copy: {legacy_file}")

# --- Imputation accuracy ---
if all_accuracy:
    acc_df = pd.DataFrame(all_accuracy)
    acc_file = MULTI_RATE_DIR / "imputation_accuracy_wbcd.csv"
    acc_df.to_csv(acc_file, index=False)
    print(f"Imputation accuracy: {acc_file}")
    acc_sum = (
        acc_df.groupby(["mar_rate", "imputation", "feature"], observed=True)
        .agg(n_units=("unit_id", "count"), total_masked=("n_masked", "sum"),
             rmse_mean=("rmse", "mean"), nrmse_mean=("nrmse", "mean"))
        .round(6).reset_index()
    )
    acc_sum.to_csv(MULTI_RATE_DIR / "imputation_accuracy_summary_wbcd.csv", index=False)

# --- Zero-IQR audit ---
if all_zero_iqr:
    ziqr_df = pd.DataFrame(all_zero_iqr)
    ziqr_file = MULTI_RATE_DIR / "robust_scaler_zero_iqr_wbcd.csv"
    ziqr_df.to_csv(ziqr_file, index=False)
    print(f"Zero-IQR audit: {ziqr_file}")
    ziqr_sum = (
        ziqr_df.groupby(["mar_rate", "imputation", "feature"], observed=True)
        .agg(n_units=("unit_id", "count"), pct_zero_iqr=("zero_iqr", "mean"))
        .round(4).reset_index()
    )
    ziqr_sum["pct_zero_iqr"] = (100 * ziqr_sum["pct_zero_iqr"]).round(1)
    ziqr_sum.to_csv(MULTI_RATE_DIR / "robust_scaler_zero_iqr_summary_wbcd.csv", index=False)
    print("\nZero-IQR frequency (%) by rate x imputation x feature:")
    print(ziqr_sum[ziqr_sum["pct_zero_iqr"] > 0].to_string(index=False))

# --- Cross-rate highlight ---
print(f"\n{'='*72}")
print("CROSS-RATE: Median + Robust + RBF-SVM AUC vs MAR rate")
print(f"{'='*72}")
highlight = combined_df[
    (combined_df["imputation"] == "median")
    & (combined_df["scaling"] == "robust")
    & (combined_df["classifier"] == "rbf_svm")
].groupby("mar_rate").agg(
    mean_auc=("auc","mean"), sd_auc=("auc","std"),
    ci95_lower=("auc", lambda x: float(x.mean()) - 1.96*x.std()/np.sqrt(len(x))),
    ci95_upper=("auc", lambda x: float(x.mean()) + 1.96*x.std()/np.sqrt(len(x)))
).round(4)
print(highlight.to_string())

cross_rate = (
    combined_df.groupby(["mar_rate", "imputation", "scaling", "classifier"], observed=True)
    .agg(mean_auc=("auc", "mean"), sd_auc=("auc", "std"))
    .round(4).reset_index()
)
cross_rate.to_csv(MULTI_RATE_DIR / "multi_rate_condition_summary_wbcd.csv", index=False)

# --- PR-AUC Supplementary Tables ---
SUPP_DIR = RESULTS_DIR / "supplementary_tables"
SUPP_DIR.mkdir(parents=True, exist_ok=True)

if "pr_auc" in combined_df.columns:
    prauc_summary = (
        combined_df.groupby(["classifier", "imputation", "scaling", "mar_rate"], observed=True)["pr_auc"]
        .agg(["mean", "std", "median",
              lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75), "count"])
        .reset_index()
    )
    prauc_summary.columns = ["classifier", "imputation", "scaling", "mar_rate",
                              "mean_pr_auc", "sd_pr_auc", "median_pr_auc", "q1_pr_auc", "q3_pr_auc", "n"]
    prauc_summary["iqr_pr_auc"] = prauc_summary["q3_pr_auc"] - prauc_summary["q1_pr_auc"]
    prauc_summary[["mean_pr_auc", "sd_pr_auc", "median_pr_auc", "iqr_pr_auc"]] = (
        prauc_summary[["mean_pr_auc", "sd_pr_auc", "median_pr_auc", "iqr_pr_auc"]].round(4)
    )
    prauc_summary.to_csv(SUPP_DIR / "wbcd_pr_auc_by_condition.csv", index=False)
    prauc_summary.to_csv(MULTI_RATE_DIR / "pr_auc_summary_wbcd.csv", index=False)
    print(f"PR-AUC supplementary: {SUPP_DIR / 'wbcd_pr_auc_by_condition.csv'}")

# --- Calibration Metrics (LR & RF only) ---
CAL_DIR = RESULTS_DIR / "calibration_metrics"
CAL_DIR.mkdir(parents=True, exist_ok=True)

if all_cal:
    cal_df = pd.DataFrame(all_cal)
    cal_df.to_csv(MULTI_RATE_DIR / "calibration_metrics_wbcd_raw.csv", index=False)

    cal_20 = cal_df[cal_df["mar_rate"] == 0.20].copy()
    if not cal_20.empty:
        cal_metrics = ["brier_score", "log_loss", "calibration_slope",
                       "calibration_intercept", "calibration_intercept_fixed_slope"]
        cal_summaries = []
        for metric in cal_metrics:
            agg = (
                cal_20.groupby(["classifier", "imputation", "scaling"], observed=True)[metric]
                .agg(["mean", "std", "median",
                      lambda x: np.percentile(x, 25), lambda x: np.percentile(x, 75)])
                .reset_index()
            )
            agg.columns = ["classifier", "imputation", "scaling",
                           f"{metric}_mean", f"{metric}_sd",
                           f"{metric}_median", f"{metric}_q1", f"{metric}_q3"]
            agg[f"{metric}_iqr"] = agg[f"{metric}_q3"] - agg[f"{metric}_q1"]
            cal_summaries.append(agg)

        cal_merged = reduce(lambda l, r: pd.merge(l, r, on=["classifier", "imputation", "scaling"], how="outer"), cal_summaries)
        cal_merged.to_csv(CAL_DIR / "wbcd_calibration_summary.csv", index=False)
        print(f"Calibration metrics: {CAL_DIR / 'wbcd_calibration_summary.csv'}")

        for mr in cal_df["mar_rate"].unique():
            cal_mr = cal_df[cal_df["mar_rate"] == mr]
            cal_mr_agg = []
            for metric in cal_metrics:
                agg_mr = (
                    cal_mr.groupby(["classifier", "imputation", "scaling"], observed=True)[metric]
                    .agg(["mean", "std", "median"]).reset_index().round(6)
                )
                agg_mr.columns = ["classifier", "imputation", "scaling",
                                   f"{metric}_mean", f"{metric}_sd", f"{metric}_median"]
                cal_mr_agg.append(agg_mr)
            cal_mr_merged = reduce(
                lambda l, r: pd.merge(l, r, on=["classifier", "imputation", "scaling"], how="outer"),
                cal_mr_agg,
            )
            pct = int(mr * 100)
            cal_mr_merged.to_csv(CAL_DIR / f"wbcd_calibration_summary_mar{pct}.csv", index=False)

print(f"\nAll outputs saved under: {MULTI_RATE_DIR.resolve()}")
