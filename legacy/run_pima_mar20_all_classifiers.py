"""
Multi-rate MAR factorial experiment — Pima Indians Diabetes (external validation).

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

Pima-specific:
  - Zero-coded physiological implausibilities (Glucose, BloodPressure,
    SkinThickness, Insulin, BMI) are recoded to NaN BEFORE MAR is applied.
  - Imputation accuracy excludes zero-coded cells (ground truth unknown).
  - Total combined missingness (%), zero-IQR frequency, and scaling diagnostics
    are logged per rate.

Outputs (results/multi_rate_mar/pima/):
    pima_mar{rate_pct}_all_classifiers.csv          — raw results per rate
    imputation_accuracy_pima.csv                     — long-format RMSE/NRMSE
    robust_scaler_zero_iqr_pima.csv                  — zero-IQR audit
    total_missingness_by_rate_pima.csv               — combined missingness per feature/rate
    multi_rate_summary.csv                           — cross-rate comparison

The 20 % results are ALSO copied to results/pima_mar20_all_classifiers.csv
for backward compatibility.

Accepts --analysis-only to skip training and reuse existing combined CSV.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import warnings
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegression as LogRegCalibrator
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================================
# CONFIGURATION
# =====================================================================
MASTER_SEED = 2026
SEED_CV = MASTER_SEED + 2
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4

MAR_RATES = [0.05, 0.10, 0.20]
TARGET_MISSING_RATE_BASE = 0.20   # kept for --analysis-only fallback
MAR_DRIVER = "Age"
MAR_BETA = 0.8
MASK_SEEDS = [3001, 3002, 3003]
N_SPLITS = 5
N_REPEATS = 5
N_MICE_IMPUTATIONS = 5

IMPUTATIONS = ["mean", "median", "iterative_single", "mice"]
SCALINGS = ["none", "standard", "robust"]
CLASSIFIERS = ["logistic_regression", "random_forest", "rbf_svm"]
FACTORS = ["classifier", "imputation", "scaling"]

ZERO_AS_MISSING = [
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
MULTI_RATE_DIR = RESULTS_DIR / "multi_rate_mar" / "pima"
MULTI_RATE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# DATA LOADING
# =====================================================================
def load_pima(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Cannot find Pima data at {path}")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    ren = {}
    for c in df.columns:
        k = c.lower().replace("_", "").replace(" ", "")
        m = {
            "pregnancies": "Pregnancies", "glucose": "Glucose",
            "bloodpressure": "BloodPressure", "skinthickness": "SkinThickness",
            "insulin": "Insulin", "bmi": "BMI",
            "diabetespedigreefunction": "DiabetesPedigreeFunction",
            "age": "Age", "outcome": "Outcome", "class": "Outcome",
        }
        if k in m:
            ren[c] = m[k]
    df = df.rename(columns=ren)
    expected = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
    ]
    df = df[expected].copy()
    for c in expected:
        df[c] = pd.to_numeric(df[c], errors="raise")
    X = df.drop(columns="Outcome").copy()
    y = df["Outcome"].astype(int).copy()
    for c in ZERO_AS_MISSING:
        X.loc[X[c] == 0, c] = np.nan
    return X, y


# =====================================================================
# HELPERS
# =====================================================================
def standardize_driver(train_d, val_d):
    m, s = train_d.mean(), train_d.std(ddof=1)
    if not np.isfinite(s) or s == 0:
        raise ValueError("MAR driver SD invalid")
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
        return SimpleImputer(strategy="mean", keep_empty_features=True)
    if method == "median":
        return SimpleImputer(strategy="median", keep_empty_features=True)
    if method == "iterative_single":
        return IterativeImputer(
            random_state=SEED_IMPUTE,
            max_iter=40, tol=1e-3,
            sample_posterior=False,
            initial_strategy="median",
            skip_complete=False,
        )
    if method == "mice":
        return None
    raise ValueError(f"Unknown imputation: {method}")


def make_mice(n):
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=40, tol=1e-3,
            sample_posterior=True,
            initial_strategy="median",
            skip_complete=False,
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


def evaluate_imputation_accuracy(X_val_imp, X_val_gt, val_mask, features, X_train, zero_cols=None):
    """Per-feature RMSE/MAE/NRMSE on artificially masked validation cells.

    For Pima, excludes zero-coded pre-existing missing values (unknown ground truth).
    """
    exclude = set(zero_cols or [])
    records = []
    for j, feat in enumerate(features):
        gt = X_val_gt[feat].to_numpy(dtype=float)
        imp = X_val_imp[:, j]
        mar = val_mask[feat].to_numpy() if feat in val_mask.columns else np.zeros(len(gt), dtype=bool)

        if feat in exclude:
            eval_idx = np.where(mar & np.isfinite(gt))[0]
        else:
            eval_idx = np.where(mar)[0]

        if len(eval_idx) == 0:
            continue
        g, i = gt[eval_idx], imp[eval_idx]
        err = i - g
        rmse = float(np.sqrt((err ** 2).mean()))
        mae = float(np.abs(err).mean())
        tsd = float(X_train[feat].std(ddof=1))
        records.append({
            "feature": feat, "n_eval": len(eval_idx),
            "rmse": round(rmse, 6), "mae": round(mae, 6),
            "nrmse": round(rmse / tsd if tsd > 1e-12 else np.nan, 6),
        })
    return records


def audit_zero_iqr(scaler, X_imp, features):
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
# MAIN
# =====================================================================
X, y = load_pima(DATA_FILE)
MISSINGNESS_TARGETS = [c for c in X.columns if c != MAR_DRIVER]

print("=" * 72)
print("PIMA MULTI-RATE MAR FACTORIAL EXPERIMENT")
print("=" * 72)
print(f"Rows: {len(X)} | Predictors: {X.shape[1]} | Prevalence: {y.mean():.3f}")
print(f"Zero-recoded to missing: {ZERO_AS_MISSING}")
print(f"Existing missing after recoding:\n{X.isna().sum()}")
print(f"MAR driver: {MAR_DRIVER} | Targets: {MISSINGNESS_TARGETS}")
print(f"Rates: {MAR_RATES} | Imputations: {IMPUTATIONS}")

cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV)
cv_splits = list(cv.split(X, y))

parser = argparse.ArgumentParser(description="Pima multi-rate MAR factorial experiment.")
parser.add_argument("--analysis-only", action="store_true",
                    help="Reuse existing results/multi_rate_mar/pima/ CSVs; skip training.")
args, _ = parser.parse_known_args()

# ------------------------------------------------------------------
# ANALYSIS-ONLY MODE: load existing combined CSV, run stats per rate.
# ------------------------------------------------------------------
if args.analysis_only:
    combined_file = MULTI_RATE_DIR / "pima_multi_rate_all_classifiers.csv"
    if not combined_file.exists():
        raise FileNotFoundError(
            f"No combined results at {combined_file}. Run without --analysis-only first.")
    combined_df = pd.read_csv(combined_file)
    print(f"\nLoaded existing results: {combined_file} ({len(combined_df)} rows)")
else:
    # ==============================================================
    # FULL EXPERIMENT MODE: loop over rates
    # ==============================================================
    all_results: list[dict] = []
    all_accuracy: list[dict] = []
    all_zero_iqr: list[dict] = []
    all_missingness: list[dict] = []
    all_cal: list[dict] = []   # total combined missingness per feature per unit

    grand_start = time.time()

    for TARGET_MISSING_RATE in MAR_RATES:
        rate_pct = int(TARGET_MISSING_RATE * 100)
        t0 = time.time()
        print(f"\n{'='*72}\nRATE: {rate_pct}% MAR\n{'='*72}")

        rate_results: list[dict] = []
        rate_accuracy: list[dict] = []
        rate_zero_iqr: list[dict] = []
        rate_missingness: list[dict] = []
        rate_cal: list[dict] = []

        for split_number, (train_idx, val_idx) in enumerate(cv_splits, start=1):
            X_train = X.iloc[train_idx].copy()
            X_val = X.iloc[val_idx].copy()
            y_train = y.iloc[train_idx].to_numpy()
            y_val = y.iloc[val_idx].to_numpy()

            # Pre-existing missing masks (after zero-recoding).
            train_existing_na = X_train.isna()
            val_existing_na = X_val.isna()

            train_z, val_z = standardize_driver(X_train[MAR_DRIVER], X_val[MAR_DRIVER])
            alpha = calibrate_intercept(train_z, MAR_BETA, TARGET_MISSING_RATE)
            train_prob = expit(alpha + MAR_BETA * train_z.to_numpy())
            val_prob = expit(alpha + MAR_BETA * val_z.to_numpy())

            for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
                train_seed = mask_seed + split_number * 1000
                val_seed = train_seed + 100

                train_mask = generate_mask(X_train.index, train_prob, MISSINGNESS_TARGETS, train_seed)
                val_mask = generate_mask(X_val.index, val_prob, MISSINGNESS_TARGETS, val_seed)

                X_train_mar = apply_miss(X_train, train_mask)
                X_val_mar = apply_miss(X_val, val_mask)

                assert X_train_mar[MAR_DRIVER].notna().all()
                assert X_val_mar[MAR_DRIVER].notna().all()

                unit_id = f"split_{split_number}_mask_{mask_number}"

                # --- Total missingness bookkeeping (pre-existing + simulated) ---
                for part, X_part, exist_na, mar_m in [
                    ("train", X_train, train_existing_na, train_mask),
                    ("val", X_val, val_existing_na, val_mask),
                ]:
                    for feat in MISSINGNESS_TARGETS:
                        pre = int(exist_na[feat].sum())
                        sim = int(mar_m[feat].sum()) if feat in mar_m.columns else 0
                        total = int((exist_na[feat] | mar_m[feat]).sum()) if feat in mar_m.columns else pre
                        n = len(X_part)
                        rate_missingness.append({
                            "unit_id": unit_id, "split": split_number, "mask_id": mask_number,
                            "mar_rate": TARGET_MISSING_RATE, "partition": part,
                            "feature": feat, "n": n,
                            "n_preexisting": pre, "n_simulated": sim, "n_total": total,
                            "pct_total": round(100.0 * total / n, 2) if n > 0 else 0,
                        })

                # --- Imputation loop ---
                for imp_name in IMPUTATIONS:
                    if imp_name == "mice":
                        mice_list = make_mice(N_MICE_IMPUTATIONS)
                        Xt_list = [imp.fit_transform(X_train_mar) for imp in mice_list]
                        Xv_list = [imp.transform(X_val_mar) for imp in mice_list]

                        # MICE imputation accuracy.
                        Xv_mice_mean = np.mean(Xv_list, axis=0)
                        for r in evaluate_imputation_accuracy(
                            Xv_mice_mean, X_val, val_mask, MISSINGNESS_TARGETS, X_train,
                            ZERO_AS_MISSING,
                        ):
                            r.update(unit_id=unit_id, split=split_number, mask_id=mask_number,
                                     imputation="mice", mar_rate=TARGET_MISSING_RATE)
                            rate_accuracy.append(r)

                        # Zero-IQR audit for MICE (per draw).
                        for draw, Xt_d in enumerate(Xt_list, 1):
                            rs = RobustScaler().fit(Xt_d)
                            for zr in audit_zero_iqr(rs, Xt_d, MISSINGNESS_TARGETS):
                                zr.update(unit_id=unit_id, split=split_number, mask_id=mask_number,
                                         imputation="mice", mice_draw=draw, mar_rate=TARGET_MISSING_RATE)
                                rate_zero_iqr.append(zr)
                    else:
                        imp = make_imputer(imp_name)
                        Xt_imp = imp.fit_transform(X_train_mar)
                        Xv_imp = imp.transform(X_val_mar)

                        # Zero-IQR audit under RobustScaler.
                        for audit_imp_name in ("mean", "median"):
                            if imp_name == audit_imp_name:
                                rs = RobustScaler().fit(Xt_imp)
                                for zr in audit_zero_iqr(rs, Xt_imp, MISSINGNESS_TARGETS):
                                    zr.update(unit_id=unit_id, split=split_number, mask_id=mask_number,
                                             imputation=imp_name, mar_rate=TARGET_MISSING_RATE)
                                    rate_zero_iqr.append(zr)

                        # Imputation accuracy.
                        for r in evaluate_imputation_accuracy(
                            Xv_imp, X_val, val_mask, MISSINGNESS_TARGETS, X_train,
                            ZERO_AS_MISSING,
                        ):
                            r.update(unit_id=unit_id, split=split_number, mask_id=mask_number,
                                     imputation=imp_name, mar_rate=TARGET_MISSING_RATE)
                            rate_accuracy.append(r)

                    # --- Scaling × Classifier ---
                    for scaler_name in SCALINGS:
                        for clf_name in CLASSIFIERS:
                            if imp_name == "mice":
                                slist = []
                                for m in range(N_MICE_IMPUTATIONS):
                                    sc = make_scaler(scaler_name)
                                    Xt_f = Xt_list[m] if sc is None else sc.fit_transform(Xt_list[m])
                                    Xv_f = Xv_list[m] if sc is None else sc.transform(Xv_list[m])
                                    mo = make_classifier(clf_name)
                                    mo.fit(Xt_f, y_train)
                                    if hasattr(mo, "predict_proba"):
                                        slist.append(mo.predict_proba(Xv_f)[:, 1]); up = True
                                    else:
                                        slist.append(mo.decision_function(Xv_f)); up = False
                                scores = np.mean(slist, axis=0)
                                thresh = 0.50 if up else 0.0
                            else:
                                imp_run = make_imputer(imp_name)
                                Xt_imp = imp_run.fit_transform(X_train_mar)
                                Xv_imp = imp_run.transform(X_val_mar)
                                sc = make_scaler(scaler_name)
                                Xt_f = Xt_imp if sc is None else sc.fit_transform(Xt_imp)
                                Xv_f = Xv_imp if sc is None else sc.transform(Xv_imp)
                                mo = make_classifier(clf_name)
                                mo.fit(Xt_f, y_train)
                                if hasattr(mo, "predict_proba"):
                                    scores = mo.predict_proba(Xv_f)[:, 1]; thresh = 0.50
                                else:
                                    scores = mo.decision_function(Xv_f); thresh = 0.0

                            auc_val = roc_auc_score(y_val, scores)
                            pr_auc_val = average_precision_score(y_val, scores)

                            rate_results.append({
                                "dataset": "Pima Indians Diabetes",
                                "mar_rate": TARGET_MISSING_RATE,
                                "split": split_number,
                                "repeat": (split_number - 1) // N_SPLITS + 1,
                                "fold": (split_number - 1) % N_SPLITS + 1,
                                "mask_id": mask_number,
                                "mask_seed": mask_seed,
                                "unit_id": unit_id,
                                "imputation": imp_name,
                                "scaling": scaler_name,
                                "classifier": clf_name,
                                "auc": auc_val,
                                "pr_auc": pr_auc_val,
                                "train_simulated_missing_rate": float(train_mask.to_numpy().mean()),
                                "val_simulated_missing_rate": float(val_mask.to_numpy().mean()),
                                "train_existing_missing_cells": int(train_existing_na.sum().sum()),
                                "val_existing_missing_cells": int(val_existing_na.sum().sum()),
                                "mar_driver": MAR_DRIVER,
                                "mar_beta": MAR_BETA,
                            })

                            # Calibration metrics for probability-emitting classifiers (LR, RF).
                            if hasattr(mo, "predict_proba"):
                                p_hat = scores  # already predict_proba[:, 1]
                                brier = brier_score_loss(y_val, p_hat)
                                ll = log_loss(y_val, np.clip(p_hat, 1e-15, 1.0 - 1e-15))
                                p_clipped = np.clip(p_hat, 1e-6, 1.0 - 1e-6)
                                logit_p = np.log(p_clipped / (1.0 - p_clipped))
                                cal_model = LogRegCalibrator(fit_intercept=True, solver="lbfgs", max_iter=1000)
                                cal_model.fit(logit_p.reshape(-1, 1), y_val)
                                cal_slope = float(cal_model.coef_[0, 0])
                                cal_intercept = float(cal_model.intercept_[0])
                                # Intercept with slope fixed to 1 via LinearRegression on logit scores.
                                lr_fixed = LinearRegression(fit_intercept=True)
                                lr_fixed.fit(logit_p.reshape(-1, 1), y_val)
                                cal_intercept_fixed_slope = float(lr_fixed.intercept_)

                                rate_cal.append({
                                    "dataset": "Pima Indians Diabetes",
                                    "mar_rate": TARGET_MISSING_RATE,
                                    "split": split_number,
                                    "mask_id": mask_number,
                                    "unit_id": unit_id,
                                    "imputation": imp_name,
                                    "scaling": scaler_name,
                                    "classifier": clf_name,
                                    "brier_score": brier,
                                    "log_loss": ll,
                                    "calibration_slope": cal_slope,
                                    "calibration_intercept": cal_intercept,
                                    "calibration_intercept_fixed_slope": cal_intercept_fixed_slope,
                                })

                print(f"  [{rate_pct}%] Split {split_number}/{len(cv_splits)}")

        # --- Save per-rate results ---
        rate_df = pd.DataFrame(rate_results)
        n_exp = len(cv_splits) * len(MASK_SEEDS) * len(IMPUTATIONS) * len(SCALINGS) * len(CLASSIFIERS)
        assert len(rate_df) == n_exp, f"Expected {n_exp}, got {len(rate_df)}"
        rate_file = MULTI_RATE_DIR / f"pima_mar{rate_pct}_all_classifiers.csv"
        rate_df.to_csv(rate_file, index=False)
        all_results.extend(rate_results)
        all_accuracy.extend(rate_accuracy)
        all_zero_iqr.extend(rate_zero_iqr)
        all_missingness.extend(rate_missingness)
        all_cal.extend(rate_cal)

        elapsed = time.time() - t0
        print(f"  [{rate_pct}] Done in {elapsed:.1f}s → {rate_file.name} ({n_exp} rows)")

        # Per-rate peek.
        top = (
            rate_df.groupby(["classifier", "imputation", "scaling"], observed=True)
            .agg(mean_auc=("auc", "mean"), sd_auc=("auc", "std"))
            .reset_index().round(4).nlargest(5, "mean_auc")
        )
        print(f"  [{rate_pct}] Top 5 by mean AUC:\n{top.to_string(index=False)}")

    total_time = time.time() - grand_start

    # ---- Combined output ----
    combined_df = pd.DataFrame(all_results)
    combined_file = MULTI_RATE_DIR / "pima_multi_rate_all_classifiers.csv"
    combined_df.to_csv(combined_file, index=False)

    # Backward-compat 20% copy.
    pct20 = combined_df[combined_df["mar_rate"] == 0.20].drop(columns=["mar_rate"])
    legacy = RESULTS_DIR / "pima_mar20_all_classifiers.csv"
    pct20.to_csv(legacy, index=False)

    print(f"\n{'='*72}")
    print(f"ALL RATES COMPLETE in {total_time:.1f}s")
    print(f"{'='*72}")
    print(f"Combined: {combined_file} ({len(combined_df)} rows)")
    print(f"Legacy 20%: {legacy}")

    # ---- Imputation accuracy ----
    if all_accuracy:
        acc_df = pd.DataFrame(all_accuracy)
        acc_df.to_csv(MULTI_RATE_DIR / "imputation_accuracy_pima.csv", index=False)
        acc_sum = (
            acc_df.groupby(["mar_rate", "imputation", "feature"], observed=True)
            .agg(n_units=("unit_id","count"), total_eval=("n_eval","sum"),
                 rmse_mean=("rmse","mean"), nrmse_mean=("nrmse","mean")).round(6).reset_index()
        )
        acc_sum.to_csv(MULTI_RATE_DIR / "imputation_accuracy_summary_pima.csv", index=False)
        print(f"\nImputation accuracy: {MULTI_RATE_DIR / 'imputation_accuracy_summary_pima.csv'}")

    # ---- Zero-IQR audit ----
    if all_zero_iqr:
        ziqr_df = pd.DataFrame(all_zero_iqr)
        ziqr_df.to_csv(MULTI_RATE_DIR / "robust_scaler_zero_iqr_pima.csv", index=False)
        ziqr_sum = (
            ziqr_df.groupby(["mar_rate", "imputation", "feature"], observed=True)
            .agg(n_units=("unit_id","count"),
                 pct_zero_iqr=("zero_iqr","mean")).round(4).reset_index()
        )
        ziqr_sum["pct_zero_iqr"] = (100 * ziqr_sum["pct_zero_iqr"]).round(1)
        ziqr_sum.to_csv(MULTI_RATE_DIR / "robust_scaler_zero_iqr_summary_pima.csv", index=False)
        print(f"Zero-IQR summary saved.")
        # Show key Insulin result across rates.
        ins = ziqr_sum[(ziqr_sum["feature"] == "Insulin") & (ziqr_sum["imputation"] == "median")]
        if not ins.empty:
            print("\nInsulin zero-IQR % under Median imputation (RobustScaler):")
            print(ins[["mar_rate", "pct_zero_iqr"]].to_string(index=False))

    # ---- Total missingness ----
    if all_missingness:
        miss_df = pd.DataFrame(all_missingness)
        miss_df.to_csv(MULTI_RATE_DIR / "total_missingness_by_rate_pima.csv", index=False)
        miss_sum = (
            miss_df.groupby(["mar_rate", "partition", "feature"], observed=True)
            .agg(pct_total_mean=("pct_total","mean"),
                 pct_total_max=("pct_total","max")).round(2).reset_index()
        )
        miss_sum.to_csv(MULTI_RATE_DIR / "total_missingness_summary_pima.csv", index=False)
        print(f"\nTotal missingness summary: {MULTI_RATE_DIR / 'total_missingness_summary_pima.csv'}")

        # Show validation-set total missingness for high-miss features.
        val_miss = miss_sum[(miss_sum["partition"] == "val") & miss_sum["feature"].isin(["Insulin", "SkinThickness"])]
        if not val_miss.empty:
            print("\nVal-set total missingness (%) across rates:")
            print(val_miss.to_string(index=False))

    # ---- Cross-rate highlight: Median+Robust+RBF-SVM ----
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
        ci95_upper=("auc", lambda x: float(x.mean()) + 1.96*x.std()/np.sqrt(len(x))),
    ).round(4)
    print(highlight.to_string())

    cross = (
        combined_df.groupby(["mar_rate", "classifier", "imputation", "scaling"], observed=True)
        .agg(mean_auc=("auc","mean"), sd_auc=("auc","std")).round(4).reset_index()
    )
    cross.to_csv(MULTI_RATE_DIR / "multi_rate_condition_summary_pima.csv", index=False)

# --- PR-AUC Supplementary Tables (replaces old F1 tables) ---
from functools import reduce
SUPP_DIR = RESULTS_DIR / "supplementary_tables"
SUPP_DIR.mkdir(parents=True, exist_ok=True)

if "pr_auc" in combined_df.columns:
    prauc_summary = (
        combined_df.groupby(["classifier", "imputation", "scaling", "mar_rate"], observed=True)["pr_auc"]
        .agg(["mean", "std", "median", lambda x: np.percentile(x, 25),
             lambda x: np.percentile(x, 75), "count"])
        .reset_index()
    )
    prauc_summary.columns = ["classifier", "imputation", "scaling", "mar_rate",
                              "mean_pr_auc", "sd_pr_auc", "median_pr_auc", "q1_pr_auc", "q3_pr_auc", "n"]
    prauc_summary["iqr_pr_auc"] = prauc_summary["q3_pr_auc"] - prauc_summary["q1_pr_auc"]
    prauc_summary[["mean_pr_auc", "sd_pr_auc", "median_pr_auc", "iqr_pr_auc"]] = (
        prauc_summary[["mean_pr_auc", "sd_pr_auc", "median_pr_auc", "iqr_pr_auc"]].round(4)
    )
    # 20% rate for main supplementary table.
    prauc_20 = prauc_summary[prauc_summary["mar_rate"] == 0.20].copy()
    if not prauc_20.empty:
        prauc_20["pr_auc_full"] = [
            f"{m:.4f} ({s:.4f}) | {med:.4f} [{iqr:.4f}]"
            for m, s, med, iqr in zip(
                prauc_20["mean_pr_auc"], prauc_20["sd_pr_auc"],
                prauc_20["median_pr_auc"], prauc_20["iqr_pr_auc"])
        ]
        prauc_summary.to_csv(SUPP_DIR / "pima_pr_auc_by_condition.csv", index=False)
        print(f"PR-AUC supplementary: {SUPP_DIR / 'pima_pr_auc_by_condition.csv'}")

    # All rates.
    prauc_summary.to_csv(MULTI_RATE_DIR / "pr_auc_summary_pima.csv", index=False)

# --- Calibration Metrics (LR & RF only) ---
CAL_DIR = RESULTS_DIR / "calibration_metrics"
CAL_DIR.mkdir(parents=True, exist_ok=True)

if all_cal:
    cal_df = pd.DataFrame(all_cal)
    cal_df.to_csv(MULTI_RATE_DIR / "calibration_metrics_pima_raw.csv", index=False)

    cal_metrics = ["brier_score", "log_loss", "calibration_slope",
                    "calibration_intercept", "calibration_intercept_fixed_slope"]
    # Summary per classifier × imputation × scaling (20% rate).
    cal_20 = cal_df[cal_df["mar_rate"] == 0.20].copy()
    if not cal_20.empty:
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
            cal_summaries.append(agg)

        cal_merged = reduce(lambda l, r: pd.merge(l, r, on=["classifier", "imputation", "scaling"], how="outer"), cal_summaries)
        cal_merged.to_csv(CAL_DIR / "pima_calibration_summary.csv", index=False)
        print(f"Calibration metrics: {CAL_DIR / 'pima_calibration_summary.csv'}")

        # Per-rate calibration summaries.
        for mr in cal_df["mar_rate"].unique():
            cal_mr = cal_df[cal_df["mar_rate"] == mr]
            cal_mr_agg = []
            for metric in cal_metrics:
                agg_mr = (
                    cal_mr.groupby(["classifier", "imputation", "scaling"], observed=True)[metric]
                    .agg(["mean", "std", "median"])
                    .reset_index().round(6)
                )
                agg_mr.columns = ["classifier", "imputation", "scaling",
                                   f"{metric}_mean", f"{metric}_sd", f"{metric}_median"]
                cal_mr_agg.append(agg_mr)
            cal_mr_merged = reduce(
                lambda l, r: pd.merge(l, r, on=["classifier", "imputation", "scaling"], how="outer"),
                cal_mr_agg,
            )
            pct = int(mr * 100)
            cal_mr_merged.to_csv(CAL_DIR / f"pima_calibration_summary_mar{pct}.csv", index=False)

    print(f"\nAll outputs under: {MULTI_RATE_DIR.resolve()}")
else:
    print(f"\nAll outputs under: {MULTI_RATE_DIR.resolve()}")
