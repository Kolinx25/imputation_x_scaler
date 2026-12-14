"""
Run ONLY the iterative_single condition (IterativeImputer, sample_posterior=False, m=1)
at 20 % MAR on WBCD and Pima, then append the new rows to the existing result CSVs
and regenerate the analysis/table exports.

Seeds and data flow are identical to run_wisconsin_mar20_all_classifiers.py /
run_pima_mar20_all_classifiers.py so the new rows are directly comparable to the
existing mean / median / mice rows.
"""

from __future__ import annotations

from pathlib import Path
import warnings
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibration_metrics import compute_classification_metrics

warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================================
# SHARED CONFIG
# =====================================================================
MASTER_SEED = 2026
SEED_CV = MASTER_SEED + 2
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4
SEED_MISSING_WBCD = MASTER_SEED + 1

TARGET_MISSING_RATE = 0.20
MAR_BETA = 0.8
MASK_SEEDS = [3001, 3002, 3003]
N_INCOMPLETE_PREDICTORS_WBCD = 10

SCALINGS = ["none", "standard", "robust"]
CLASSIFIERS = ["logistic_regression", "random_forest", "rbf_svm"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# =====================================================================
# HELPERS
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


# =====================================================================
# WBCD
# =====================================================================
def run_wbcd_iterative_single() -> pd.DataFrame:
    print("=" * 72)
    print("WBCD: iterative_single at 20% MAR")
    print("=" * 72)

    ws = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "wdbc.data", header=None)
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

    driver = "radius_mean"
    rng_targets = np.random.default_rng(SEED_MISSING_WBCD)
    missingness_targets = sorted(
        rng_targets.choice(
            [c for c in X.columns if c != driver],
            size=N_INCOMPLETE_PREDICTORS_WBCD,
            replace=False,
        ).tolist()
    )

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED_CV)
    cv_splits = list(cv.split(X, y))

    records = []
    imputer_factory = lambda: IterativeImputer(
        random_state=SEED_IMPUTE,
        max_iter=40,
        tol=1e-3,
        sample_posterior=False,
        initial_strategy="median",
    )

    for split_number, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y.iloc[train_idx].to_numpy()
        y_val = y.iloc[val_idx].to_numpy()

        train_z, val_z = standardize_driver(X_train[driver], X_val[driver])
        alpha = calibrate_intercept(train_z, MAR_BETA, TARGET_MISSING_RATE)
        train_prob = expit(alpha + MAR_BETA * train_z).to_numpy()
        val_prob = expit(alpha + MAR_BETA * val_z).to_numpy()

        for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
            train_seed = mask_seed + split_number * 1000
            val_seed = train_seed + 100

            train_mask = generate_mask(X_train.index, train_prob, missingness_targets, train_seed)
            val_mask = generate_mask(X_val.index, val_prob, missingness_targets, val_seed)

            X_train_mar = apply_miss(X_train, train_mask)
            X_val_mar = apply_miss(X_val, val_mask)
            unit_id = f"split_{split_number}_mask_{mask_number}"

            imp = imputer_factory()
            X_train_imp = imp.fit_transform(X_train_mar)
            X_val_imp = imp.transform(X_val_mar)

            for scaler_name in SCALINGS:
                for clf_name in CLASSIFIERS:
                    scaler = make_scaler(scaler_name)
                    Xt_f = X_train_imp if scaler is None else scaler.fit_transform(X_train_imp)
                    Xv_f = X_val_imp if scaler is None else scaler.transform(X_val_imp)
                    model = make_classifier(clf_name)
                    model.fit(Xt_f, y_train)

                    if hasattr(model, "predict_proba"):
                        scores = model.predict_proba(Xv_f)[:, 1]
                        uses_prob = True
                        threshold = 0.50
                    else:
                        scores = model.decision_function(Xv_f)
                        uses_prob = False
                        threshold = 0.0

                    metrics = compute_classification_metrics(y_val, scores, is_probability=uses_prob)
                    predictions = (scores >= threshold).astype(int)

                    record = {
                        "dataset": "Wisconsin",
                        "missing_rate_target": TARGET_MISSING_RATE,
                        "split": split_number,
                        "mask_id": mask_number,
                        "mask_seed": mask_seed,
                        "unit_id": unit_id,
                        "imputation": "iterative_single",
                        "scaling": scaler_name,
                        "classifier": clf_name,
                        "auc": metrics["roc_auc"],
                        "f1": f1_score(y_val, predictions, zero_division=0),
                        "pr_auc": metrics["pr_auc"],
                        "train_missing_rate": float(train_mask.to_numpy().mean()),
                        "val_missing_rate": float(val_mask.to_numpy().mean()),
                    }
                    if uses_prob:
                        record.update({
                            "brier_score": metrics["brier_score"],
                            "log_loss": metrics["log_loss"],
                            "calibration_slope": metrics["calibration_slope"],
                            "calibration_intercept": metrics["calibration_intercept"],
                            "calibration_intercept_fixed_slope": metrics["calibration_intercept_fixed_slope"],
                        })
                    records.append(record)

        print(f"  WBCD split {split_number}/{len(cv_splits)}")

    return pd.DataFrame(records)


# =====================================================================
# PIMA
# =====================================================================
def load_pima(path: Path):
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
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for c in zero_cols:
        X.loc[X[c] == 0, c] = np.nan
    return X, y


def run_pima_iterative_single() -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("Pima: iterative_single at 20% MAR")
    print("=" * 72)

    X, y = load_pima(PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv")
    driver = "Age"
    missingness_targets = [c for c in X.columns if c != driver]
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED_CV)
    cv_splits = list(cv.split(X, y))

    records = []
    imputer_factory = lambda: IterativeImputer(
        random_state=SEED_IMPUTE,
        max_iter=40,
        tol=1e-3,
        sample_posterior=False,
        initial_strategy="median",
        skip_complete=False,
    )

    for split_number, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y.iloc[train_idx].to_numpy()
        y_val = y.iloc[val_idx].to_numpy()

        train_existing_na = X_train.isna()
        val_existing_na = X_val.isna()

        train_z, val_z = standardize_driver(X_train[driver], X_val[driver])
        alpha = calibrate_intercept(train_z, MAR_BETA, TARGET_MISSING_RATE)
        train_prob = expit(alpha + MAR_BETA * train_z.to_numpy())
        val_prob = expit(alpha + MAR_BETA * val_z.to_numpy())

        for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
            train_seed = mask_seed + split_number * 1000
            val_seed = train_seed + 100

            train_mask = generate_mask(X_train.index, train_prob, missingness_targets, train_seed)
            val_mask = generate_mask(X_val.index, val_prob, missingness_targets, val_seed)

            X_train_mar = apply_miss(X_train, train_mask)
            X_val_mar = apply_miss(X_val, val_mask)
            unit_id = f"split_{split_number}_mask_{mask_number}"

            imp = imputer_factory()
            X_train_imp = imp.fit_transform(X_train_mar)
            X_val_imp = imp.transform(X_val_mar)

            for scaler_name in SCALINGS:
                for clf_name in CLASSIFIERS:
                    scaler = make_scaler(scaler_name)
                    Xt_f = X_train_imp if scaler is None else scaler.fit_transform(X_train_imp)
                    Xv_f = X_val_imp if scaler is None else scaler.transform(X_val_imp)
                    model = make_classifier(clf_name)
                    model.fit(Xt_f, y_train)

                    if hasattr(model, "predict_proba"):
                        scores = model.predict_proba(Xv_f)[:, 1]
                        uses_prob = True
                        threshold = 0.50
                    else:
                        scores = model.decision_function(Xv_f)
                        uses_prob = False
                        threshold = 0.0

                    metrics = compute_classification_metrics(y_val, scores, is_probability=uses_prob)
                    predictions = (scores >= threshold).astype(int)

                    record = {
                        "dataset": "Pima Indians Diabetes",
                        "missing_rate_target": TARGET_MISSING_RATE,
                        "split": split_number,
                        "repeat": (split_number - 1) // 5 + 1,
                        "fold": (split_number - 1) % 5 + 1,
                        "mask_id": mask_number,
                        "mask_seed": mask_seed,
                        "unit_id": unit_id,
                        "imputation": "iterative_single",
                        "scaling": scaler_name,
                        "classifier": clf_name,
                        "auc": metrics["roc_auc"],
                        "f1": f1_score(y_val, predictions, zero_division=0),
                        "pr_auc": metrics["pr_auc"],
                        "train_simulated_missing_rate": float(train_mask.to_numpy().mean()),
                        "val_simulated_missing_rate": float(val_mask.to_numpy().mean()),
                        "train_existing_missing_cells": int(train_existing_na.sum().sum()),
                        "val_existing_missing_cells": int(val_existing_na.sum().sum()),
                        "mar_driver": driver,
                        "mar_beta": MAR_BETA,
                    }
                    if uses_prob:
                        record.update({
                            "brier_score": metrics["brier_score"],
                            "log_loss": metrics["log_loss"],
                            "calibration_slope": metrics["calibration_slope"],
                            "calibration_intercept": metrics["calibration_intercept"],
                            "calibration_intercept_fixed_slope": metrics["calibration_intercept_fixed_slope"],
                        })
                    records.append(record)

        print(f"  Pima split {split_number}/{len(cv_splits)}")

    return pd.DataFrame(records)


# =====================================================================
# APPEND + ANALYSIS
# =====================================================================
def append_rows(existing_path: Path, new_df: pd.DataFrame) -> pd.DataFrame:
    """Append new rows, dropping any pre-existing iterative_single rows first."""
    if existing_path.exists():
        existing = pd.read_csv(existing_path)
        existing = existing[existing["imputation"] != "iterative_single"]
    else:
        existing = pd.DataFrame()

    # Align columns: keep only columns present in existing, but add missing ones from new.
    combined = pd.concat([existing, new_df], ignore_index=True, sort=False)
    return combined


def main():
    wbcd_new = run_wbcd_iterative_single()
    pima_new = run_pima_iterative_single()

    print("\n" + "=" * 72)
    print("APPENDING RESULTS")
    print("=" * 72)

    # Legacy main result files: keep original column set (no pr_auc/calibration).
    legacy_wbcd = RESULTS_DIR / "wisconsin_mar20_all_classifiers.csv"
    legacy_pima = RESULTS_DIR / "pima_mar20_all_classifiers.csv"

    extra_cols = ["pr_auc", "brier_score", "log_loss", "calibration_slope",
                  "calibration_intercept", "calibration_intercept_fixed_slope"]
    wbcd_legacy = append_rows(legacy_wbcd, wbcd_new.drop(columns=[c for c in extra_cols if c in wbcd_new.columns]))
    pima_legacy = append_rows(legacy_pima, pima_new.drop(columns=[c for c in extra_cols if c in pima_new.columns]))

    wbcd_legacy.to_csv(legacy_wbcd, index=False)
    pima_legacy.to_csv(legacy_pima, index=False)
    print(f"  {legacy_wbcd}: {len(wbcd_legacy)} rows")
    print(f"  {legacy_pima}: {len(pima_legacy)} rows")

    # final_4imputation 4-imputation combined files (drop old iterative_single first).
    f4_wbcd = RESULTS_DIR / "final_4imputation" / "item1_20pct" / "wisconsin_mar20_4imputation_all_classifiers.csv"
    f4_pima = RESULTS_DIR / "final_4imputation" / "item1_20pct" / "pima_mar20_4imputation_all_classifiers.csv"

    if f4_wbcd.exists():
        wbcd_f4 = append_rows(f4_wbcd, wbcd_new)
        wbcd_f4.to_csv(f4_wbcd, index=False)
        print(f"  {f4_wbcd}: {len(wbcd_f4)} rows")
    if f4_pima.exists():
        pima_f4 = append_rows(f4_pima, pima_new)
        pima_f4.to_csv(f4_pima, index=False)
        print(f"  {f4_pima}: {len(pima_f4)} rows")

    # Stand-alone iterative_single files.
    f4_wbcd_single = RESULTS_DIR / "final_4imputation" / "item1_20pct" / "wisconsin_mar20_all_classifiers.csv"
    f4_pima_single = RESULTS_DIR / "final_4imputation" / "item1_20pct" / "pima_mar20_all_classifiers.csv"
    wbcd_new.to_csv(f4_wbcd_single, index=False)
    pima_new.to_csv(f4_pima_single, index=False)
    print(f"  {f4_wbcd_single}: {len(wbcd_new)} rows")
    print(f"  {f4_pima_single}: {len(pima_new)} rows")

    print("\nDone. Re-run analysis/export scripts separately to update tables.")


if __name__ == "__main__":
    main()
