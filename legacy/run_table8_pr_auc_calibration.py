"""Table 8: PR-AUC + calibration metrics at 20% MAR, 4 imputations x 3 scalings, WBCD & Pima.

Runs ONLY mean / median / mice (M=5, probability pooling) at 20% MAR; the
iterative_single rows are loaded from the existing standalone files:
    results/final_4imputation/item1_20pct/wisconsin_mar20_all_classifiers.csv
    results/final_4imputation/item1_20pct/pima_mar20_all_classifiers.csv

Metrics per evaluation:
    - PR-AUC (average precision) for ALL classifiers (LR, RF, RBF-SVM).
    - Brier score, log loss, calibration slope, calibration intercept
      (and fixed-slope intercept) for probability classifiers (LR, RF).

Design: 25 repeated 5-fold CV splits x 3 MAR mask seeds = 75 units;
4 imputations x 3 scalings x 3 classifiers = 36 conditions per unit.

Outputs (results/table8_metrics/):
    wbcd_mar20_pr_auc_calibration_raw.csv     -- raw rows, 2700
    pima_mar20_pr_auc_calibration_raw.csv     -- raw rows, 2700
    table_8_wbcd_pr_auc_calibration.csv       -- Mean (SD) | Median [IQR]
    table_8_pima_pr_auc_calibration.csv        -- Mean (SD) | Median [IQR]
    table_8_combined_wbcd_pima.csv             -- both datasets, Dataset column
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import warnings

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
from sklearn.metrics import f1_score
from joblib import Parallel, delayed

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibration_metrics import compute_classification_metrics
from reporting_utils import build_table3_format, summarize_condition_metric

warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================================
# CONFIG
# =====================================================================
MASTER_SEED = 2026
SEED_CV = MASTER_SEED + 2
SEED_MISSING_WBCD = MASTER_SEED + 1
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4

TARGET_MISSING_RATE = 0.20
MAR_BETA = 0.8
MASK_SEEDS = [3001, 3002, 3003]
N_MICE_IMPUTATIONS = 5

IMPUTATIONS_TO_RUN = ["mean", "median", "mice"]  # iterative_single loaded from file
SCALINGS = ["none", "standard", "robust"]
CLASSIFIERS = ["logistic_regression", "random_forest", "rbf_svm"]
N_JOBS = -1

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
F4_DIR = RESULTS_DIR / "final_4imputation" / "item1_20pct"
OUT_DIR = RESULTS_DIR / "table8_metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# HELPERS (module level, picklable)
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
    raise ValueError(f"Unknown imputation: {method}")


def make_mice(n):
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=40,
            tol=1e-3,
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
    raise ValueError(method)


def make_classifier(name):
    if name == "logistic_regression":
        return LogisticRegression(solver="liblinear", random_state=SEED_MODEL, max_iter=10000)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=SEED_MODEL, n_jobs=1)
    if name == "rbf_svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED_MODEL)
    raise ValueError(name)


def _evaluate_condition(y_val, scores, uses_prob, threshold, record_extra):
    metrics = compute_classification_metrics(y_val, scores, is_probability=uses_prob)
    predictions = (scores >= threshold).astype(int)
    rec = {
        "auc": metrics["roc_auc"],
        "f1": f1_score(y_val, predictions, zero_division=0),
        "pr_auc": metrics["pr_auc"],
        "brier_score": metrics["brier_score"],
        "log_loss": metrics["log_loss"],
        "calibration_slope": metrics["calibration_slope"],
        "calibration_intercept": metrics["calibration_intercept"],
        "calibration_intercept_fixed_slope": metrics["calibration_intercept_fixed_slope"],
    }
    rec.update(record_extra)
    return rec


def _run_simple_branch(X_train_mar, X_val_mar, y_train, y_val, base, records):
    """Evaluate mean and median single imputations for one (split, mask) unit."""
    for imp_name in ["mean", "median"]:
        imp = make_imputer(imp_name)
        Xt_imp = imp.fit_transform(X_train_mar)
        Xv_imp = imp.transform(X_val_mar)
        for scaler_name in SCALINGS:
            for clf_name in CLASSIFIERS:
                scaler = make_scaler(scaler_name)
                Xt_f = Xt_imp if scaler is None else scaler.fit_transform(Xt_imp)
                Xv_f = Xv_imp if scaler is None else scaler.transform(Xv_imp)
                model = make_classifier(clf_name)
                model.fit(Xt_f, y_train)
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(Xv_f)[:, 1]
                    uses_prob = True
                else:
                    scores = model.decision_function(Xv_f)
                    uses_prob = False
                threshold = 0.50 if uses_prob else 0.0
                rec = _evaluate_condition(
                    y_val, scores, uses_prob, threshold,
                    {**base, "imputation": imp_name,
                     "scaling": scaler_name, "classifier": clf_name},
                )
                records.append(rec)


def _run_mice_branch(X_train_mar, X_val_mar, y_train, y_val, base, records):
    """Evaluate MICE (M=5, probability pooling) for one (split, mask) unit."""
    mice_imps = make_mice(N_MICE_IMPUTATIONS)
    Xt_list = [imp.fit_transform(X_train_mar) for imp in mice_imps]
    Xv_list = [imp.transform(X_val_mar) for imp in mice_imps]
    for scaler_name in SCALINGS:
        for clf_name in CLASSIFIERS:
            score_list = []
            uses_prob = None
            for m in range(N_MICE_IMPUTATIONS):
                scaler = make_scaler(scaler_name)
                Xt_f = Xt_list[m] if scaler is None else scaler.fit_transform(Xt_list[m])
                Xv_f = Xv_list[m] if scaler is None else scaler.transform(Xv_list[m])
                model = make_classifier(clf_name)
                model.fit(Xt_f, y_train)
                if hasattr(model, "predict_proba"):
                    score_list.append(model.predict_proba(Xv_f)[:, 1])
                    uses_prob = True
                else:
                    score_list.append(model.decision_function(Xv_f))
                    uses_prob = False
            scores = np.mean(score_list, axis=0)
            threshold = 0.50 if uses_prob else 0.0
            rec = _evaluate_condition(
                y_val, scores, uses_prob, threshold,
                {**base, "imputation": "mice",
                 "scaling": scaler_name, "classifier": clf_name},
            )
            records.append(rec)


# =====================================================================
# PER-UNIT WORKERS
# =====================================================================
def process_unit_wbcd(split_number, train_idx, val_idx, X_df, y_series, incomplete_preds):
    driver = "radius_mean"
    X_train_df = X_df.iloc[train_idx].copy()
    X_val_df = X_df.iloc[val_idx].copy()
    y_train = y_series.iloc[train_idx].to_numpy()
    y_val = y_series.iloc[val_idx].to_numpy()

    train_z, val_z = standardize_driver(X_train_df[driver], X_val_df[driver])
    alpha = calibrate_intercept(train_z, MAR_BETA, TARGET_MISSING_RATE)
    train_prob = expit(alpha + MAR_BETA * train_z.to_numpy())
    val_prob = expit(alpha + MAR_BETA * val_z.to_numpy())

    records = []
    for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
        train_seed = mask_seed + split_number * 1000
        val_seed = train_seed + 100
        train_mask = generate_mask(X_train_df.index, train_prob, incomplete_preds, train_seed)
        val_mask = generate_mask(X_val_df.index, val_prob, incomplete_preds, val_seed)
        X_train_mar = apply_miss(X_train_df, train_mask)
        X_val_mar = apply_miss(X_val_df, val_mask)
        unit_id = f"split_{split_number}_mask_{mask_number}"
        base = {
            "dataset": "Wisconsin",
            "missing_rate_target": TARGET_MISSING_RATE,
            "split": split_number,
            "mask_id": mask_number,
            "mask_seed": mask_seed,
            "unit_id": unit_id,
            "train_missing_rate": float(train_mask.to_numpy().mean()),
            "val_missing_rate": float(val_mask.to_numpy().mean()),
        }
        _run_simple_branch(X_train_mar, X_val_mar, y_train, y_val, base, records)
        _run_mice_branch(X_train_mar, X_val_mar, y_train, y_val, base, records)
    return records


def process_unit_pima(split_number, train_idx, val_idx, X_df, y_series):
    driver = "Age"
    targets = [c for c in X_df.columns if c != driver]

    X_train_df = X_df.iloc[train_idx].copy()
    X_val_df = X_df.iloc[val_idx].copy()
    y_train = y_series.iloc[train_idx].to_numpy()
    y_val = y_series.iloc[val_idx].to_numpy()

    train_z, val_z = standardize_driver(X_train_df[driver], X_val_df[driver])
    alpha = calibrate_intercept(train_z, MAR_BETA, TARGET_MISSING_RATE)
    train_prob = expit(alpha + MAR_BETA * train_z.to_numpy())
    val_prob = expit(alpha + MAR_BETA * val_z.to_numpy())

    records = []
    for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
        train_seed = mask_seed + split_number * 1000
        val_seed = train_seed + 100
        train_mask = generate_mask(X_train_df.index, train_prob, targets, train_seed)
        val_mask = generate_mask(X_val_df.index, val_prob, targets, val_seed)
        X_train_mar = apply_miss(X_train_df, train_mask)
        X_val_mar = apply_miss(X_val_df, val_mask)
        unit_id = f"split_{split_number}_mask_{mask_number}"
        base = {
            "dataset": "Pima Indians Diabetes",
            "missing_rate_target": TARGET_MISSING_RATE,
            "split": split_number,
            "repeat": (split_number - 1) // 5 + 1,
            "fold": (split_number - 1) % 5 + 1,
            "mask_id": mask_number,
            "mask_seed": mask_seed,
            "unit_id": unit_id,
            "train_simulated_missing_rate": float(train_mask.to_numpy().mean()),
            "val_simulated_missing_rate": float(val_mask.to_numpy().mean()),
            "mar_driver": driver,
            "mar_beta": MAR_BETA,
        }
        _run_simple_branch(X_train_mar, X_val_mar, y_train, y_val, base, records)
        _run_mice_branch(X_train_mar, X_val_mar, y_train, y_val, base, records)
    return records


# =====================================================================
# MAIN
# =====================================================================
def load_iterative_single(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df["imputation"] == "iterative_single"].copy()


def build_table8_long(raw: pd.DataFrame) -> pd.DataFrame:
    """Long Table 8: Metric x Classifier x Imputation rows; scaling columns formatted."""
    out = []
    for metric in ["pr_auc", "brier_score", "log_loss",
                   "calibration_slope", "calibration_intercept"]:
        sub = raw if metric == "pr_auc" else raw[raw[metric].notna()]
        if sub.empty:
            continue
        summary = summarize_condition_metric(sub, metric=metric)
        table = build_table3_format(summary, metric=metric, full=True)
        table.insert(0, "Metric", metric)
        out.append(table)
    return pd.concat(out, ignore_index=True)


def main():
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED_CV)

    # ---------------- WBCD ----------------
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
    X_wbcd = ws.drop(columns="diagnosis")
    y_wbcd = ws["diagnosis"]

    driver = "radius_mean"
    rng_targets = np.random.default_rng(SEED_MISSING_WBCD)
    incomplete_preds = sorted(
        rng_targets.choice(
            [c for c in X_wbcd.columns if c != driver],
            size=10, replace=False,
        ).tolist()
    )
    cv_splits = list(cv.split(X_wbcd, y_wbcd))

    print("WBCD: mean/median/mice at 20%% MAR, 75 units, n_jobs=%d" % N_JOBS)
    t0 = time.time()
    tasks = [
        (sn, ti, vi, X_wbcd, y_wbcd, incomplete_preds)
        for sn, (ti, vi) in enumerate(cv_splits, start=1)
    ]
    outputs = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(process_unit_wbcd)(*t) for t in tasks
    )
    wbcd_new = pd.DataFrame([r for unit in outputs for r in unit])
    print("  done in %.1fs (%d rows)" % (time.time() - t0, len(wbcd_new)))

    # ---------------- PIMA ----------------
    df_pima = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv")
    df_pima.columns = [str(c).strip() for c in df_pima.columns]
    ren = {}
    for c in df_pima.columns:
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
    df_pima = df_pima.rename(columns=ren)
    expected = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
    ]
    df_pima = df_pima[expected].copy()
    for c in expected:
        df_pima[c] = pd.to_numeric(df_pima[c], errors="raise")
    X_pima = df_pima.drop(columns="Outcome").copy()
    y_pima = df_pima["Outcome"].astype(int).copy()
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        X_pima.loc[X_pima[c] == 0, c] = np.nan

    cv_splits_pima = list(cv.split(X_pima, y_pima))

    print("Pima: mean/median/mice at 20%% MAR, 75 units, n_jobs=%d" % N_JOBS)
    t0 = time.time()
    tasks = [
        (sn, ti, vi, X_pima, y_pima)
        for sn, (ti, vi) in enumerate(cv_splits_pima, start=1)
    ]
    outputs = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(process_unit_pima)(*t) for t in tasks
    )
    pima_new = pd.DataFrame([r for unit in outputs for r in unit])
    print("  done in %.1fs (%d rows)" % (time.time() - t0, len(pima_new)))

    # ---------------- MERGE WITH EXISTING iterative_single ----------------
    it_wbcd = load_iterative_single(F4_DIR / "wisconsin_mar20_all_classifiers.csv")
    it_pima = load_iterative_single(F4_DIR / "pima_mar20_all_classifiers.csv")

    wbcd_raw = pd.concat([it_wbcd, wbcd_new], ignore_index=True, sort=False)
    pima_raw = pd.concat([it_pima, pima_new], ignore_index=True, sort=False)

    for name, raw in [("wbcd", wbcd_raw), ("pima", pima_raw)]:
        n_expected = 75 * 4 * 3 * 3
        assert len(raw) == n_expected, f"{name}: got {len(raw)} rows, expected {n_expected}"
        counts = raw.groupby(["split", "mask_id"]).size()
        assert counts.eq(36).all(), f"{name}: not 36 conditions per unit"
        assert raw["pr_auc"].notna().all() and raw["auc"].notna().all()
        cal_cols = ["brier_score", "log_loss", "calibration_slope",
                    "calibration_intercept", "calibration_intercept_fixed_slope"]
        prob_mask = raw["classifier"].isin(["logistic_regression", "random_forest"])
        assert raw.loc[prob_mask, cal_cols].notna().all().all(), f"{name}: NaNs in calibration"

    raw_cols = [
        "dataset", "split", "mask_id", "mask_seed", "unit_id",
        "imputation", "scaling", "classifier",
        "pr_auc", "brier_score", "log_loss",
        "calibration_slope", "calibration_intercept",
        "calibration_intercept_fixed_slope", "auc", "f1",
    ]
    wbcd_raw[raw_cols].to_csv(OUT_DIR / "wbcd_mar20_pr_auc_calibration_raw.csv", index=False)
    pima_raw[raw_cols].to_csv(OUT_DIR / "pima_mar20_pr_auc_calibration_raw.csv", index=False)
    print("Raw saved: %s (%d rows)" % (OUT_DIR / "wbcd_mar20_pr_auc_calibration_raw.csv", len(wbcd_raw)))
    print("Raw saved: %s (%d rows)" % (OUT_DIR / "pima_mar20_pr_auc_calibration_raw.csv", len(pima_raw)))

    # TABLE 8 SUMMARIES
    table_wbcd = build_table8_long(wbcd_raw)
    table_pima = build_table8_long(pima_raw)

    # No empty cells allowed.
    for tbl in (table_wbcd, table_pima):
        value_cols = [c for c in tbl.columns if c not in ("Metric", "Classifier", "Imputation")]
        for c in value_cols:
            bad = tbl[c].astype(str).str.strip().eq("") | tbl[c].isna()
            assert not bad.any(), f"Empty cell in column {c}"

    table_wbcd.to_csv(OUT_DIR / "table_8_wbcd_pr_auc_calibration.csv", index=False)
    table_pima.to_csv(OUT_DIR / "table_8_pima_pr_auc_calibration.csv", index=False)

    table_wbcd.insert(0, "Dataset", "WBCD")
    table_pima.insert(0, "Dataset", "Pima")
    combined = pd.concat([table_wbcd, table_pima], ignore_index=True)
    combined.to_csv(OUT_DIR / "table_8_combined_wbcd_pima.csv", index=False)
    print("Table 8 saved: %s (%d rows)" % (OUT_DIR / "table_8_combined_wbcd_pima.csv", len(combined)))
    print("Metrics covered:", sorted(combined["Metric"].unique()))


if __name__ == "__main__":
    main()
