"""External validation of the imputation × scaling × classifier study on Pima.

This is a separate experiment; it does not modify or overwrite Wisconsin outputs.
Run from anywhere: paths are resolved relative to this script's project location.
Expected project layout:
    project_root/data/raw/pima-indians-diabetes.csv
Outputs:
    project_root/results/pima_mar20_all_classifiers.csv
    project_root/results/pima_analysis/...

Design follows the Wisconsin protocol where possible: 5-fold CV × 5 repeats,
three matched MAR masks per split, mean/median/full MICE imputation,
no/standard/robust scaling, and logistic regression/random forest/RBF-SVM.
The MICE condition uses multiple imputation by chained equations (M=5) and
combines classifier predictions by probability pooling (Mertens et al., 2020),
not by Rubin's rules on model coefficients.
Pima has eight predictors, so seven predictors are eligible for simulated MAR
when Age is reserved as the fully observed MAR driver.

Important data policy:
In the commonly distributed Pima CSV, zero values in Glucose, BloodPressure,
SkinThickness, Insulin and BMI are treated as missing measurements. Zero is
retained for Pregnancies, DiabetesPedigreeFunction and Age. This is declared
explicitly because it differs from the complete Wisconsin source data.
Existing missing values and simulated MAR missingness are both imputed using
training-fold data only. No outcomes are imputed.
"""

from pathlib import Path
import argparse
import itertools
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.special import expit
import patsy
from scipy.stats import t as t_dist
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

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

# CONFIG
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
ANALYSIS_DIR = RESULTS_DIR / "pima_analysis"
PLOT_DIR = ANALYSIS_DIR / "plots"
RESULTS_FILE = RESULTS_DIR / "pima_mar20_all_classifiers.csv"

MASTER_SEED = 2026
SEED_CV = MASTER_SEED + 2
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4
TARGET_MISSING_RATE = 0.20
MAR_DRIVER = "Age"
MAR_BETA = 0.8
MASK_SEEDS = [3001, 3002, 3003]
N_SPLITS = 5
N_REPEATS = 5
N_BOOT = 5000
BOOT_SEED = 20261021
WCR_B = 9999
WCR_SEED = 20261021
NB_RHO = 0.25  # n_test / n_train for 5-fold CV
NB_DF = 25 - 1  # J - 1 splits
T_975 = float(t_dist.ppf(0.975, NB_DF))
N_MICE_IMPUTATIONS = 5

IMPUTATIONS = ["mean", "median", "iterative_single", "mice"]
SCALINGS = ["none", "standard", "robust"]
CLASSIFIERS = ["logistic_regression", "random_forest", "rbf_svm"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FACTORS = ["classifier", "imputation", "scaling"]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------- DATA LOADING --------------------------------
def load_pima(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find Pima data at {path}. Place pima-indians-diabetes.csv "
            "inside the project's data/raw folder, or update DATA_FILE."
        )
    df = pd.read_csv(path)
    # Accept common spelling variations but require the known Pima columns.
    df.columns = [str(c).strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        key = c.lower().replace("_", "").replace(" ", "")
        mapping = {
            "pregnancies": "Pregnancies",
            "glucose": "Glucose",
            "bloodpressure": "BloodPressure",
            "skinthickness": "SkinThickness",
            "insulin": "Insulin",
            "bmi": "BMI",
            "diabetespedigreefunction": "DiabetesPedigreeFunction",
            "age": "Age",
            "outcome": "Outcome",
            "class": "Outcome",
        }
        if key in mapping:
            rename[c] = mapping[key]
    df = df.rename(columns=rename)
    expected = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    ]
    missing_cols = sorted(set(expected) - set(df.columns))
    if missing_cols:
        raise ValueError(
            f"Missing expected Pima columns: {missing_cols}. Found: {df.columns.tolist()}"
        )
    df = df[expected].copy()
    for c in expected:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if df[expected].isna().any().any():
        # Predictor NAs are allowed and handled under the declared imputation policy;
        # outcome missingness is not allowed.
        if df["Outcome"].isna().any():
            raise ValueError(
                "Outcome contains missing values; resolve before analysis."
            )
    if not set(df["Outcome"].unique()).issubset({0, 1}) or df["Outcome"].nunique() != 2:
        raise ValueError("Outcome must be binary and coded 0/1.")
    X = df.drop(columns="Outcome").copy()
    y = df["Outcome"].astype(int).copy()
    # Treat physiologically implausible zero-coded measurements as missing.
    for c in ZERO_AS_MISSING:
        X.loc[X[c] == 0, c] = np.nan
    return X, y, df


X, y, raw_df = load_pima(DATA_FILE)
if MAR_DRIVER not in X.columns:
    raise ValueError(f"MAR driver {MAR_DRIVER} not found in predictors.")
if X[MAR_DRIVER].isna().any():
    raise ValueError(f"MAR driver {MAR_DRIVER} contains missing values after cleaning.")

MISSINGNESS_TARGETS = [c for c in X.columns if c != MAR_DRIVER]
print("=" * 72)
print("PIMA INDIANS DIABETES: EXTERNAL VALIDATION")
print("=" * 72)
print(f"Input: {DATA_FILE}")
print(f"Rows: {len(X)} | predictors: {X.shape[1]} | outcome prevalence: {y.mean():.3f}")
print("Zero-coded values recoded to missing:", ZERO_AS_MISSING)
print("Existing missing counts after recoding:\n", X.isna().sum().to_string())
print("MAR driver:", MAR_DRIVER)
print("Predictors eligible for simulated MAR:", MISSINGNESS_TARGETS)
print(f"Target simulated MAR rate: {TARGET_MISSING_RATE:.0%}; beta={MAR_BETA}")


# MAR HELPERS 
def standardize_driver(train_driver, val_driver):
    mean = train_driver.mean()
    std = train_driver.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        raise ValueError("MAR driver has zero or invalid training-fold SD.")
    return (train_driver - mean) / std, (val_driver - mean) / std


def calibrate_intercept(z, beta, target_rate):
    def objective(alpha):
        return float(expit(alpha + beta * np.asarray(z)).mean() - target_rate)

    return brentq(objective, -30, 30)


def generate_mar_mask(index, probabilities, columns, seed):
    rng = np.random.default_rng(seed)
    probs = np.tile(np.asarray(probabilities)[:, None], (1, len(columns)))
    return pd.DataFrame(rng.random(probs.shape) < probs, index=index, columns=columns)


def apply_missingness(X_part, mask):
    out = X_part.copy()
    for col in mask.columns:
        out.loc[mask[col], col] = np.nan
    return out


def make_imputer(method):
    if method == "mean":
        return SimpleImputer(strategy="mean", keep_empty_features=True)
    if method == "median":
        return SimpleImputer(strategy="median", keep_empty_features=True)
    if method == "mice":
        return IterativeImputer(
            random_state=SEED_IMPUTE,
            max_iter=40,
            tol=1e-3,
            initial_strategy="median",
            skip_complete=False,
            sample_posterior=True,
        )
    raise ValueError(f"Unknown imputation method: {method}")


def make_mice_imputers(n_imputations):
    """Return M independent IterativeImputer instances for full MICE."""
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=40,
            tol=1e-3,
            initial_strategy="median",
            skip_complete=False,
            sample_posterior=True,
        )
        for m in range(n_imputations)
    ]


def make_scaler(method):
    if method == "none":
        return None
    if method == "standard":
        return StandardScaler()
    if method == "robust":
        return RobustScaler()
    raise ValueError(f"Unknown scaling method: {method}")


def make_classifier(name):
    if name == "logistic_regression":
        return LogisticRegression(
            solver="liblinear", random_state=SEED_MODEL, max_iter=10000
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, random_state=SEED_MODEL, n_jobs=1
        )
    if name == "rbf_svm":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            random_state=SEED_MODEL,
        )
    raise ValueError(f"Unknown classifier: {name}")


def evaluate_imputation_accuracy_pima(
    X_val_imputed: np.ndarray,
    X_val_ground_truth: pd.DataFrame,
    val_mask: pd.DataFrame,
    feature_columns: list[str],
    X_train_for_sd: pd.DataFrame,
    zero_as_missing_cols: list[str],
) -> list[dict]:
    """Compute imputation accuracy on artificially MAR-masked validation entries.

    For Pima, only evaluates on cells that were (a) artificially masked by our
    MAR process AND (b) had a known ground-truth value before masking — i.e.
    excludes zero-coded pre-existing missingness whose true values are unknown.

    Returns one dict per feature with RMSE, MAE, and NRMSE (RMSE / training SD).
    """
    records = []
    for j, feat in enumerate(feature_columns):
        gt = X_val_ground_truth[feat].to_numpy(dtype=float)
        imp = X_val_imputed[:, j]

        # Identify which entries were artificially MAR-masked.
        if feat in val_mask.columns:
            mar_mask = val_mask[feat].to_numpy()
        else:
            mar_mask = np.zeros(len(gt), dtype=bool)

        # Exclude pre-existing zero-coded missingness from evaluation
        # because those ground-truth values are unknown.
        if feat in zero_as_missing_cols:
            # Original ground truth has NaN where zeros were recoded.
            known_gt = gt.copy()  # already NaN for zero-coded missings
            eval_idx = np.where(mar_mask & np.isfinite(known_gt))[0]
        else:
            # No pre-existing missingness; all MAR-masked entries are fair game.
            eval_idx = np.where(mar_mask)[0]

        if len(eval_idx) == 0:
            continue

        gt_eval = gt[eval_idx]
        imp_eval = imp[eval_idx]
        errors = imp_eval - gt_eval

        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mae = float(np.mean(np.abs(errors)))
        train_sd = float(X_train_for_sd[feat].std(ddof=1))
        nrmse = rmse / train_sd if train_sd > 1e-12 else np.nan

        records.append({
            "feature": feat,
            "n_masked_known_gt": int(len(eval_idx)),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "nrmse": round(nrmse, 6),
        })
    return records


# RUN EXPERIMENT
parser = argparse.ArgumentParser(description="Pima external validation and analysis.")
parser.add_argument(
    "--analysis-only",
    action="store_true",
    help="Skip model training and reuse existing results/pima_mar20_all_classifiers.csv.",
)
args, _ = parser.parse_known_args()

cv = RepeatedStratifiedKFold(
    n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
)
cv_splits = list(cv.split(X, y))

if args.analysis_only:
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Cannot find {RESULTS_FILE} for --analysis-only.")
    results_df = pd.read_csv(RESULTS_FILE)
    print(f"\nLoaded existing experiment results: {RESULTS_FILE}")
else:
    results = []
    imputation_accuracy_records: list[dict] = []

    for split_number, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y.iloc[train_idx].to_numpy()
        y_val = y.iloc[val_idx].to_numpy()

        train_z, val_z = standardize_driver(X_train[MAR_DRIVER], X_val[MAR_DRIVER])
        alpha = calibrate_intercept(train_z, MAR_BETA, TARGET_MISSING_RATE)
        train_prob = expit(alpha + MAR_BETA * train_z.to_numpy())
        val_prob = expit(alpha + MAR_BETA * val_z.to_numpy())

        for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
            train_seed = mask_seed + split_number * 1000
            val_seed = train_seed + 100
            train_mask = generate_mar_mask(
                X_train.index, train_prob, MISSINGNESS_TARGETS, train_seed
            )
            val_mask = generate_mar_mask(
                X_val.index, val_prob, MISSINGNESS_TARGETS, val_seed
            )
            X_train_mar = apply_missingness(X_train, train_mask)
            X_val_mar = apply_missingness(X_val, val_mask)
            if X_train_mar[MAR_DRIVER].isna().any() or X_val_mar[MAR_DRIVER].isna().any():
                raise AssertionError("MAR driver must remain observed.")
            unit_id = f"split_{split_number}_mask_{mask_number}"

            # Imputed matrices are reused across scaling/classifier conditions.
            # For MICE, M completed datasets are generated once and analysed
            # independently; predicted probabilities are pooled by averaging
            # (Mertens et al., 2020) before AUC/F1 computation.
            for imputation in IMPUTATIONS:
                if imputation == "mice":
                    mice_imputers = make_mice_imputers(N_MICE_IMPUTATIONS)
                    X_train_imp_list = [
                        imp.fit_transform(X_train_mar) for imp in mice_imputers
                    ]
                    X_val_imp_list = [imp.transform(X_val_mar) for imp in mice_imputers]
                    if not all(
                        np.isfinite(X_train_imp_list[m]).all()
                        and np.isfinite(X_val_imp_list[m]).all()
                        for m in range(N_MICE_IMPUTATIONS)
                    ):
                        raise ValueError(f"Non-finite imputed values: {unit_id}, mice")
                    # Imputation accuracy: mean of MICE draws vs ground truth.
                    X_val_mice_mean = np.mean(X_val_imp_list, axis=0)
                    acc_records = evaluate_imputation_accuracy_pima(
                        X_val_mice_mean, X_val, val_mask,
                        MISSINGNESS_TARGETS, X_train, ZERO_AS_MISSING,
                    )
                    for r in acc_records:
                        r["unit_id"] = unit_id
                        r["split"] = split_number
                        r["mask_id"] = mask_number
                        r["imputation"] = "mice"
                        imputation_accuracy_records.append(r)
                else:
                    imputer = make_imputer(imputation)
                    X_train_imp = imputer.fit_transform(X_train_mar)
                    X_val_imp = imputer.transform(X_val_mar)
                    if not (np.isfinite(X_train_imp).all() and np.isfinite(X_val_imp).all()):
                        raise ValueError(f"Non-finite imputed values: {unit_id}, {imputation}")
                    acc_records = evaluate_imputation_accuracy_pima(
                        X_val_imp, X_val, val_mask,
                        MISSINGNESS_TARGETS, X_train, ZERO_AS_MISSING,
                    )
                    for r in acc_records:
                        r["unit_id"] = unit_id
                        r["split"] = split_number
                        r["mask_id"] = mask_number
                        r["imputation"] = imputation
                        imputation_accuracy_records.append(r)

                for scaling in SCALINGS:
                    for classifier_name in CLASSIFIERS:
                        if imputation == "mice":
                            prob_list = []
                            for m in range(N_MICE_IMPUTATIONS):
                                scaler = make_scaler(scaling)
                                if scaler is None:
                                    X_train_final = X_train_imp_list[m]
                                    X_val_final = X_val_imp_list[m]
                                else:
                                    X_train_final = scaler.fit_transform(X_train_imp_list[m])
                                    X_val_final = scaler.transform(X_val_imp_list[m])
                                model = make_classifier(classifier_name)
                                model.fit(X_train_final, y_train)
                                if hasattr(model, "predict_proba"):
                                    prob_list.append(model.predict_proba(X_val_final)[:, 1])
                                    uses_probability = True
                                else:
                                    prob_list.append(model.decision_function(X_val_final))
                                    uses_probability = False
                            probabilities = np.mean(prob_list, axis=0)
                            threshold = 0.50 if uses_probability else 0.0
                        else:
                            scaler = make_scaler(scaling)
                            if scaler is None:
                                X_train_final, X_val_final = X_train_imp, X_val_imp
                            else:
                                X_train_final = scaler.fit_transform(X_train_imp)
                                X_val_final = scaler.transform(X_val_imp)
                            model = make_classifier(classifier_name)
                            model.fit(X_train_final, y_train)
                            if hasattr(model, "predict_proba"):
                                probabilities = model.predict_proba(X_val_final)[:, 1]
                                threshold = 0.50
                            else:
                                probabilities = model.decision_function(X_val_final)
                                threshold = 0.0
                        predictions = (probabilities >= threshold).astype(int)
                        results.append(
                            {
                                "dataset": "Pima Indians Diabetes",
                                "missing_rate_target": TARGET_MISSING_RATE,
                                "split": split_number,
                                "repeat": (split_number - 1) // N_SPLITS + 1,
                                "fold": (split_number - 1) % N_SPLITS + 1,
                                "mask_id": mask_number,
                                "mask_seed": mask_seed,
                                "unit_id": unit_id,
                                "imputation": imputation,
                                "scaling": scaling,
                                "classifier": classifier_name,
                                "auc": roc_auc_score(y_val, probabilities),
                                "f1": f1_score(y_val, predictions, zero_division=0),
                                "train_simulated_missing_rate": float(
                                    train_mask.to_numpy().mean()
                                ),
                                "val_simulated_missing_rate": float(
                                    val_mask.to_numpy().mean()
                                ),
                                "train_existing_missing_cells": int(
                                    X_train.isna().sum().sum()
                                ),
                                "val_existing_missing_cells": int(X_val.isna().sum().sum()),
                                "mar_driver": MAR_DRIVER,
                                "mar_beta": MAR_BETA,
                            }
                        )
        print(f"Completed split {split_number}/{len(cv_splits)}")

    results_df = pd.DataFrame(results)
expected_rows = (
    len(cv_splits)
    * len(MASK_SEEDS)
    * len(IMPUTATIONS)
    * len(SCALINGS)
    * len(CLASSIFIERS)
)
if len(results_df) != expected_rows:
    raise AssertionError(f"Expected {expected_rows} rows, found {len(results_df)}")
if not np.isfinite(results_df["auc"].to_numpy()).all():
    raise ValueError("AUC has NaN or infinite values.")
if not results_df["auc"].between(0, 1).all():
    raise ValueError("AUC outside [0,1].")
if "pr_auc" in results_df.columns:
    finite_pr = np.isfinite(results_df["pr_auc"].to_numpy())
    if not finite_pr.all():
        n_nan = int((~finite_pr).sum())
        print(f"  Warning: {n_nan} rows have missing PR-AUC; these will be excluded from PR-AUC summaries.")
    else:
        if not results_df["pr_auc"].between(0, 1).all():
            raise ValueError("PR-AUC outside [0,1].")
if results_df.duplicated(subset=["unit_id"] + FACTORS).any():
    raise AssertionError("Duplicate condition within an evaluation unit.")
counts = results_df.groupby("unit_id").size()
if not counts.eq(36).all():
    raise AssertionError(
        "Every split-mask unit must contain all 36 factor combinations."
    )
if not args.analysis_only:
    results_df.to_csv(RESULTS_FILE, index=False)
    print(f"\nExperiment saved: {RESULTS_FILE}")

    # Save imputation-accuracy summary.
    if imputation_accuracy_records:
        acc_df = pd.DataFrame(imputation_accuracy_records)
        supp_dir = RESULTS_DIR / "supplementary_tables"
        supp_dir.mkdir(parents=True, exist_ok=True)
        acc_out = supp_dir / "imputation_accuracy_rmse.csv"
        acc_df.to_csv(acc_out, index=False)
        print(f"Imputation accuracy saved: {acc_out.resolve()}")

        # Aggregate summary.
        acc_summary = (
            acc_df.groupby(["imputation", "feature"], observed=True)
            .agg(
                n_units=("unit_id", "count"),
                total_masked_known_gt=("n_masked_known_gt", "sum"),
                rmse_mean=("rmse", "mean"),
                mae_mean=("mae", "mean"),
                nrmse_mean=("nrmse", "mean"),
                nrmse_sd=("nrmse", "std"),
            )
            .reset_index()
            .round(6)
        )
        print("\nPima Imputation NRMSE (normalised by training SD) — lower is better:")
        print(acc_summary.to_string(index=False))
print(
    f"Rows: {len(results_df)}; units: {results_df['unit_id'].nunique()}; splits: {len(cv_splits)}"
)

# STATISTICAL ANALYSIS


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
            ssr_full_b = float(np.sum((y_star - X_arr @ (P_full @ y_star)) ** 2))
            ssr_r_b = float(np.sum((y_star - X_r @ (P_r @ y_star)) ** 2))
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


df = results_df.copy()
# Full factorial model, clustered by CV split. Coefficient SEs remain exploratory.
formula = "auc ~ C(classifier, Sum) * C(imputation, Sum) * C(scaling, Sum)"
fit = smf.ols(formula, data=df).fit(
    cov_type="cluster", cov_kwds={"groups": df["split"], "use_correction": True}
)
(ANALYSIS_DIR / "factorial_model_summary.txt").write_text(
    fit.summary().as_text(), encoding="utf-8"
)

# Wild cluster bootstrap joint tests (Reviewer 2 small-sample correction).
wcb_table = wild_cluster_bootstrap_f_table(df, formula, B=WCR_B, seed=WCR_SEED)
old_wald = fit.wald_test_terms(skip_single=False)
old_p = old_wald.table["pvalue"].to_dict()
wcb_table["p_crv1"] = wcb_table["term"].map(old_p)
wcb_table = wcb_table[["term", "df", "f_stat", "p_wcb", "p_crv1"]]
wcb_table.to_csv(ANALYSIS_DIR / "factorial_wald_tests.csv", index=False)

ci = fit.conf_int()
pd.DataFrame(
    {
        "term": fit.params.index,
        "estimate": fit.params.values,
        "cluster_robust_se": fit.bse.values,
        "ci95_lower": ci[0].values,
        "ci95_upper": ci[1].values,
        "p_value": fit.pvalues.values,
    }
).to_csv(ANALYSIS_DIR / "factorial_coefficients.csv", index=False)

cell_summary = summarize_condition_metric(df, metric="auc", factors=FACTORS)
cell_summary.to_csv(ANALYSIS_DIR / "auc_condition_summary.csv", index=False)

table3_pima = build_table3_format(cell_summary, metric="auc")
table3_pima.to_csv(ANALYSIS_DIR / "table3_pima_auc_by_condition.csv", index=False)
(ANALYSIS_DIR / "table3_pima_auc_by_condition.md").write_text(
    "# Table 3 (Pima): Mean (SD) ROC-AUC by Condition\n\n"
    + dataframe_to_markdown(table3_pima)
    + "\n",
    encoding="utf-8",
)

# Full format: Mean (SD) | Median [IQR].
table3_pima_full = build_table3_format(cell_summary, metric="auc", full=True)
table3_pima_full.to_csv(ANALYSIS_DIR / "table3_pima_auc_full.csv", index=False)
(ANALYSIS_DIR / "table3_pima_auc_full.md").write_text(
    "# Table 3 (Pima): Mean (SD) | Median [IQR] ROC-AUC by Condition\n\n"
    + dataframe_to_markdown(table3_pima_full)
    + "\n",
    encoding="utf-8",
)

if "pr_auc" in df.columns:
    supp_dir = RESULTS_DIR / "supplementary_tables"
    supp_dir.mkdir(parents=True, exist_ok=True)
    prauc_summary_pima = summarize_condition_metric(df, metric="pr_auc", factors=FACTORS)
    table_s2 = build_table3_format(prauc_summary_pima, metric="pr_auc")
    table_s2.to_csv(supp_dir / "table_s2_pima_pr_auc_by_condition.csv", index=False)
    (supp_dir / "table_s2_pima_pr_auc_by_condition.md").write_text(
        "# Supplementary Table S2 (Pima): Mean (SD) PR-AUC by Condition\n\n"
        + dataframe_to_markdown(table_s2)
        + "\n",
        encoding="utf-8",
    )
    # Full format.
    table_s2_full = build_table3_format(prauc_summary_pima, metric="pr_auc", full=True)
    table_s2_full.to_csv(supp_dir / "table_s2_pima_pr_auc_full.csv", index=False)
    (supp_dir / "table_s2_pima_pr_auc_full.md").write_text(
        "# Supplementary Table S2 (Pima): Mean (SD) | Median [IQR] PR-AUC by Condition\n\n"
        + dataframe_to_markdown(table_s2_full)
        + "\n",
        encoding="utf-8",
    )


def contrast_table(data, factor, extra_grouping=None, baseline=None):
    """
    Pairwise level contrasts, matched within unit, with Nadeau & Bengio (2003)
    corrected resampled t-test inference. Positive differences favour level_a
    (or the non-baseline level when ``baseline`` is supplied).
    """
    extra_grouping = list(extra_grouping or [])
    group_cols = ["split", "unit_id"] + extra_grouping + [factor]
    means = data.groupby(group_cols, observed=True)["auc"].mean().reset_index()
    levels = sorted(means[factor].astype(str).unique())
    output = []

    if baseline is not None and baseline in levels:
        pairs = [(level, baseline) for level in levels if level != baseline]
    else:
        pairs = list(itertools.combinations(levels, 2))

    for a, b in pairs:
        sub = means[means[factor].astype(str).isin([a, b])]
        idx_cols = ["split", "unit_id"] + extra_grouping
        wide = sub.pivot(index=idx_cols, columns=factor, values="auc").reset_index()
        if a not in wide.columns or b not in wide.columns:
            continue
        wide["difference"] = wide[a] - wide[b]
        group_iter = (
            wide.groupby(extra_grouping, observed=True, dropna=False)
            if extra_grouping
            else [((), wide)]
        )
        for group_key, g in group_iter:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            split_diffs = g.groupby("split")["difference"].mean().dropna().to_numpy()
            if len(split_diffs) < 2:
                continue
            nb = nadeau_bengio_stats(split_diffs)
            if nb is None:
                continue
            row = {
                "factor": factor,
                "level_a": a,
                "level_b": b,
                "contrast": f"{a} - {b}",
                "n_splits": int(len(split_diffs)),
                **nb,
            }
            row.update(dict(zip(extra_grouping, group_key)))
            output.append(row)
    out = pd.DataFrame(output)
    if not out.empty:
        out["holm_p_nb"] = multipletests(out["p_nb"], method="holm")[1]
    return out


def compute_oracle_auc_pima(
    X_raw: pd.DataFrame, y_raw: pd.Series, splits: list
) -> pd.DataFrame:
    """No-simulated-MAR MICE baseline ROC-AUC on original Pima data per split/clf/scaling."""
    records = []
    for split_number, (train_idx, val_idx) in enumerate(splits, start=1):
        X_tr = X_raw.iloc[train_idx]
        X_va = X_raw.iloc[val_idx]
        y_tr = y_raw.iloc[train_idx].to_numpy()
        y_va = y_raw.iloc[val_idx].to_numpy()

        mice_imps = make_mice_imputers(N_MICE_IMPUTATIONS)
        Xt_list = [imp.fit_transform(X_tr) for imp in mice_imps]
        Xv_list = [imp.transform(X_va) for imp in mice_imps]

        for scaling in SCALINGS:
            for clf_name in CLASSIFIERS:
                prob_list = []
                for m in range(N_MICE_IMPUTATIONS):
                    scaler = make_scaler(scaling)
                    if scaler is None:
                        Xt_f, Xv_f = Xt_list[m], Xv_list[m]
                    else:
                        Xt_f = scaler.fit_transform(Xt_list[m])
                        Xv_f = scaler.transform(Xv_list[m])
                    model = make_classifier(clf_name)
                    model.fit(Xt_f, y_tr)
                    if hasattr(model, "predict_proba"):
                        prob_list.append(model.predict_proba(Xv_f)[:, 1])
                    else:
                        prob_list.append(model.decision_function(Xv_f))
                scores = np.mean(prob_list, axis=0)
                records.append(
                    {
                        "split": split_number,
                        "classifier": clf_name,
                        "scaling": scaling,
                        "auc_oracle": roc_auc_score(y_va, scores),
                    }
                )
    return pd.DataFrame(records)


paired_main = pd.concat([contrast_table(df, f) for f in FACTORS], ignore_index=True)
paired_main.to_csv(ANALYSIS_DIR / "paired_main_effects.csv", index=False)
paired_scaling = contrast_table(df, "scaling", ["classifier"], baseline="none")
paired_scaling.to_csv(ANALYSIS_DIR / "paired_scaling_by_classifier.csv", index=False)
paired_scaling_by_imputation = contrast_table(
    df, "scaling", ["classifier", "imputation"], baseline="none"
)
paired_scaling_by_imputation.to_csv(
    ANALYSIS_DIR / "paired_scaling_by_classifier_imputation.csv", index=False
)
contrast_table(df, "imputation", ["classifier", "scaling"]).to_csv(
    ANALYSIS_DIR / "paired_imputation_by_classifier_scaling.csv", index=False
)

oracle_cache = ANALYSIS_DIR / "oracle_auc_baseline.csv"
if args.analysis_only and oracle_cache.exists():
    oracle_pima = pd.read_csv(oracle_cache)
else:
    oracle_pima = compute_oracle_auc_pima(X, y, cv_splits)
    oracle_pima.to_csv(oracle_cache, index=False)

df_loss = df.merge(oracle_pima, on=["split", "classifier", "scaling"], how="left")
df_loss["auc_loss"] = df_loss["auc_oracle"] - df_loss["auc"]
loss_split_pima = (
    df_loss.groupby(["split", "classifier", "imputation"], observed=True)["auc_loss"]
    .mean()
    .reset_index()
)
loss_rows_pima = []
for (clf, imp), g in loss_split_pima.groupby(["classifier", "imputation"], observed=True):
    vals = g.groupby("split")["auc_loss"].mean().sort_index().to_numpy()
    if len(vals) < 2:
        continue
    nb = nadeau_bengio_stats(vals)
    if nb is None:
        continue
    loss_rows_pima.append({"classifier": clf, "imputation": imp, **nb})
loss_pima_df = pd.DataFrame(loss_rows_pima)
if not loss_pima_df.empty:
    loss_pima_df.to_csv(ANALYSIS_DIR / "discrimination_loss_vs_oracle.csv", index=False)


# Robustness summaries by repeat and mask seed.
def robustness_summary(group, label):
    means = (
        group.groupby(FACTORS, observed=True)["auc"]
        .mean()
        .reset_index()
        .sort_values("auc", ascending=False)
    )
    best, worst = means.iloc[0], means.iloc[-1]
    return {
        label: group[label].iloc[0],
        "n_evaluations": len(group),
        "best_classifier": best["classifier"],
        "best_imputation": best["imputation"],
        "best_scaling": best["scaling"],
        "best_mean_auc": float(best["auc"]),
        "worst_mean_auc": float(worst["auc"]),
        "best_minus_worst_auc": float(best["auc"] - worst["auc"]),
    }


pd.DataFrame([robustness_summary(g, "repeat") for _, g in df.groupby("repeat")]).to_csv(
    ANALYSIS_DIR / "robustness_by_repeat.csv", index=False
)
pd.DataFrame(
    [robustness_summary(g, "mask_seed") for _, g in df.groupby("mask_seed")]
).to_csv(ANALYSIS_DIR / "robustness_by_mask_seed.csv", index=False)

# ------------------------------ PLOTS ----------------------------------

# Fig. 7: Paired-difference forest plot for scaling effects + baseline loss panel.
# Does NOT show raw cell means; those are reserved for Fig. 6.
if not paired_scaling_by_imputation.empty:
    plot_scaling_paired_differences(
        paired_scaling_by_imputation,
        loss_df=loss_pima_df if not loss_pima_df.empty else None,
        out_path=PLOT_DIR / "fig7_scaling_paired_differences.png",
        title="Pima: Scaling effects and no-simulated-MAR baseline loss",
        dataset_label="Pima",
        loss_panel_title="Pima: Loss relative to unmasked MICE baseline (no simulated MAR)",
        loss_xlabel="Discrimination loss ΔROC-AUC = AUC_baseline − AUC_condition (95% NB CI)",
    )

# Keep the original mean±SD line plot available as a supplementary figure.
plot_scaling_lines(
    df,
    out_path=PLOT_DIR / "supp_scaling_mean_sd_lines.png",
    title="Pima: ROC-AUC by scaling, classifier and imputation (mean ± SD)",
    ylabel="ROC-AUC (mean ± SD)",
)

# Fig. 6: 3×3 heatmap of cell means per classifier from shared summary.
plot_condition_heatmaps(
    cell_summary,
    out_path=PLOT_DIR / "auc_condition_heatmaps.png",
    title="Pima: mean ROC-AUC across matched evaluation units",
    metric="auc",
)

classifiers = resolve_classifier_order(df["classifier"].unique())
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot(
    [df.loc[df["classifier"] == c, "auc"].to_numpy() for c in classifiers],
    tick_labels=[format_classifier_label(c) for c in classifiers],
    showfliers=False,
)
ax.set_ylabel("ROC-AUC")
ax.set_title("Pima: ROC-AUC distributions by classifier")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(
    PLOT_DIR / "auc_distributions_by_classifier.png", dpi=200, bbox_inches="tight"
)
plt.close(fig)

print("\nSTATISTICAL ANALYSIS COMPLETE")
print("Factorial tests:", ANALYSIS_DIR / "factorial_wald_tests.csv")
print("Paired comparisons:", ANALYSIS_DIR / "paired_main_effects.csv")
print("Condition summary:\n", cell_summary.head(10).round(4).to_string(index=False))
print("Plots:", PLOT_DIR)
print(
    "\nInterpretation note: CV splits overlap, and there are only 25 split clusters. "
    "Joint factorial tests use a restricted wild cluster bootstrap (Rademacher weights, B=9999, seed=20261021). "
    "Paired contrasts use the Nadeau & Bengio (2003) corrected resampled t-test (rho=0.25, df=24). "
    "P-values remain supportive, not definitive. Pima also has pre-existing zero-coded missing measurements, handled under the explicit policy above; compare cross-dataset effect patterns, not raw AUC levels alone."
)
