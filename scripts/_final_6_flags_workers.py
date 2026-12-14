"""Picklable workers and helpers for export_final_6_flags.py.

Placed in a separate module so that joblib/loky can serialize the worker
functions by module reference, avoiding __main__ pickling issues.
"""
from __future__ import annotations

import itertools
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import t as t_dist
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MASTER_SEED = 2026
SEED_CV = MASTER_SEED + 2
SEED_MISSING = MASTER_SEED + 1
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4
SEED_INNER_CV = 2030

TARGET_MISSING_RATE = 0.20
MAR_BETA = 0.8
MASK_SEEDS = [3001, 3002, 3003]
N_SPLITS = 5
N_REPEATS = 5
N_MICE_IMPUTATIONS = 5

WBCD_INCOMPLETE_N = 10
WBCD_DRIVER = "radius_mean"
PIMA_DRIVER = "Age"
PIMA_ZERO_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

INNER_N_JOBS = 1
OUTER_N_JOBS = 4
NB_RHO = 0.25
NB_DF = 25 - 1
T_975_NB = float(t_dist.ppf(0.975, NB_DF))

# ---------------------------------------------------------------------------
# DATA LOADERS
# ---------------------------------------------------------------------------


def load_wbcd(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, header=None)
    base_features = [
        "radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
    ]
    suffixes = ["mean", "se", "worst"]
    columns = ["id", "diagnosis"] + [
        f"{f}_{s}" for f in base_features for s in suffixes
    ]
    df.columns = columns
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    df = df.drop(columns="id")
    X = df.drop(columns="diagnosis").copy()
    y = df["diagnosis"].astype(int).copy()
    return X, y


def load_pima(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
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
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
    ]
    df = df[expected].copy()
    for c in expected:
        df[c] = pd.to_numeric(df[c], errors="raise")
    X = df.drop(columns="Outcome").copy()
    y = df["Outcome"].astype(int).copy()
    for c in PIMA_ZERO_MISSING:
        X.loc[X[c] == 0, c] = np.nan
    return X, y


# ---------------------------------------------------------------------------
# SHARED HELPERS
# ---------------------------------------------------------------------------


def standardize_driver(train_d: pd.Series, val_d: pd.Series) -> tuple[pd.Series, pd.Series]:
    m = train_d.mean()
    s = train_d.std(ddof=1)
    if not np.isfinite(s) or s == 0:
        raise ValueError("MAR driver has zero or invalid SD.")
    return (train_d - m) / s, (val_d - m) / s


def calibrate_intercept(z: np.ndarray, beta: float, target_rate: float) -> float:
    def objective(alpha: float) -> float:
        return float(expit(alpha + beta * np.asarray(z)).mean() - target_rate)

    return brentq(objective, -30, 30)


def generate_mar_mask(
    index: pd.Index, probabilities: np.ndarray, columns: list[str], seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    probs = np.tile(np.asarray(probabilities)[:, None], (1, len(columns)))
    return pd.DataFrame(rng.random(probs.shape) < probs, index=index, columns=columns)


def apply_missingness(X_part: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    out = X_part.copy()
    for col in mask.columns:
        if col in out.columns:
            out.loc[mask[col], col] = np.nan
    return out


def make_imputer(method: str) -> SimpleImputer | IterativeImputer:
    if method == "mean":
        return SimpleImputer(strategy="mean", keep_empty_features=True)
    if method == "median":
        return SimpleImputer(strategy="median", keep_empty_features=True)
    if method == "iterative_single":
        return IterativeImputer(
            random_state=SEED_IMPUTE,
            max_iter=40,
            tol=1e-3,
            initial_strategy="median",
            skip_complete=False,
            sample_posterior=False,
        )
    raise ValueError(f"Unknown imputation method: {method}")


def make_mice_imputers(n: int = N_MICE_IMPUTATIONS) -> list[IterativeImputer]:
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=40,
            tol=1e-3,
            initial_strategy="median",
            skip_complete=False,
            sample_posterior=True,
        )
        for m in range(n)
    ]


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
            cache_size=500,
            random_state=SEED_MODEL,
        )
    raise ValueError(f"Unknown classifier: {name}")


# ---------------------------------------------------------------------------
# INNER-CV TUNED RBF-SVM
# ---------------------------------------------------------------------------


def gridsearch_rbf_svm(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    scaling: str,
) -> dict:
    scaler = make_scaler(scaling)
    if scaler is not None:
        Xt = scaler.fit_transform(X_train)
        Xv = scaler.transform(X_val)
    else:
        Xt, Xv = X_train, X_val

    param_grid = {
        "C": [0.1, 1.0, 10.0, 100.0],
        "gamma": ["scale", "auto", 0.01, 0.1],
    }
    svc = SVC(kernel="rbf", cache_size=500, random_state=SEED_MODEL)
    inner_cv = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=SEED_INNER_CV
    )
    grid = GridSearchCV(
        svc,
        param_grid,
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=INNER_N_JOBS,
        refit=True,
    )
    grid.fit(Xt, y_train)
    best = grid.best_estimator_
    scores = best.decision_function(Xv)
    return {
        "auc": float(roc_auc_score(y_val, scores)),
        "val_scores": scores,
        "best_params": f"C={best.C}, gamma={best.gamma}",
    }


def gridsearch_rbf_svm_mice(
    X_train_list: list[np.ndarray],
    X_val_list: list[np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    scaling: str,
) -> dict:
    score_list = []
    params_list = []
    for X_tr_m, X_vl_m in zip(X_train_list, X_val_list):
        res = gridsearch_rbf_svm(X_tr_m, X_vl_m, y_train, y_val, scaling)
        score_list.append(res["val_scores"])
        params_list.append(res["best_params"])
    pooled = np.mean(score_list, axis=0)
    return {
        "auc": float(roc_auc_score(y_val, pooled)),
        "best_params": "; ".join(params_list),
    }


# ---------------------------------------------------------------------------
# SVM TUNING UNIT WORKER
# ---------------------------------------------------------------------------


def svm_tuning_worker(
    dataset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    split_number: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    mar_driver: str,
    incomplete_predictors: list[str],
    mask_seed: int,
) -> list[dict]:
    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    y_train = y.iloc[train_idx].to_numpy(dtype=int)
    y_val = y.iloc[val_idx].to_numpy(dtype=int)

    train_z, val_z = standardize_driver(X_train[mar_driver], X_val[mar_driver])
    alpha = calibrate_intercept(
        train_z.to_numpy(dtype=float), MAR_BETA, TARGET_MISSING_RATE
    )
    train_prob = expit(alpha + MAR_BETA * train_z.to_numpy(dtype=float))
    val_prob = expit(alpha + MAR_BETA * val_z.to_numpy(dtype=float))

    train_seed = mask_seed + split_number * 1000
    val_seed = train_seed + 100
    train_mask = generate_mar_mask(
        X_train.index, train_prob, incomplete_predictors, train_seed
    )
    val_mask = generate_mar_mask(
        X_val.index, val_prob, incomplete_predictors, val_seed
    )
    X_train_mar = apply_missingness(X_train, train_mask)
    X_val_mar = apply_missingness(X_val, val_mask)

    mask_id = MASK_SEEDS.index(mask_seed) + 1
    unit_id = f"split_{split_number}_mask_{mask_id}"

    records: list[dict] = []

    # Single imputations
    for imp_name in ["mean", "median", "iterative_single"]:
        imp = make_imputer(imp_name)
        X_tr_imp = imp.fit_transform(X_train_mar)
        X_vl_imp = imp.transform(X_val_mar)
        for scaling in ["none", "standard", "robust"]:
            res = gridsearch_rbf_svm(
                X_tr_imp, X_vl_imp, y_train, y_val, scaling
            )
            records.append(
                {
                    "dataset": dataset_name,
                    "split": split_number,
                    "mask_id": mask_id,
                    "unit_id": unit_id,
                    "imputation": imp_name,
                    "scaling": scaling,
                    "classifier": "rbf_svm",
                    "auc": res["auc"],
                    "best_params": res["best_params"],
                }
            )

    # MICE
    mice_imps = make_mice_imputers()
    X_tr_list = [imp.fit_transform(X_train_mar) for imp in mice_imps]
    X_vl_list = [imp.transform(X_val_mar) for imp in mice_imps]
    for scaling in ["none", "standard", "robust"]:
        res = gridsearch_rbf_svm_mice(
            X_tr_list, X_vl_list, y_train, y_val, scaling
        )
        records.append(
            {
                "dataset": dataset_name,
                "split": split_number,
                "mask_id": mask_id,
                "unit_id": unit_id,
                "imputation": "mice",
                "scaling": scaling,
                "classifier": "rbf_svm",
                "auc": res["auc"],
                "best_params": res["best_params"],
            }
        )

    return records


# ---------------------------------------------------------------------------
# NADEAU–BENGIO CONTRASTS
# ---------------------------------------------------------------------------


def _nb_stats(diffs: np.ndarray) -> dict | None:
    diffs = np.asarray(diffs, dtype=float)
    J = len(diffs)
    if J < 2:
        return None
    dbar = float(diffs.mean())
    var = float(diffs.var(ddof=1))
    se = float(np.sqrt((1.0 / J + NB_RHO) * var))
    t_stat = dbar / se if se > 1e-12 else 0.0
    p_value = float(2 * t_dist.sf(abs(t_stat), df=NB_DF))
    return {
        "mean_diff": dbar,
        "se_nb": se,
        "t_nb": t_stat,
        "df": NB_DF,
        "p_nb": p_value,
        "ci95_lower_nb": dbar - T_975_NB * se,
        "ci95_upper_nb": dbar + T_975_NB * se,
    }


def _compute_contrasts_raw(
    auc_df: pd.DataFrame,
    factor: str,
    extra_grouping: Iterable[str] | None = None,
) -> pd.DataFrame:
    extra_grouping = list(extra_grouping or [])
    group_cols = ["split", "unit_id"] + extra_grouping + [factor]
    means = auc_df.groupby(group_cols, observed=True)["auc"].mean().reset_index()
    levels = sorted(means[factor].astype(str).unique())

    rows: list[dict] = []
    for a, b in itertools.combinations(levels, 2):
        sub = means[means[factor].astype(str).isin([a, b])]
        idx_cols = ["split", "unit_id"] + extra_grouping
        wide = sub.pivot(
            index=idx_cols, columns=factor, values="auc"
        ).reset_index()
        if a not in wide.columns or b not in wide.columns:
            continue
        wide["diff"] = wide[a] - wide[b]

        group_iter = (
            wide.groupby(extra_grouping, observed=True, dropna=False)
            if extra_grouping
            else [((), wide)]
        )
        for gk, g in group_iter:
            if not isinstance(gk, tuple):
                gk = (gk,)
            split_diffs = g.groupby("split")["diff"].mean().dropna().to_numpy()
            nb = _nb_stats(split_diffs)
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
            row.update(dict(zip(extra_grouping, gk)))
            rows.append(row)

    return pd.DataFrame(rows)


def compute_all_contrasts(auc_df: pd.DataFrame) -> pd.DataFrame:
    parts = [
        _compute_contrasts_raw(auc_df, "scaling").assign(
            contrast_type="scaling_main"
        ),
        _compute_contrasts_raw(auc_df, "imputation").assign(
            contrast_type="imputation_main"
        ),
        _compute_contrasts_raw(auc_df, "imputation", ["scaling"]).assign(
            contrast_type="imputation_by_scaling"
        ),
    ]
    result = pd.concat(parts, ignore_index=True)
    if not result.empty:
        result["holm_p_nb"] = multipletests(result["p_nb"], method="holm")[1]
    cols = [
        "contrast_type",
        "factor",
        "level_a",
        "level_b",
        "contrast",
        "n_splits",
        "mean_diff",
        "se_nb",
        "ci95_lower_nb",
        "ci95_upper_nb",
        "t_nb",
        "df",
        "p_nb",
        "holm_p_nb",
    ] + [c for c in result.columns if c not in {*parts[0].columns, "holm_p_nb"}]
    return result[cols]
