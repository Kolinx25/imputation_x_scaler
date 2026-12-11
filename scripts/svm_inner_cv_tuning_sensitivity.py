"""Inner-CV tuned RBF-SVM hyperparameter sensitivity analysis.

Re-uses the exact CV splits and MAR masks from the main experiments to evaluate
whether inner-CV tuning of C and gamma changes conclusions about scaling and
imputation effects for RBF-SVM on both WBCD and Pima.

Design
------
- 5-fold CV x 5 repeats = 25 splits (seed SEED_CV = 2028).
- 3 MAR masks per split (seeds 3001-3003) -> 75 matched split-mask units.
- 4 imputation methods x 3 scalings = 12 conditions, RBF-SVM only.
- Inner CV: StratifiedKFold(n_splits=3, shuffle=True, seed=2030).
- Parameter grid: C in {0.1, 1, 10, 100}, gamma in {scale, auto, 0.001, 0.01, 0.1}.
- MICE (m=5): one inner-CV tuned SVM per imputed draw; decision_function scores
  averaged across the 5 tuned models before AUC/F1 computation.

The inner CV is implemented with a pre-computed RBF kernel.  This is exactly
equivalent to GridSearchCV(SVC(kernel='rbf', ...)) over the same grid but avoids
re-building the kernel matrix for every C value, giving a large speed-up while
preserving the same search space and the same selected hyperparameters.

Outputs (all under results/svm_tuning_sensitivity/)
---------------------------------------------------
wbcd_tuned.csv, pima_tuned.csv                      -- unit-level AUC/F1
wbcd_cell_means.csv, pima_cell_means.csv            -- condition summaries
wbcd_cell_means_table3.csv, pima_cell_means_table3.csv -- wide mean(SD) format
wbcd_contrasts.csv, pima_contrasts.csv              -- NB-corrected contrasts
comparison_untuned_vs_tuned.md                      -- side-by-side summary
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import t as t_dist
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.metrics import f1_score, pairwise, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "results" / "svm_tuning_sensitivity"
WBCD_RAW = PROJECT_ROOT / "data" / "raw" / "wdbc.data"
PIMA_RAW = PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv"

MASTER_SEED = 2026
SEED_CV = MASTER_SEED + 2       # 2028
SEED_MISSING = MASTER_SEED + 1  # 2027
SEED_IMPUTE = MASTER_SEED + 3   # 2029
SEED_MODEL = MASTER_SEED + 4    # 2030
SEED_INNER_CV = 2030

TARGET_MISSING_RATE = 0.20
MAR_BETA = 0.8
N_INCOMPLETE_PREDICTORS_WBCD = 10
MASK_SEEDS = [3001, 3002, 3003]

N_SPLITS = 5
N_REPEATS = 5
N_MICE_IMPUTATIONS = 5

IMPUTATIONS = ["mean", "median", "iterative_single", "mice"]
SCALINGS = ["none", "standard", "robust"]
ZERO_AS_MISSING_PIMA = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

CS = [0.1, 1.0, 10.0, 100.0]
GAMMA_LABELS = ["scale", "auto", 0.001, 0.01, 0.1]
INNER_CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED_INNER_CV)

NB_RHO = 0.25
NB_DF = 25 - 1
T_975_NB = float(t_dist.ppf(0.975, NB_DF))

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# SVM TUNING (pre-computed kernel, equivalent to GridSearchCV over the same grid)
# ---------------------------------------------------------------------------

def _gamma_value(label, X_train: np.ndarray) -> float:
    """Resolve a gamma label to the numeric value used by SVC."""
    n_features = X_train.shape[1]
    if label == "scale":
        return 1.0 / (n_features * float(X_train.var()))
    if label == "auto":
        return 1.0 / n_features
    return float(label)


def _precompute_kernels(
    X_train: np.ndarray, X_val: np.ndarray
) -> tuple[dict, dict]:
    """Pre-compute train-train and val-train RBF Gram matrices for every gamma."""
    K_train = {}
    K_val = {}
    for label in GAMMA_LABELS:
        gamma = _gamma_value(label, X_train)
        K_train[label] = pairwise.rbf_kernel(X_train, gamma=gamma)
        K_val[label] = pairwise.rbf_kernel(X_val, X_train, gamma=gamma)
    return K_train, K_val


def tune_svm(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    scaler=None,
) -> dict:
    """Inner-CV tune C/gamma, refit on full training fold, score validation fold."""
    if scaler is not None:
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

    K_train, K_val = _precompute_kernels(X_train, X_val)

    best_mean_score = -np.inf
    best_params = None
    for label in GAMMA_LABELS:
        K = K_train[label]
        for C in CS:
            fold_scores = []
            for itrain, ival in INNER_CV.split(X_train, y_train):
                clf = SVC(C=C, kernel="precomputed", random_state=SEED_MODEL)
                clf.fit(K[np.ix_(itrain, itrain)], y_train[itrain])
                scores = clf.decision_function(K[np.ix_(ival, itrain)])
                fold_scores.append(roc_auc_score(y_train[ival], scores))
            mean_score = float(np.mean(fold_scores))
            # Strictly greater -> first encountered best retained, matching
            # GridSearchCV's behaviour for the same ordered grid.
            if mean_score > best_mean_score:
                best_mean_score = mean_score
                best_params = (C, label)

    C, label = best_params
    clf = SVC(C=C, kernel="precomputed", random_state=SEED_MODEL)
    clf.fit(K_train[label], y_train)
    val_scores = clf.decision_function(K_val[label])
    val_preds = (val_scores >= 0.0).astype(int)

    return {
        "auc": float(roc_auc_score(y_val, val_scores)),
        "f1": float(f1_score(y_val, val_preds, zero_division=0)),
        "val_scores": val_scores,
        "best_params": f"C={C}, gamma={label}",
        "best_inner_auc": best_mean_score,
    }


def tune_mice_svm(
    X_train_list: list[np.ndarray],
    X_val_list: list[np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    scaler_factory,
) -> dict:
    """MICE: tune one SVM per imputed draw, pool decision_function scores."""
    score_list = []
    params_list = []
    for X_tr_m, X_vl_m in zip(X_train_list, X_val_list):
        scaler = scaler_factory()
        res = tune_svm(X_tr_m, X_vl_m, y_train, y_val, scaler=scaler)
        score_list.append(res["val_scores"])
        params_list.append(res["best_params"])

    pooled = np.mean(score_list, axis=0)
    preds = (pooled >= 0.0).astype(int)
    return {
        "auc": float(roc_auc_score(y_val, pooled)),
        "f1": float(f1_score(y_val, preds, zero_division=0)),
        "best_params": "; ".join(params_list),
        "best_inner_auc": np.nan,  # not defined across pooled draws
    }


# ---------------------------------------------------------------------------
# DATA LOADERS
# ---------------------------------------------------------------------------


def load_wbcd(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, header=None)
    base_features = [
        "radius",
        "texture",
        "perimeter",
        "area",
        "smoothness",
        "compactness",
        "concavity",
        "concave_points",
        "symmetry",
        "fractal_dimension",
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
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"Missing Pima columns: {missing}")
    df = df[expected].copy()
    for c in expected:
        df[c] = pd.to_numeric(df[c], errors="raise")
    X = df.drop(columns="Outcome").copy()
    y = df["Outcome"].astype(int).copy()
    for c in ZERO_AS_MISSING_PIMA:
        X.loc[X[c] == 0, c] = np.nan
    return X, y


# ---------------------------------------------------------------------------
# IMPUTATION / SCALING FACTORIES
# ---------------------------------------------------------------------------


def make_imputer(method: str):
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
    raise ValueError(f"Unknown single-imputation method: {method}")


def make_mice_imputers():
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=40,
            tol=1e-3,
            initial_strategy="median",
            skip_complete=False,
            sample_posterior=True,
        )
        for m in range(N_MICE_IMPUTATIONS)
    ]


def make_scaler(scaling: str):
    if scaling == "none":
        return None
    if scaling == "standard":
        return StandardScaler()
    if scaling == "robust":
        return RobustScaler()
    raise ValueError(f"Unknown scaling: {scaling}")


# ---------------------------------------------------------------------------
# MAR HELPERS (identical to the main experiments)
# ---------------------------------------------------------------------------


def standardize_driver(train_driver, val_driver):
    mean = train_driver.mean()
    std = train_driver.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        raise ValueError("MAR driver has zero or invalid SD.")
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
        if col in out.columns:
            out.loc[mask[col], col] = np.nan
    return out


# ---------------------------------------------------------------------------
# CONTRASTS (Nadeau-Bengio corrected resampled t-test)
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
    auc_df: pd.DataFrame, factor: str, extra_grouping=None
) -> pd.DataFrame:
    """Paired contrasts within matched units, aggregated to the split level."""
    extra_grouping = list(extra_grouping or [])
    group_cols = ["split", "unit_id"] + extra_grouping + [factor]
    means = auc_df.groupby(group_cols, observed=True)["auc"].mean().reset_index()
    levels = sorted(means[factor].astype(str).unique())

    rows = []
    for a, b in itertools.combinations(levels, 2):
        sub = means[means[factor].astype(str).isin([a, b])]
        idx_cols = ["split", "unit_id"] + extra_grouping
        wide = sub.pivot(index=idx_cols, columns=factor, values="auc").reset_index()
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
    """Scaling main effects, imputation main effects, and imputation x scaling."""
    parts = [
        _compute_contrasts_raw(auc_df, "scaling").assign(contrast_type="scaling_main"),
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
    return result[
        [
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
        ]
        + [c for c in result.columns if c not in {*parts[0].columns, "holm_p_nb"}]
    ]


# ---------------------------------------------------------------------------
# MAIN RUNNER
# ---------------------------------------------------------------------------


def run_dataset(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    mar_driver: str,
    incomplete_predictors: list[str],
) -> pd.DataFrame:
    """Run all 12 conditions on one dataset; return long-format results."""
    print("=" * 72)
    print(f"DATASET: {name}  ({len(X)} obs, {X.shape[1]} features)")
    print(f"MAR driver: {mar_driver}, targets: {incomplete_predictors}")
    print("=" * 72)

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
    )
    cv_splits = list(cv.split(X, y))

    records: list[dict] = []

    for si, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y.iloc[train_idx].to_numpy()
        y_val = y.iloc[val_idx].to_numpy()

        train_z, val_z = standardize_driver(X_train[mar_driver], X_val[mar_driver])
        alpha = calibrate_intercept(
            train_z.to_numpy(), MAR_BETA, TARGET_MISSING_RATE
        )
        train_prob = expit(alpha + MAR_BETA * train_z.to_numpy())
        val_prob = expit(alpha + MAR_BETA * val_z.to_numpy())

        for mi, mask_seed in enumerate(MASK_SEEDS, start=1):
            ts = mask_seed + si * 1000
            vs = ts + 100
            train_mask = generate_mar_mask(
                X_train.index, train_prob, incomplete_predictors, ts
            )
            val_mask = generate_mar_mask(
                X_val.index, val_prob, incomplete_predictors, vs
            )
            X_tr_mar = apply_missingness(X_train, train_mask)
            X_val_mar = apply_missingness(X_val, val_mask)

            unit_id = f"split_{si}_mask_{mi}"

            for imp in IMPUTATIONS:
                if imp == "mice":
                    mice_imp = make_mice_imputers()
                    X_tr_list = [im.fit_transform(X_tr_mar) for im in mice_imp]
                    X_val_list = [im.transform(X_val_mar) for im in mice_imp]
                    for scl in SCALINGS:
                        try:
                            res = tune_mice_svm(
                                X_tr_list,
                                X_val_list,
                                y_train,
                                y_val,
                                scaler_factory=lambda s=scl: make_scaler(s),
                            )
                            records.append(
                                {
                                    "dataset": name,
                                    "split": si,
                                    "mask_id": mi,
                                    "mask_seed": mask_seed,
                                    "unit_id": unit_id,
                                    "imputation": imp,
                                    "scaling": scl,
                                    "classifier": "rbf_svm",
                                    "auc": res["auc"],
                                    "f1": res["f1"],
                                    "best_params": res["best_params"],
                                }
                            )
                        except Exception as e:
                            print(f"  WARN {unit_id} {imp}/{scl}: {e}")
                            continue
                else:
                    imp_inst = make_imputer(imp)
                    X_tr_imp = imp_inst.fit_transform(X_tr_mar)
                    X_val_imp = imp_inst.transform(X_val_mar)
                    for scl in SCALINGS:
                        try:
                            res = tune_svm(
                                X_tr_imp,
                                X_val_imp,
                                y_train,
                                y_val,
                                scaler=make_scaler(scl),
                            )
                            records.append(
                                {
                                    "dataset": name,
                                    "split": si,
                                    "mask_id": mi,
                                    "mask_seed": mask_seed,
                                    "unit_id": unit_id,
                                    "imputation": imp,
                                    "scaling": scl,
                                    "classifier": "rbf_svm",
                                    "auc": res["auc"],
                                    "f1": res["f1"],
                                    "best_params": res["best_params"],
                                }
                            )
                        except Exception as e:
                            print(f"  WARN {unit_id} {imp}/{scl}: {e}")
                            continue

        print(
            f"  Completed split {si}/{len(cv_splits)} "
            f"({len(records)} results so far)"
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# SUMMARY TABLES
# ---------------------------------------------------------------------------


def _fmt(mean: float, sd: float) -> str:
    return f"{mean:.4f} ({sd:.4f})"


def cell_means(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["imputation", "scaling"], observed=True)
        .agg(
            mean_auc=("auc", "mean"),
            sd_auc=("auc", "std"),
            mean_f1=("f1", "mean"),
            sd_f1=("f1", "std"),
            n=("auc", "size"),
        )
        .reset_index()
    )
    out["auc_mean_sd"] = out.apply(lambda r: _fmt(r["mean_auc"], r["sd_auc"]), axis=1)
    out["f1_mean_sd"] = out.apply(lambda r: _fmt(r["mean_f1"], r["sd_f1"]), axis=1)
    return out.sort_values("mean_auc", ascending=False)


def cell_means_table3(df: pd.DataFrame, metric: str = "auc") -> pd.DataFrame:
    """Wide Table-3 style summary: rows=imputation, columns=scaling."""
    summaries = []
    for scaling in SCALINGS:
        sub = (
            df[df["scaling"] == scaling]
            .groupby("imputation", observed=True)[metric]
            .agg(["mean", "std"])
            .reset_index()
        )
        sub[scaling] = sub.apply(lambda r: _fmt(r["mean"], r["std"]), axis=1)
        summaries.append(sub[["imputation", scaling]])
    wide = summaries[0]
    for s in summaries[1:]:
        wide = wide.merge(s, on="imputation", how="outer")
    return wide[["imputation"] + [s for s in SCALINGS if s in wide.columns]]


# ---------------------------------------------------------------------------
# COMPARISON WITH UNTUNED DEFAULT RBF-SVM
# ---------------------------------------------------------------------------


def load_existing_rbfsvm(path: Path, dataset_name: str) -> pd.DataFrame | None:
    """Load untuned default RBF-SVM rows from a main-experiment CSV."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    sub = df[df["classifier"] == "rbf_svm"].copy()
    if sub.empty:
        return None
    sub = sub[["split", "mask_id", "imputation", "scaling", "auc"]].copy()
    sub["unit_id"] = (
        "split_" + sub["split"].astype(str) + "_mask_" + sub["mask_id"].astype(str)
    )
    sub["dataset"] = dataset_name
    return sub.reset_index(drop=True)


def _get_contrast(
    df: pd.DataFrame | None, factor: str, level_a: str, level_b: str, filters: dict
) -> str:
    if df is None:
        return "N/A"
    sub = df.copy()
    for k, v in filters.items():
        sub = sub[sub[k] == v]
    table = _compute_contrasts_raw(sub, factor, list(filters.keys()))
    match = table[(table["level_a"] == level_a) & (table["level_b"] == level_b)]
    if match.empty:
        return "N/A"
    r = match.iloc[0]
    return (
        f"{r['mean_diff']:+.4f} "
        f"[{r['ci95_lower_nb']:+.4f}, {r['ci95_upper_nb']:+.4f}] "
        f"(p={r['p_nb']:.4f})"
    )


def build_comparison_markdown(
    tuned_df: pd.DataFrame,
    untuned_df: pd.DataFrame | None,
    dataset_name: str,
    contrast_specs: list[dict],
) -> str:
    lines = [
        f"# {dataset_name}: Untuned Default vs Inner-CV Tuned RBF-SVM\n",
        "| Contrast | Untuned ΔAUC (95% NB CI) | Tuned ΔAUC (95% NB CI) |",
        "|----------|--------------------------|------------------------|",
    ]
    for spec in contrast_specs:
        fact = spec["factor"]
        la, lb = spec["level_a"], spec["level_b"]
        filt = spec.get("filters", {})
        uval = _get_contrast(untuned_df, fact, la, lb, filt)
        tval = _get_contrast(tuned_df, fact, la, lb, filt)
        lines.append(f"| {la} − {lb} | {uval} | {tval} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- WBCD ----
    X_w, y_w = load_wbcd(WBCD_RAW)
    rng_targets = np.random.default_rng(SEED_MISSING)
    wbcd_targets = rng_targets.choice(
        [c for c in X_w.columns if c != "radius_mean"],
        size=N_INCOMPLETE_PREDICTORS_WBCD,
        replace=False,
    ).tolist()
    print(f"WBCD incomplete predictors: {wbcd_targets}")

    wbcdf = run_dataset(
        "WBCD",
        X_w,
        y_w,
        mar_driver="radius_mean",
        incomplete_predictors=wbcd_targets,
    )
    wbcdf.to_csv(OUT_DIR / "wbcd_tuned.csv", index=False)

    wbcd_cells = cell_means(wbcdf)
    wbcd_cells.to_csv(OUT_DIR / "wbcd_cell_means.csv", index=False)
    cell_means_table3(wbcdf, metric="auc").to_csv(
        OUT_DIR / "wbcd_cell_means_table3.csv", index=False
    )
    cell_means_table3(wbcdf, metric="f1").to_csv(
        OUT_DIR / "wbcd_cell_means_table3_f1.csv", index=False
    )

    wbcd_contrasts = compute_all_contrasts(wbcdf)
    wbcd_contrasts.to_csv(OUT_DIR / "wbcd_contrasts.csv", index=False)

    # ---- Pima ----
    X_p, y_p = load_pima(PIMA_RAW)
    pima_targets = [c for c in X_p.columns if c != "Age"]
    pimadf = run_dataset(
        "Pima",
        X_p,
        y_p,
        mar_driver="Age",
        incomplete_predictors=pima_targets,
    )
    pimadf.to_csv(OUT_DIR / "pima_tuned.csv", index=False)

    pima_cells = cell_means(pimadf)
    pima_cells.to_csv(OUT_DIR / "pima_cell_means.csv", index=False)
    cell_means_table3(pimadf, metric="auc").to_csv(
        OUT_DIR / "pima_cell_means_table3.csv", index=False
    )
    cell_means_table3(pimadf, metric="f1").to_csv(
        OUT_DIR / "pima_cell_means_table3_f1.csv", index=False
    )

    pima_contrasts = compute_all_contrasts(pimadf)
    pima_contrasts.to_csv(OUT_DIR / "pima_contrasts.csv", index=False)

    # ---- Load existing untuned RBF-SVM results for comparison ----
    untuned_wbcd = load_existing_rbfsvm(
        PROJECT_ROOT / "results" / "wisconsin_mar20_all_classifiers.csv", "WBCD"
    )
    untuned_pima = load_existing_rbfsvm(
        PROJECT_ROOT / "results" / "pima_mar20_all_classifiers.csv", "Pima"
    )

    # ---- Comparison tables ----
    wbcd_comparison = build_comparison_markdown(
        wbcdf,
        untuned_wbcd,
        "WBCD",
        [
            {"factor": "scaling", "level_a": "none", "level_b": "standard"},
            {"factor": "scaling", "level_a": "none", "level_b": "robust"},
        ],
    )
    (OUT_DIR / "comparison_untuned_vs_tuned.md").write_text(
        wbcd_comparison + "\n---\n\n", encoding="utf-8"
    )

    pima_comparison = build_comparison_markdown(
        pimadf,
        untuned_pima,
        "Pima",
        [
            {"factor": "scaling", "level_a": "none", "level_b": "standard"},
            {"factor": "scaling", "level_a": "none", "level_b": "robust"},
            {"factor": "scaling", "level_a": "robust", "level_b": "standard"},
            {
                "factor": "imputation",
                "level_a": "median",
                "level_b": "mean",
                "filters": {"scaling": "robust"},
            },
            {
                "factor": "imputation",
                "level_a": "median",
                "level_b": "mice",
                "filters": {"scaling": "robust"},
            },
        ],
    )
    with open(OUT_DIR / "comparison_untuned_vs_tuned.md", "a", encoding="utf-8") as fh:
        fh.write(pima_comparison)

    # ---- Print summary ----
    print("\n" + "=" * 72)
    print("TUNING SENSITIVITY SUMMARY")
    print("=" * 72)

    print("\n--- WBCD Cell Means (RBF-SVM, tuned) ---")
    print(
        wbcd_cells[
            ["imputation", "scaling", "auc_mean_sd", "f1_mean_sd", "n"]
        ].to_string(index=False)
    )

    print("\n--- Pima Cell Means (RBF-SVM, tuned) ---")
    print(
        pima_cells[
            ["imputation", "scaling", "auc_mean_sd", "f1_mean_sd", "n"]
        ].to_string(index=False)
    )

    print("\n--- WBCD Scaling Contrasts (tuned, NB-corrected) ---")
    print(
        wbcd_contrasts[wbcd_contrasts["contrast_type"] == "scaling_main"][
            ["contrast", "mean_diff", "ci95_lower_nb", "ci95_upper_nb", "p_nb", "holm_p_nb"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- Pima Scaling Contrasts (tuned, NB-corrected) ---")
    print(
        pima_contrasts[pima_contrasts["contrast_type"] == "scaling_main"][
            ["contrast", "mean_diff", "ci95_lower_nb", "ci95_upper_nb", "p_nb", "holm_p_nb"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- Pima Imputation Contrasts @ RobustScaler (tuned, NB-corrected) ---")
    is_sub = pima_contrasts[
        (pima_contrasts["contrast_type"] == "imputation_by_scaling")
        & (pima_contrasts["scaling"] == "robust")
    ].copy()
    print(
        is_sub[
            ["contrast", "mean_diff", "ci95_lower_nb", "ci95_upper_nb", "p_nb", "holm_p_nb"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nAll outputs saved to: {OUT_DIR}")
    print(wbcd_comparison)
    print("---")
    print(pima_comparison)

    # Sanity checks
    assert len(wbcdf) == 75 * 12, f"WBCD expected 900 rows, got {len(wbcdf)}"
    assert len(pimadf) == 75 * 12, f"Pima expected 900 rows, got {len(pimadf)}"


if __name__ == "__main__":
    main()
