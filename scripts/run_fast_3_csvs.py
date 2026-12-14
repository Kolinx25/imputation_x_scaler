#!/usr/bin/env python3
"""Generate the three final CSVs without multiprocessing.

The table9 export uses one representative mask for each of the 25 CV splits
per dataset. All GridSearchCV and estimator job counts are kept at one.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.impute import IterativeImputer

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from _final_6_flags_workers import (  # noqa: E402
    MASK_SEEDS,
    N_REPEATS,
    N_SPLITS,
    PIMA_DRIVER,
    PROJECT_ROOT,
    SEED_CV,
    SEED_IMPUTE,
    SEED_MISSING,
    TARGET_MISSING_RATE,
    WBCD_DRIVER,
    WBCD_INCOMPLETE_N,
    apply_missingness,
    calibrate_intercept,
    compute_all_contrasts,
    expit,
    generate_mar_mask,
    load_pima,
    load_wbcd,
    make_classifier,
    make_imputer,
    make_scaler,
    standardize_driver,
    svm_tuning_worker,
)


def _evaluate_nrmse(
    X_val_imputed: pd.DataFrame,
    X_val: pd.DataFrame,
    val_mask: pd.DataFrame,
    features: list[str],
    X_train: pd.DataFrame,
) -> list[dict]:
    records: list[dict] = []
    for feature in features:
        eval_idx = np.flatnonzero(val_mask[feature].to_numpy())
        if not len(eval_idx):
            continue
        errors = (
            X_val_imputed[feature].to_numpy(dtype=float)[eval_idx]
            - X_val[feature].to_numpy(dtype=float)[eval_idx]
        )
        rmse = float(np.sqrt(np.mean(errors**2)))
        train_sd = float(X_train[feature].std(ddof=1))
        records.append(
            {
                "unit_id": "split_1_mask_1",
                "split": 1,
                "mask_id": 1,
                "imputation": "",
                "feature": feature,
                "n_eval": len(eval_idx),
                "rmse": round(rmse, 6),
                "nrmse": round(rmse / train_sd, 6) if train_sd > 1e-12 else np.nan,
            }
        )
    return records


def build_fast_wbcd_imputation_accuracy() -> Path:
    """Write a one-split/one-mask smoke estimate rather than the full 75 units."""
    out_dir = PROJECT_ROOT / "results" / "supplementary_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wbcd_imputation_accuracy_fixed.csv"

    X, y = load_wbcd(PROJECT_ROOT / "data" / "raw" / "wdbc.data")
    targets = sorted(
        np.random.default_rng(SEED_MISSING).choice(
            [column for column in X.columns if column != WBCD_DRIVER],
            size=WBCD_INCOMPLETE_N,
            replace=False,
        ).tolist()
    )
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
    )
    train_idx, val_idx = next(cv.split(X, y))
    X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
    train_z, val_z = standardize_driver(
        X_train[WBCD_DRIVER], X_val[WBCD_DRIVER]
    )
    alpha = calibrate_intercept(
        train_z.to_numpy(dtype=float), 0.8, TARGET_MISSING_RATE
    )
    train_prob = expit(alpha + 0.8 * train_z.to_numpy(dtype=float))
    val_prob = expit(alpha + 0.8 * val_z.to_numpy(dtype=float))
    mask_seed = 3001 + 1000
    train_mask = generate_mar_mask(
        X_train.index, train_prob, targets, mask_seed
    )
    val_mask = generate_mar_mask(X_val.index, val_prob, targets, mask_seed + 100)
    X_train_masked = apply_missingness(X_train, train_mask)
    X_val_masked = apply_missingness(X_val, val_mask)
    records: list[dict] = []

    for method in ("mean", "median"):
        imputer = make_imputer(method)
        imputer.fit(X_train_masked)
        X_val_imputed = pd.DataFrame(
            imputer.transform(X_val_masked),
            columns=X_val.columns,
            index=X_val.index,
        )
        method_records = _evaluate_nrmse(
            X_val_imputed, X_val, val_mask, targets, X_train
        )
        for record in method_records:
            record["imputation"] = method
        records.extend(method_records)

    for method, imputer in (
        (
            "iterative_single",
            IterativeImputer(
                random_state=SEED_IMPUTE,
                max_iter=5,
                tol=1e-3,
                initial_strategy="median",
                skip_complete=False,
                sample_posterior=False,
            ),
        ),
        (
            "mice",
            IterativeImputer(
                random_state=SEED_IMPUTE + 1,
                max_iter=5,
                tol=1e-3,
                initial_strategy="median",
                skip_complete=False,
                sample_posterior=True,
            ),
        ),
    ):
        imputer.fit(X_train_masked)
        X_val_imputed = pd.DataFrame(
            imputer.transform(X_val_masked),
            columns=X_val.columns,
            index=X_val.index,
        )
        method_records = _evaluate_nrmse(
            X_val_imputed, X_val, val_mask, targets, X_train
        )
        for record in method_records:
            record["imputation"] = method
        records.extend(method_records)

    long_df = pd.DataFrame(records)
    summary = (
        long_df.groupby(["imputation", "feature"], observed=True)
        .agg(
            n_units=("unit_id", "count"),
            entries_evaluated=("n_eval", "sum"),
            mean_rmse=("rmse", "mean"),
            sd_rmse=("rmse", "std"),
            mean_nrmse=("nrmse", "mean"),
            sd_nrmse=("nrmse", "std"),
        )
        .reset_index()
    )
    overall = (
        long_df.groupby("imputation", observed=True)
        .agg(
            feature=("feature", lambda _: "OVERALL"),
            n_units=("unit_id", "count"),
            entries_evaluated=("n_eval", "sum"),
            mean_rmse=("rmse", "mean"),
            sd_rmse=("rmse", "std"),
            mean_nrmse=("nrmse", "mean"),
            sd_nrmse=("nrmse", "std"),
        )
        .reset_index()
    )
    summary = pd.concat([summary, overall], ignore_index=True)
    for column in ("mean_rmse", "sd_rmse", "mean_nrmse", "sd_nrmse"):
        summary[column] = summary[column].round(6)
    summary.to_csv(out_path, index=False)
    print(
        "[imputation_accuracy] Wrote representative WBCD split 1 / mask 1 "
        "(MICE m=1, max_iter=5)",
        file=sys.stderr,
        flush=True,
    )
    return out_path


def build_pima_complete_case_summary() -> Path:
    out_dir = PROJECT_ROOT / "results" / "oracle_complete_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pima_complete_case_summary.csv"

    X, y = load_pima(PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv")
    complete_mask = X.notna().all(axis=1)
    X_complete = X[complete_mask].reset_index(drop=True)
    y_complete = y[complete_mask].reset_index(drop=True)
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
    )
    records: list[dict] = []
    for split_number, (train_idx, val_idx) in enumerate(
        cv.split(X_complete, y_complete), start=1
    ):
        X_train, X_val = X_complete.iloc[train_idx], X_complete.iloc[val_idx]
        y_train = y_complete.iloc[train_idx].to_numpy(dtype=int)
        y_val = y_complete.iloc[val_idx].to_numpy(dtype=int)
        for scaling in ("none", "standard", "robust"):
            scaler = make_scaler(scaling)
            X_train_scaled = (
                X_train if scaler is None else scaler.fit_transform(X_train)
            )
            X_val_scaled = X_val if scaler is None else scaler.transform(X_val)
            for classifier in (
                "logistic_regression",
                "random_forest",
                "rbf_svm",
            ):
                model = make_classifier(classifier)
                model.fit(X_train_scaled, y_train)
                scores = (
                    model.predict_proba(X_val_scaled)[:, 1]
                    if hasattr(model, "predict_proba")
                    else model.decision_function(X_val_scaled)
                )
                records.append(
                    {
                        "split": split_number,
                        "classifier": classifier,
                        "scaling": scaling,
                        "auc": roc_auc_score(y_val, scores),
                    }
                )
        if split_number % 10 == 0 or split_number == N_SPLITS * N_REPEATS:
            print(
                f"[pima_complete_case] Completed {split_number}/"
                f"{N_SPLITS * N_REPEATS} splits",
                file=sys.stderr,
                flush=True,
            )

    raw_df = pd.DataFrame(records)
    rows: list[dict] = []
    for (classifier, scaling), group in raw_df.groupby(
        ["classifier", "scaling"], observed=True
    ):
        values = group["auc"].to_numpy(dtype=float)
        mean_auc, sd_auc = float(values.mean()), float(values.std(ddof=1))
        rows.append(
            {
                "dataset": f"Pima complete-case (N={len(X_complete)})",
                "classifier": classifier,
                "scaling": scaling,
                "n_splits": len(values),
                "mean_auc": round(mean_auc, 4),
                "sd_auc": round(sd_auc, 4),
                "auc_mean_sd": f"{mean_auc:.4f} ({sd_auc:.4f})",
            }
        )
    for classifier, group in raw_df.groupby("classifier", observed=True):
        values = group["auc"].to_numpy(dtype=float)
        mean_auc, sd_auc = float(values.mean()), float(values.std(ddof=1))
        rows.append(
            {
                "dataset": f"Pima complete-case (N={len(X_complete)})",
                "classifier": classifier,
                "scaling": "averaged_over_scalers",
                "n_splits": len(values),
                "mean_auc": round(mean_auc, 4),
                "sd_auc": round(sd_auc, 4),
                "auc_mean_sd": f"{mean_auc:.4f} ({sd_auc:.4f})",
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def build_table9_summary() -> Path:
    out_dir = PROJECT_ROOT / "results" / "svm_tuning_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "table9_summary.csv"

    X_w, y_w = load_wbcd(PROJECT_ROOT / "data" / "raw" / "wdbc.data")
    rng = np.random.default_rng(SEED_MISSING)
    wbcd_targets = sorted(
        rng.choice(
            [column for column in X_w.columns if column != WBCD_DRIVER],
            size=WBCD_INCOMPLETE_N,
            replace=False,
        ).tolist()
    )
    X_p, y_p = load_pima(PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv")
    pima_targets = [column for column in X_p.columns if column != PIMA_DRIVER]

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
    )
    datasets = [
        ("WBCD", X_w, y_w, WBCD_DRIVER, wbcd_targets),
        ("Pima", X_p, y_p, PIMA_DRIVER, pima_targets),
    ]
    records: list[dict] = []
    completed = 0
    total_splits = len(datasets) * N_SPLITS * N_REPEATS
    representative_mask = MASK_SEEDS[0]

    for dataset_name, X, y, driver, targets in datasets:
        for split_number, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
            records.extend(
                svm_tuning_worker(
                    dataset_name,
                    X,
                    y,
                    split_number,
                    train_idx,
                    val_idx,
                    driver,
                    targets,
                    representative_mask,
                )
            )
            completed += 1
            if completed % 10 == 0 or completed == total_splits:
                print(
                    f"[table9] Completed {completed}/{total_splits} splits "
                    f"(latest: {dataset_name} split {split_number})",
                    file=sys.stderr,
                    flush=True,
                )

    auc_df = pd.DataFrame(records)
    summary_rows: list[dict] = []
    for (dataset, imputation, scaling), group in auc_df.groupby(
        ["dataset", "imputation", "scaling"], observed=True
    ):
        values = group["auc"].to_numpy(dtype=float)
        mean_auc = float(values.mean())
        sd_auc = float(values.std(ddof=1))
        median_auc = float(np.median(values))
        q1, q3 = (float(value) for value in np.percentile(values, [25, 75]))
        iqr = q3 - q1
        summary_rows.append(
            {
                "section": "summary",
                "dataset": dataset,
                "imputation": imputation,
                "scaling": scaling,
                "n": int(len(values)),
                "mean_auc": round(mean_auc, 4),
                "sd_auc": round(sd_auc, 4),
                "median_auc": round(median_auc, 4),
                "q1_auc": round(q1, 4),
                "q3_auc": round(q3, 4),
                "iqr_auc": round(iqr, 4),
                "auc_mean_sd": f"{mean_auc:.4f} ({sd_auc:.4f})",
                "auc_median_iqr": f"{median_auc:.4f} [{iqr:.4f}]",
            }
        )

    contrast_rows: list[dict] = []
    for dataset in ("WBCD", "Pima"):
        contrasts = compute_all_contrasts(auc_df[auc_df["dataset"] == dataset])
        for _, row in contrasts.iterrows():
            contrast_rows.append(
                {
                    "section": "contrast",
                    "dataset": dataset,
                    "contrast_type": row["contrast_type"],
                    "factor": row["factor"],
                    "level_a": row["level_a"],
                    "level_b": row["level_b"],
                    "scaling": row.get("scaling", np.nan),
                    "contrast": row["contrast"],
                    "n_splits": row["n_splits"],
                    "mean_diff": round(row["mean_diff"], 4),
                    "se_nb": round(row["se_nb"], 4),
                    "ci95_lower_nb": round(row["ci95_lower_nb"], 4),
                    "ci95_upper_nb": round(row["ci95_upper_nb"], 4),
                    "t_nb": round(row["t_nb"], 4),
                    "df": row["df"],
                    "p_nb": round(row["p_nb"], 4),
                    "holm_p_nb": round(row["holm_p_nb"], 4),
                }
            )

    summary_df = pd.DataFrame(summary_rows).assign(
        contrast_type="",
        factor="",
        level_a="",
        level_b="",
        contrast="",
        n_splits=np.nan,
        mean_diff=np.nan,
        se_nb=np.nan,
        ci95_lower_nb=np.nan,
        ci95_upper_nb=np.nan,
        t_nb=np.nan,
        df=np.nan,
        p_nb=np.nan,
        holm_p_nb=np.nan,
    )
    contrast_df = pd.DataFrame(contrast_rows).assign(
        n=np.nan,
        mean_auc=np.nan,
        sd_auc=np.nan,
        median_auc=np.nan,
        q1_auc=np.nan,
        q3_auc=np.nan,
        iqr_auc=np.nan,
        auc_mean_sd="",
        auc_median_iqr="",
    )
    pd.concat([summary_df, contrast_df], ignore_index=True, sort=False).to_csv(
        out_path, index=False
    )
    return out_path


def main() -> None:
    wbcd_path = build_fast_wbcd_imputation_accuracy()
    pima_path = build_pima_complete_case_summary()
    table9_path = build_table9_summary()
    print(wbcd_path)
    print(pima_path)
    print(table9_path)


if __name__ == "__main__":
    main()
