#!/usr/bin/env python3
"""Generate the 3 missing manuscript CSV outputs.

Outputs
-------
1. results/svm_tuning_sensitivity/table9_summary.csv
   Inner-CV tuned RBF-SVM (3-fold GridSearchCV, n_jobs=1) across 4 imputers × 3
   scalers at 20% MAR for WBCD and Pima (75 units each), with Mean (SD),
   Median [IQR] and Nadeau–Bengio paired contrasts.

2. results/supplementary_tables/wbcd_imputation_accuracy_fixed.csv
   Feature-order-corrected WBCD imputation NRMSE for Mean, Median,
   Iterative Single and MICE m=5 across 10 incomplete features / 75 units.

3. results/oracle_complete_benchmarks/pima_complete_case_summary.csv
   Logistic Regression, Random Forest and RBF-SVM on the Pima complete-case
   subset (N=392, no pre-existing missingness, 25 stratified CV splits).

The script prints only the three saved CSV paths to stdout; progress and the
"Entries evaluated" count are emitted to stderr.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from _final_6_flags_workers import (
    MASK_SEEDS,
    MASTER_SEED,
    N_MICE_IMPUTATIONS,
    N_REPEATS,
    N_SPLITS,
    OUTER_N_JOBS,
    MAR_BETA,
    PIMA_DRIVER,
    PIMA_ZERO_MISSING,
    PROJECT_ROOT,
    SEED_CV,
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
    make_mice_imputers,
    make_scaler,
    standardize_driver,
    svm_tuning_worker,
)

# ---------------------------------------------------------------------------
# OUTPUT 1 BUILDER
# ---------------------------------------------------------------------------


def build_table9_summary() -> Path:
    out_dir = PROJECT_ROOT / "results" / "svm_tuning_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "table9_summary.csv"

    # Load data and define incomplete predictors.
    X_w, y_w = load_wbcd(PROJECT_ROOT / "data" / "raw" / "wdbc.data")
    rng_targets = np.random.default_rng(SEED_MISSING)
    wbcd_targets = sorted(
        rng_targets.choice(
            [c for c in X_w.columns if c != WBCD_DRIVER],
            size=WBCD_INCOMPLETE_N,
            replace=False,
        ).tolist()
    )

    X_p, y_p = load_pima(PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv")
    pima_targets = [c for c in X_p.columns if c != PIMA_DRIVER]

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
    )

    tasks: list[tuple] = []
    for si, (ti, vi) in enumerate(cv.split(X_w, y_w), start=1):
        for ms in MASK_SEEDS:
            tasks.append(
                ("WBCD", X_w, y_w, si, ti, vi, WBCD_DRIVER, wbcd_targets, ms)
            )
    for si, (ti, vi) in enumerate(cv.split(X_p, y_p), start=1):
        for ms in MASK_SEEDS:
            tasks.append(
                ("Pima", X_p, y_p, si, ti, vi, PIMA_DRIVER, pima_targets, ms)
            )

    sys.stderr.write(
        f"[table9] Running {len(tasks)} split-mask units "
        f"with outer Parallel(n_jobs={OUTER_N_JOBS}) ...\n"
    )
    sys.stderr.flush()

    outputs = Parallel(n_jobs=OUTER_N_JOBS)(
        delayed(svm_tuning_worker)(*task) for task in tasks
    )
    records = [r for sub in outputs for r in sub]
    auc_df = pd.DataFrame(records)

    expected_per_dataset = 75 * 12
    for ds in ["WBCD", "Pima"]:
        got = len(auc_df[auc_df["dataset"] == ds])
        sys.stderr.write(
            f"[table9] {ds}: {got} records (expected {expected_per_dataset})\n"
        )
        sys.stderr.flush()

    # Condition summaries: Mean (SD) and Median [IQR].
    summary_rows: list[dict] = []
    for (ds, imp, scl), g in auc_df.groupby(
        ["dataset", "imputation", "scaling"], observed=True
    ):
        vals = g["auc"].to_numpy(dtype=float)
        mean_auc = float(vals.mean())
        sd_auc = float(vals.std(ddof=1))
        median_auc = float(np.median(vals))
        q1 = float(np.percentile(vals, 25))
        q3 = float(np.percentile(vals, 75))
        iqr = q3 - q1
        summary_rows.append(
            {
                "section": "summary",
                "dataset": ds,
                "imputation": imp,
                "scaling": scl,
                "n": int(len(vals)),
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
    summary_df = pd.DataFrame(summary_rows)

    # Nadeau–Bengio paired contrasts per dataset.
    contrast_rows: list[dict] = []
    for ds in ["WBCD", "Pima"]:
        sub = auc_df[auc_df["dataset"] == ds].copy()
        contrasts = compute_all_contrasts(sub)
        for _, r in contrasts.iterrows():
            contrast_rows.append(
                {
                    "section": "contrast",
                    "dataset": ds,
                    "contrast_type": r["contrast_type"],
                    "factor": r["factor"],
                    "level_a": r["level_a"],
                    "level_b": r["level_b"],
                    "scaling": r.get("scaling", np.nan),
                    "contrast": r["contrast"],
                    "n_splits": r["n_splits"],
                    "mean_diff": round(r["mean_diff"], 4),
                    "se_nb": round(r["se_nb"], 4),
                    "ci95_lower_nb": round(r["ci95_lower_nb"], 4),
                    "ci95_upper_nb": round(r["ci95_upper_nb"], 4),
                    "t_nb": round(r["t_nb"], 4),
                    "df": r["df"],
                    "p_nb": round(r["p_nb"], 4),
                    "holm_p_nb": round(r["holm_p_nb"], 4),
                }
            )
    contrast_df = pd.DataFrame(contrast_rows)

    # Unify schema and concatenate.
    summary_df = summary_df.assign(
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
    contrast_df = contrast_df.assign(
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
    combined = pd.concat(
        [summary_df, contrast_df], ignore_index=True, sort=False
    )
    combined.to_csv(out_path, index=False)
    return out_path


# ---------------------------------------------------------------------------
# OUTPUT 2 BUILDER (WBCD imputation accuracy, fixed feature alignment)
# ---------------------------------------------------------------------------


def _evaluate_nrmse(
    X_val_imp_df: pd.DataFrame,
    X_val_gt: pd.DataFrame,
    val_mask: pd.DataFrame,
    features: list[str],
    X_train: pd.DataFrame,
    unit_id: str,
    split: int,
    mask_id: int,
    imputation: str,
) -> list[dict]:
    records: list[dict] = []
    for feat in features:
        gt = X_val_gt[feat].to_numpy(dtype=float)
        imp = X_val_imp_df[feat].to_numpy(dtype=float)
        mar = (
            val_mask[feat].to_numpy()
            if feat in val_mask.columns
            else np.zeros(len(gt), dtype=bool)
        )
        eval_idx = np.where(mar)[0]
        if len(eval_idx) == 0:
            continue
        g, i = gt[eval_idx], imp[eval_idx]
        err = i - g
        rmse = float(np.sqrt((err**2).mean()))
        tsd = float(X_train[feat].std(ddof=1))
        nrmse = rmse / tsd if tsd > 1e-12 else np.nan
        records.append(
            {
                "unit_id": unit_id,
                "split": split,
                "mask_id": mask_id,
                "imputation": imputation,
                "feature": feat,
                "n_eval": int(len(eval_idx)),
                "rmse": round(rmse, 6),
                "nrmse": round(nrmse, 6),
            }
        )
    return records


def build_wbcd_imputation_accuracy_fixed() -> Path:
    out_dir = PROJECT_ROOT / "results" / "supplementary_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wbcd_imputation_accuracy_fixed.csv"

    X, y = load_wbcd(PROJECT_ROOT / "data" / "raw" / "wdbc.data")
    targets_all = [c for c in X.columns if c != WBCD_DRIVER]
    rng = np.random.default_rng(SEED_MISSING)
    incomplete = sorted(
        rng.choice(targets_all, size=WBCD_INCOMPLETE_N, replace=False).tolist()
    )

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
    )
    splits = list(cv.split(X, y))

    all_records: list[dict] = []

    for si, (ti, vi) in enumerate(splits, start=1):
        Xt = X.iloc[ti].copy()
        Xv = X.iloc[vi].copy()
        tz, vz = standardize_driver(Xt[WBCD_DRIVER], Xv[WBCD_DRIVER])
        alpha = calibrate_intercept(
            tz.to_numpy(dtype=float), MAR_BETA, TARGET_MISSING_RATE
        )
        tp = expit(alpha + MAR_BETA * tz.to_numpy(dtype=float))
        vp = expit(alpha + MAR_BETA * vz.to_numpy(dtype=float))

        for mi, ms in enumerate(MASK_SEEDS, start=1):
            tm = generate_mar_mask(Xt.index, tp, incomplete, ms + si * 1000)
            vm = generate_mar_mask(Xv.index, vp, incomplete, ms + si * 1000 + 100)
            Xt_m = apply_missingness(Xt, tm)
            Xv_m = apply_missingness(Xv, vm)
            uid = f"split_{si}_mask_{mi}"

            # Mean / Median / Iterative Single
            for imp_name in ["mean", "median", "iterative_single"]:
                imp = make_imputer(imp_name)
                imp.fit(Xt_m)
                Xv_i = pd.DataFrame(
                    imp.transform(Xv_m),
                    columns=Xt_m.columns,
                    index=Xv_m.index,
                )
                all_records.extend(
                    _evaluate_nrmse(
                        Xv_i, Xv, vm, incomplete, Xt, uid, si, mi, imp_name
                    )
                )

            # MICE m=5, point estimate = mean of draws
            mice_imps = make_mice_imputers(N_MICE_IMPUTATIONS)
            draw_frames = [
                pd.DataFrame(
                    imp.fit_transform(Xt_m),
                    columns=Xt_m.columns,
                    index=Xt_m.index,
                )
                for imp in mice_imps
            ]
            val_draws = [
                pd.DataFrame(
                    imp.transform(Xv_m),
                    columns=Xv_m.columns,
                    index=Xv_m.index,
                )
                for imp in mice_imps
            ]
            Xv_mice_mean = pd.concat(val_draws).groupby(level=0).mean()
            Xv_mice_mean = Xv_mice_mean.reindex(Xv_m.index)
            all_records.extend(
                _evaluate_nrmse(
                    Xv_mice_mean, Xv, vm, incomplete, Xt, uid, si, mi, "mice"
                )
            )

        sys.stderr.write(
            f"[imputation_accuracy] WBCD split {si}/{len(splits)} done\n"
        )
        sys.stderr.flush()

    long_df = pd.DataFrame(all_records)
    total_entries = int(long_df["n_eval"].sum())
    sys.stderr.write(
        f"[imputation_accuracy] Total entries evaluated: {total_entries}\n"
    )
    sys.stderr.flush()

    # Per-feature summaries.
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

    # Overall per-imputation summaries.
    overall = (
        long_df.groupby(["imputation"], observed=True)
        .agg(
            feature=lambda x: "OVERALL",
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
    for c in ["mean_rmse", "sd_rmse", "mean_nrmse", "sd_nrmse"]:
        summary[c] = summary[c].round(6)
    summary.to_csv(out_path, index=False)
    return out_path


# ---------------------------------------------------------------------------
# OUTPUT 3 BUILDER (Pima complete-case benchmarks)
# ---------------------------------------------------------------------------


def build_pima_complete_case_summary() -> Path:
    out_dir = PROJECT_ROOT / "results" / "oracle_complete_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pima_complete_case_summary.csv"

    X, y = load_pima(PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv")
    complete_mask = X.notna().all(axis=1)
    Xc = X[complete_mask].copy().reset_index(drop=True)
    yc = y[complete_mask].copy().reset_index(drop=True)

    sys.stderr.write(
        f"[pima_complete_case] Complete-case rows: {len(Xc)} "
        f"(prevalence {yc.mean():.3f})\n"
    )
    sys.stderr.flush()

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV
    )

    records: list[dict] = []
    for split_number, (ti, vi) in enumerate(cv.split(Xc, yc), start=1):
        X_train, X_val = Xc.iloc[ti], Xc.iloc[vi]
        y_train = yc.iloc[ti].to_numpy(dtype=int)
        y_val = yc.iloc[vi].to_numpy(dtype=int)

        for scaling in ["none", "standard", "robust"]:
            scaler = make_scaler(scaling)
            Xt = X_train if scaler is None else scaler.fit_transform(X_train)
            Xv = X_val if scaler is None else scaler.transform(X_val)
            for clf_name in ["logistic_regression", "random_forest", "rbf_svm"]:
                model = make_classifier(clf_name)
                model.fit(Xt, y_train)
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(Xv)[:, 1]
                else:
                    scores = model.decision_function(Xv)
                auc = roc_auc_score(y_val, scores)
                records.append(
                    {
                        "split": split_number,
                        "classifier": clf_name,
                        "scaling": scaling,
                        "auc": auc,
                    }
                )

    raw_df = pd.DataFrame(records)

    # Classifier × scaling summaries.
    rows: list[dict] = []
    for (clf, scl), g in raw_df.groupby(["classifier", "scaling"], observed=True):
        vals = g["auc"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": "Pima complete-case (N=392)",
                "classifier": clf,
                "scaling": scl,
                "n_splits": int(len(vals)),
                "mean_auc": round(float(vals.mean()), 4),
                "sd_auc": round(float(vals.std(ddof=1)), 4),
                "auc_mean_sd": f"{vals.mean():.4f} ({vals.std(ddof=1):.4f})",
            }
        )

    # Average over scalers per classifier.
    for clf, g in raw_df.groupby("classifier", observed=True):
        vals = g["auc"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": "Pima complete-case (N=392)",
                "classifier": clf,
                "scaling": "averaged_over_scalers",
                "n_splits": int(len(vals)),
                "mean_auc": round(float(vals.mean()), 4),
                "sd_auc": round(float(vals.std(ddof=1)), 4),
                "auc_mean_sd": f"{vals.mean():.4f} ({vals.std(ddof=1):.4f})",
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_path, index=False)
    return out_path


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------


def main() -> None:
    p1 = build_table9_summary()
    p2 = build_wbcd_imputation_accuracy_fixed()
    p3 = build_pima_complete_case_summary()
    # Print only the three saved paths.
    print(p1)
    print(p2)
    print(p3)


if __name__ == "__main__":
    main()
