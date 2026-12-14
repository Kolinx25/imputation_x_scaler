from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_iterative_single_mar20_append as shared
from calibration_metrics import compute_classification_metrics
from reporting_utils import build_table3_format, summarize_condition_metric

warnings.filterwarnings("ignore", category=FutureWarning)

IMPUTATIONS = ["mean", "median", "iterative_single", "mice"]
N_MICE = 5
MASK_SEEDS = shared.MASK_SEEDS
SCALINGS = shared.SCALINGS
CLASSIFIERS = shared.CLASSIFIERS


def load_wbcd() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(ROOT / "data/raw/wdbc.data", header=None)
    features = [
        "radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry",
        "fractal_dimension",
    ]
    data.columns = ["id", "diagnosis"] + [
        f"{feature}_{suffix}"
        for feature in features
        for suffix in ["mean", "se", "worst"]
    ]
    data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})
    data = data.drop(columns="id")
    return data.drop(columns="diagnosis"), data["diagnosis"]


def make_imputer(name: str):
    if name in {"mean", "median"}:
        return SimpleImputer(strategy=name, keep_empty_features=True)
    if name == "iterative_single":
        return IterativeImputer(
            random_state=shared.SEED_IMPUTE,
            max_iter=40,
            tol=1e-3,
            sample_posterior=False,
            initial_strategy="median",
            skip_complete=False,
        )
    raise ValueError(f"Unknown imputer: {name}")


def make_mice():
    return [
        IterativeImputer(
            random_state=shared.SEED_IMPUTE + draw,
            max_iter=40,
            tol=1e-3,
            sample_posterior=True,
            initial_strategy="median",
            skip_complete=False,
        )
        for draw in range(N_MICE)
    ]


def process_split(
    dataset: str,
    rate: float,
    split_number: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    X: pd.DataFrame,
    y: pd.Series,
    targets: list[str],
) -> tuple[list[dict], list[dict], list[dict]]:
    X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
    y_train, y_val = y.iloc[train_idx].to_numpy(), y.iloc[val_idx].to_numpy()
    driver = "radius_mean" if dataset == "WBCD" else "Age"
    train_z, val_z = shared.standardize_driver(X_train[driver], X_val[driver])
    alpha = shared.calibrate_intercept(train_z, shared.MAR_BETA, rate)
    train_prob = 1 / (1 + np.exp(-(alpha + shared.MAR_BETA * train_z.to_numpy())))
    val_prob = 1 / (1 + np.exp(-(alpha + shared.MAR_BETA * val_z.to_numpy())))
    result_rows, accuracy_rows, diagnostic_rows = [], [], []

    for mask_id, mask_seed in enumerate(MASK_SEEDS, start=1):
        train_seed = mask_seed + split_number * 1000
        val_seed = train_seed + 100
        train_mask = shared.generate_mask(X_train.index, train_prob, targets, train_seed)
        val_mask = shared.generate_mask(X_val.index, val_prob, targets, val_seed)
        X_train_mar = shared.apply_miss(X_train, train_mask)
        X_val_mar = shared.apply_miss(X_val, val_mask)
        unit_id = f"split_{split_number}_mask_{mask_id}"

        for imputation in IMPUTATIONS:
            if imputation == "mice":
                imputers = make_mice()
                train_sets = [imp.fit_transform(X_train_mar) for imp in imputers]
                val_sets = [imp.transform(X_val_mar) for imp in imputers]
            else:
                imputer = make_imputer(imputation)
                train_sets = [imputer.fit_transform(X_train_mar)]
                val_sets = [imputer.transform(X_val_mar)]

            if rate == 0.20 and imputation == "iterative_single":
                train_imp, val_imp = train_sets[0], val_sets[0]
                if dataset == "Pima":
                    for j, feature in enumerate(X.columns):
                        iqr = np.subtract(*np.percentile(train_imp[:, j], [75, 25]))
                        diagnostic_rows.append({
                            "imputation": imputation,
                            "feature": feature,
                            "zero_iqr": bool(abs(iqr) < 1e-12),
                        })
                for j, feature in enumerate(targets):
                    mask = val_mask[feature].to_numpy(copy=True)
                    if dataset == "Pima":
                        mask &= np.isfinite(X_val[feature].to_numpy(dtype=float))
                    positions = np.flatnonzero(mask)
                    if not len(positions):
                        continue
                    truth = X_val[feature].to_numpy(dtype=float)[positions]
                    estimate = val_imp[positions, X.columns.get_loc(feature)]
                    error = estimate - truth
                    rmse = float(np.sqrt(np.mean(error**2)))
                    train_sd = float(X_train[feature].std(ddof=1))
                    accuracy_rows.append({
                        "dataset": dataset,
                        "imputation": imputation,
                        "feature": feature,
                        "unit_id": unit_id,
                        "n_eval": len(positions),
                        "rmse": rmse,
                        "mae": float(np.mean(np.abs(error))),
                        "nrmse": rmse / train_sd if train_sd > 1e-12 else np.nan,
                    })

            for scaling in SCALINGS:
                for classifier in CLASSIFIERS:
                    scores_by_draw = []
                    is_probability = False
                    for train_imp, val_imp in zip(train_sets, val_sets):
                        scaler = shared.make_scaler(scaling)
                        train_scaled = train_imp if scaler is None else scaler.fit_transform(train_imp)
                        val_scaled = val_imp if scaler is None else scaler.transform(val_imp)
                        model = shared.make_classifier(classifier)
                        model.fit(train_scaled, y_train)
                        if hasattr(model, "predict_proba"):
                            scores_by_draw.append(model.predict_proba(val_scaled)[:, 1])
                            is_probability = True
                        else:
                            scores_by_draw.append(model.decision_function(val_scaled))
                    scores = np.mean(scores_by_draw, axis=0)
                    metrics = compute_classification_metrics(
                        y_val, scores, is_probability=is_probability
                    )
                    result_rows.append({
                        "dataset": dataset,
                        "mar_rate": rate,
                        "split": split_number,
                        "mask_id": mask_id,
                        "unit_id": unit_id,
                        "imputation": imputation,
                        "scaling": scaling,
                        "classifier": classifier,
                        "auc": metrics["roc_auc"],
                        **metrics,
                    })
    return result_rows, accuracy_rows, diagnostic_rows


def summarize_auc(rows: pd.DataFrame) -> pd.DataFrame:
    summary = (
        rows.groupby(
            ["dataset", "mar_rate", "classifier", "imputation", "scaling"],
            observed=True,
        )["auc"]
        .agg(mean_auc="mean", sd_auc="std", n="size")
        .reset_index()
    )
    expected = len(MASK_SEEDS) * 25
    if not summary["n"].eq(expected).all():
        raise ValueError("AUC summary has incomplete split-mask conditions.")
    return summary.drop(columns="n").round(4)


def make_table8(rows: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for dataset in ["WBCD", "Pima"]:
        data = rows[(rows["dataset"] == dataset) & (rows["mar_rate"] == 0.20)]
        for metric in [
            "pr_auc", "brier_score", "log_loss",
            "calibration_slope", "calibration_intercept",
        ]:
            subset = data.dropna(subset=[metric])
            summary = summarize_condition_metric(subset, metric=metric)
            table = build_table3_format(summary, metric=metric, full=True)
            table.insert(0, "Metric", metric)
            table.insert(0, "Dataset", dataset)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def replace_imputation_rows(
    existing_path: Path, new_rows: pd.DataFrame
) -> pd.DataFrame:
    existing = pd.read_csv(existing_path)
    existing = existing[existing["imputation"] != "iterative_single"]
    return pd.concat([existing, new_rows], ignore_index=True, sort=False)


def main() -> None:
    wbcd_X, wbcd_y = load_wbcd()
    rng = np.random.default_rng(shared.SEED_MISSING_WBCD)
    wbcd_targets = sorted(
        rng.choice(
            [column for column in wbcd_X.columns if column != "radius_mean"],
            size=shared.N_INCOMPLETE_PREDICTORS_WBCD,
            replace=False,
        ).tolist()
    )
    pima_X, pima_y = shared.load_pima(ROOT / "data/raw/pima-indians-diabetes.csv")
    pima_targets = [column for column in pima_X.columns if column != "Age"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=shared.SEED_CV)
    wbcd_splits = list(cv.split(wbcd_X, wbcd_y))
    pima_splits = list(cv.split(pima_X, pima_y))

    tasks = [
        ("WBCD", rate, split_no, train, val, wbcd_X, wbcd_y, wbcd_targets)
        for rate in [0.10, 0.20]
        for split_no, (train, val) in enumerate(wbcd_splits, start=1)
    ] + [
        ("Pima", 0.20, split_no, train, val, pima_X, pima_y, pima_targets)
        for split_no, (train, val) in enumerate(pima_splits, start=1)
    ]
    outputs = Parallel(n_jobs=4, verbose=0)(
        delayed(process_split)(*task) for task in tasks
    )
    results = pd.DataFrame([row for result, _, _ in outputs for row in result])
    accuracy_rows = [row for _, accuracy, _ in outputs for row in accuracy]
    diagnostic_rows = [row for _, _, diagnostic in outputs for row in diagnostic]
    for dataset, rate in [("WBCD", 0.10), ("WBCD", 0.20), ("Pima", 0.20)]:
        count = len(results[
            (results["dataset"] == dataset) & (results["mar_rate"] == rate)
        ])
        expected = 75 * len(IMPUTATIONS) * len(SCALINGS) * len(CLASSIFIERS)
        if count != expected:
            raise ValueError(f"Incomplete {dataset} {rate:.0%} results: {count} rows.")

    pima_auc = []
    for rate in [0.05, 0.10]:
        existing = pd.read_csv(
            ROOT / f"results/multi_rate_mar/pima/pima_mar{int(rate * 100)}_all_classifiers.csv"
        )
        existing["dataset"] = "Pima"
        existing["mar_rate"] = rate
        pima_auc.append(summarize_auc(existing))
    wbcd_5_path = ROOT / (
        "results/final_4imputation/multi_rate_mar/wbcd/"
        "wisconsin_mar5_all_classifiers.csv"
    )
    table7_cached_cols = [
        "dataset", "mar_rate", "missing_rate_target", "classifier", "imputation",
        "scaling", "auc",
    ]
    wbcd_5 = pd.read_csv(wbcd_5_path, usecols=lambda col: col in table7_cached_cols)
    wbcd_5["dataset"] = "WBCD"
    wbcd_5["mar_rate"] = 0.05
    wbcd_10 = results[
        (results["dataset"] == "WBCD") & (results["mar_rate"] == 0.10)
    ]
    pima_20 = results[
        (results["dataset"] == "Pima") & (results["mar_rate"] == 0.20)
    ]
    table7 = pd.concat(
        [
            summarize_auc(wbcd_5),
            summarize_auc(wbcd_10),
            *pima_auc,
            summarize_auc(pima_20),
        ],
        ignore_index=True,
    )
    if len(table7) != 180:
        raise ValueError(f"Table 7 has {len(table7)} condition rows, expected 180.")

    table8 = make_table8(results)
    if len(table8) != 88 or table8.isna().any().any():
        raise ValueError("Table 8 is incomplete or contains empty metrics.")

    accuracies = pd.DataFrame(accuracy_rows)
    accuracy_summary = (
        accuracies.groupby(["dataset", "imputation", "feature"], observed=True)
        .agg(
            n_units=("unit_id", "count"),
            total_eval=("n_eval", "sum"),
            rmse_mean=("rmse", "mean"),
            mae_mean=("mae", "mean"),
            nrmse_mean=("nrmse", "mean"),
            nrmse_sd=("nrmse", "std"),
        )
        .reset_index()
        .round(6)
    )
    diagnostic = pd.DataFrame(diagnostic_rows)
    diagnostic_summary = (
        diagnostic.groupby(["imputation", "feature"], observed=True)
        .agg(
            n_fits=("zero_iqr", "size"),
            n_zero_iqr=("zero_iqr", "sum"),
            pct_zero_iqr=("zero_iqr", lambda values: 100 * values.mean()),
        )
        .reset_index()
    )

    table7_path = ROOT / "results/multi_rate_mar/table7_summary.csv"
    table8_path = ROOT / "results/calibration_metrics/table8_summary.csv"
    table4_path = ROOT / "results/pima_diagnostic/robust_scaler_zero_iqr_summary.csv"
    table6_path = ROOT / "results/supplementary_tables/imputation_accuracy_summary.csv"
    table7_path.parent.mkdir(parents=True, exist_ok=True)
    table8_path.parent.mkdir(parents=True, exist_ok=True)
    table7.to_csv(table7_path, index=False)
    table8.to_csv(table8_path, index=False)
    replace_imputation_rows(table4_path, diagnostic_summary).to_csv(table4_path, index=False)
    replace_imputation_rows(table6_path, accuracy_summary).to_csv(table6_path, index=False)

    for path in [table8_path, table7_path, table4_path, table6_path]:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
