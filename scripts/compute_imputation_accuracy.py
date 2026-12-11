"""Compute imputation accuracy on simulated MAR-masked validation entries.

For each dataset (WBCD and Pima), this script re-runs ONLY the imputation
step (not model training) using the exact same CV splits, MAR mask seeds,
and imputation parameters as the main experiment scripts.  It then compares
imputed values against known ground truth for every artificially masked
validation cell and writes per-feature RMSE / MAE / NRMSE summaries.

Outputs (all to results/supplementary_tables/):
    imputation_accuracy_wbcd.csv        — WBCD long-format (unit × feature × method)
    imputation_accuracy_pima.csv         — Pima  long-format (unit × feature × method)
    imputation_accuracy_summary.csv      — Combined aggregated summary

NRMSE = RMSE / training-fold SD of each feature (scale-normalised).
For MICE: the mean of the m=5 imputed datasets is used as the point estimate.
For Pima: zero-coded pre-existing missing values are excluded from evaluation
since their ground truth is unknown.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "results" / "supplementary_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =================================================================== CONFIG
SEED_CV = 2028       # must match main experiment CV seed
SEED_IMPUTE = 2029   # must match main experiment imputation seed
TARGET_MISSING_RATE = 0.20
MAR_BETA = 0.8
MASK_SEEDS = [3001, 3002, 3003]
N_MICE_IMPUTATIONS = 5
N_SPLITS = 5
N_REPEATS = 5

# ============================================================ HELPERS


def standardize_driver(train_d, val_d):
    m, s = train_d.mean(), train_d.std(ddof=1)
    if not np.isfinite(s) or s == 0:
        raise ValueError("Driver SD invalid")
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


def make_imp(method):
    if method == "mean":
        return SimpleImputer(strategy="mean", keep_empty_features=True)
    if method == "median":
        return SimpleImputer(strategy="median", keep_empty_features=True)
    raise ValueError(f"Unknown: {method}")


def make_mice():
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=10, tol=1e-2,
            initial_strategy="median",
            skip_complete=False, sample_posterior=True,
            n_nearest_features=5,
        )
        for m in range(N_MICE_IMPUTATIONS)
    ]


def evaluate_accuracy(
    X_val_imp: np.ndarray,
    X_val_gt: pd.DataFrame,
    val_mask: pd.DataFrame,
    features: list[str],
    X_train: pd.DataFrame,
    *,
    exclude_preexisting_na: list[str] | None = None,
) -> list[dict]:
    """Return per-feature RMSE/MAE/NRMSE on artificially masked cells."""
    exclude = set(exclude_preexisting_na or [])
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
        nrmse = rmse / tsd if tsd > 1e-12 else np.nan
        records.append({
            "feature": feat,
            "n_eval": len(eval_idx),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "nrmse": round(nrmse, 6),
        })
    return records


# ============================================================== WBCD
def run_wbcd() -> pd.DataFrame:
    print("=" * 70)
    print("WBCD — Imputation Accuracy")
    print("=" * 70)

    ws = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "wdbc.data", header=None)
    base = ["radius","texture","perimeter","area","smoothness",
            "compactness","concavity","concave_points","symmetry","fractal_dimension"]
    suf = ["mean","se","worst"]
    cols = ["id","diagnosis"] + [f"{b}_{s}" for b in base for s in suf]
    ws.columns = cols
    ws["diagnosis"] = ws["diagnosis"].map({"M":1,"B":0})
    ws = ws.drop(columns="id")
    X = ws.drop(columns="diagnosis")
    y = ws["diagnosis"]

    driver = "radius_mean"
    targets = [c for c in X.columns if c != driver]
    rng = np.random.default_rng(2027)
    incomplete = sorted(rng.choice(targets, size=10, replace=False).tolist())

    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV)
    splits = list(cv.split(X, y))

    all_records: list[dict] = []
    for si, (ti, vi) in enumerate(splits, 1):
        Xt, Xv = X.iloc[ti].copy(), X.iloc[vi].copy()
        tz, vz = standardize_driver(Xt[driver], Xv[driver])
        alpha = calibrate_intercept(tz.to_numpy(), MAR_BETA, TARGET_MISSING_RATE)
        tp = expit(alpha + MAR_BETA * tz.to_numpy())
        vp = expit(alpha + MAR_BETA * vz.to_numpy())

        for mi, ms in enumerate(MASK_SEEDS, 1):
            tm = generate_mask(Xt.index, tp, incomplete, ms + si*1000)
            vm = generate_mask(Xv.index, vp, incomplete, ms + si*1000 + 100)
            Xt_m = apply_miss(Xt, tm)
            Xv_m = apply_miss(Xv, vm)
            uid = f"split_{si}_mask_{mi}"

            for imp_name in ["mean", "median"]:
                imp = make_imp(imp_name)
                imp.fit(Xt_m)
                Xv_i = imp.transform(Xv_m)
                for r in evaluate_accuracy(Xv_i, Xv, vm, incomplete, Xt):
                    r.update(unit_id=uid, split=si, mask_id=mi, dataset="WBCD",
                             imputation=imp_name)
                    all_records.append(r)

            mice_list = make_mice()
            _ = [imp.fit(Xt_m) for imp in mice_list]
            Xv_mice = [imp.transform(Xv_m) for imp in mice_list]
            Xv_mice_mean = np.mean(Xv_mice, axis=0)
            for r in evaluate_accuracy(Xv_mice_mean, Xv, vm, incomplete, Xt):
                r.update(unit_id=uid, split=si, mask_id=mi, dataset="WBCD",
                         imputation="mice")
                all_records.append(r)

        print(f"  WBCD split {si}/{len(splits)}")

    return pd.DataFrame(all_records)


# ============================================================== PIMA
def run_pima() -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("Pima — Imputation Accuracy")
    print("=" * 70)

    df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv")
    df.columns = [str(c).strip() for c in df.columns]
    ren = {}
    for c in df.columns:
        k = c.lower().replace("_","").replace(" ","")
        m = {"pregnancies":"Pregnancies","glucose":"Glucose",
              "bloodpressure":"BloodPressure","skinthickness":"SkinThickness",
              "insulin":"Insulin","bmi":"BMI",
              "diabetespedigreefunction":"DiabetesPedigreeFunction",
              "age":"Age","outcome":"Outcome","class":"Outcome"}
        if k in m: ren[c]=m[k]
    df = df.rename(columns=ren)
    exp = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
           "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
    df = df[exp].copy()
    for c in exp: df[c] = pd.to_numeric(df[c], errors="raise")

    ZERO_COLS = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
    X = df.drop(columns="Outcome").copy()
    y = df["Outcome"].astype(int).copy()
    for c in ZERO_COLS: X.loc[X[c]==0, c] = np.nan

    driver = "Age"
    targets = [c for c in X.columns if c != driver]

    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED_CV)
    splits = list(cv.split(X, y))

    all_records: list[dict] = []
    for si, (ti, vi) in enumerate(splits, 1):
        Xt, Xv = X.iloc[ti].copy(), X.iloc[vi].copy()
        tz, vz = standardize_driver(Xt[driver], Xv[driver])
        alpha = calibrate_intercept(tz.to_numpy(), MAR_BETA, TARGET_MISSING_RATE)
        tp = expit(alpha + MAR_BETA * tz.to_numpy())
        vp = expit(alpha + MAR_BETA * vz.to_numpy())

        for mi, ms in enumerate(MASK_SEEDS, 1):
            tm = generate_mask(Xt.index, tp, targets, ms + si*1000)
            vm = generate_mask(Xv.index, vp, targets, ms + si*1000 + 100)
            Xt_m = apply_miss(Xt, tm)
            Xv_m = apply_miss(Xv, vm)
            uid = f"split_{si}_mask_{mi}"

            for imp_name in ["mean", "median"]:
                imp = make_imp(imp_name)
                imp.fit(Xt_m)
                Xv_i = imp.transform(Xv_m)
                for r in evaluate_accuracy(
                    Xv_i, Xv, vm, targets, Xt,
                    exclude_preexisting_na=ZERO_COLS,
                ):
                    r.update(unit_id=uid, split=si, mask_id=mi, dataset="Pima",
                             imputation=imp_name)
                    all_records.append(r)

            mice_list = make_mice()
            _ = [imp.fit(Xt_m) for imp in mice_list]
            Xv_mice = [imp.transform(Xv_m) for imp in mice_list]
            Xv_mice_mean = np.mean(Xv_mice, axis=0)
            for r in evaluate_accuracy(
                Xv_mice_mean, Xv, vm, targets, Xt,
                exclude_preexisting_na=ZERO_COLS,
            ):
                r.update(unit_id=uid, split=si, mask_id=mi, dataset="Pima",
                         imputation="mice")
                all_records.append(r)

        print(f"  Pima split {si}/{len(splits)}")

    return pd.DataFrame(all_records)


# ==================================================================== MAIN
if __name__ == "__main__":
    wbcd_df = run_wbcd()
    pima_df = run_pima()

    # Save long-format.
    wbcd_df.to_csv(OUT_DIR / "imputation_accuracy_wbcd.csv", index=False)
    pima_df.to_csv(OUT_DIR / "imputation_accuracy_pima.csv", index=False)

    # Combine.
    combined = pd.concat([wbcd_df, pima_df], ignore_index=True)
    combined.to_csv(OUT_DIR / "imputation_accuracy_rmse.csv", index=False)

    # Aggregated summary.
    summary = (
        combined.groupby(["dataset", "imputation", "feature"], observed=True)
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
    summary.to_csv(OUT_DIR / "imputation_accuracy_summary.csv", index=False)

    print("\n" + "=" * 70)
    print("AGGREGATED IMPUTATION ACCURACY SUMMARY")
    print("(NRMSE = RMSE / training-fold SD; lower = better)")
    print("=" * 70)
    for ds in ["WBCD", "Pima"]:
        sub = summary[summary["dataset"] == ds]
        print(f"\n--- {ds} ---\n")
        piv = sub.pivot(index="feature", columns="imputation", values="nrmse_mean")
        piv = piv[["mean", "median", "mice"]]
        print(piv.round(4).to_string())

    print(f"\nAll outputs saved to: {OUT_DIR.resolve()}")
