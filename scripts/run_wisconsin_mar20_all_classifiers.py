"""
Regenerate results/wisconsin_mar20_all_classifiers.csv

This is a self-contained script that runs only the Wisconsin factorial experiment
with mean / median / MICE imputation, none / standard / robust scaling, and
logistic regression / random forest / RBF-SVM classifiers.

It avoids re-running the earlier baseline-only experiment and analyses in
reproducibility_setup.py.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
MASTER_SEED = 2026
SEED_SPLIT = MASTER_SEED + 0
SEED_MISSING = MASTER_SEED + 1
SEED_CV = MASTER_SEED + 2
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4

TARGET_MISSING_RATE = 0.20
MAR_DRIVER = "radius_mean"
MAR_BETA = 0.8
N_INCOMPLETE_PREDICTORS = 10
MASK_SEEDS = [3001, 3002, 3003]
N_MICE_IMPUTATIONS = 5

IMPUTATIONS = ["mean", "median", "mice"]
SCALINGS = ["none", "standard", "robust"]
CLASSIFIERS = ["logistic_regression", "random_forest", "rbf_svm"]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = RESULTS_DIR / "wisconsin_mar20_all_classifiers.csv"

# ------------------------------------------------------------
# Load Wisconsin data
# ------------------------------------------------------------
ws_data = pd.read_csv("data/raw/wdbc.data", header=None)

base_features = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
suffixes = ["mean", "se", "worst"]
column_names = ["id", "diagnosis"] + [
    f"{feat}_{sfx}" for feat in base_features for sfx in suffixes
]
ws_data.columns = column_names
ws_data["diagnosis"] = ws_data["diagnosis"].map({"M": 1, "B": 0})
ws_data = ws_data.drop(columns="id")

X = ws_data.drop(columns="diagnosis")
y = ws_data["diagnosis"]

print("Dataset shape:", X.shape)
print("Missing X values:", X.isna().sum().sum())

# ------------------------------------------------------------
# CV setup
# ------------------------------------------------------------
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED_CV)
cv_splits = list(cv.split(X, y))
print("Number of CV splits:", len(cv_splits))

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
missingness_targets = [c for c in X.columns if c != MAR_DRIVER]
rng_targets = np.random.default_rng(SEED_MISSING)
incomplete_predictors = rng_targets.choice(
    missingness_targets,
    size=N_INCOMPLETE_PREDICTORS,
    replace=False,
).tolist()
print("Predictors subject to simulated missingness:")
print(incomplete_predictors)


def standardize_driver(train_driver, val_driver):
    mean = train_driver.mean()
    std = train_driver.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        raise ValueError("The MAR driver has zero or invalid training SD.")
    train_z = (train_driver - mean) / std
    val_z = (val_driver - mean) / std
    return train_z, val_z


def calibrate_intercept(z, beta, target_rate):
    def objective(alpha):
        return expit(alpha + beta * z).mean() - target_rate
    return brentq(objective, -30, 30)


def generate_mar_mask(X_train, X_val, train_prob, val_prob,
                      incomplete_predictors, train_seed, val_seed):
    rng_train = np.random.default_rng(train_seed)
    train_prob_matrix = np.tile(train_prob.to_numpy()[:, None], len(incomplete_predictors))
    train_mask_array = rng_train.random(train_prob_matrix.shape) < train_prob_matrix
    train_mask = pd.DataFrame(
        train_mask_array,
        index=X_train.index,
        columns=incomplete_predictors,
    )

    rng_val = np.random.default_rng(val_seed)
    val_prob_matrix = np.tile(val_prob.to_numpy()[:, None], len(incomplete_predictors))
    val_mask_array = rng_val.random(val_prob_matrix.shape) < val_prob_matrix
    val_mask = pd.DataFrame(
        val_mask_array,
        index=X_val.index,
        columns=incomplete_predictors,
    )
    return train_mask, val_mask


def apply_missingness(X_part, mask):
    X_missing = X_part.copy()
    X_missing.loc[:, mask.columns] = X_missing.loc[:, mask.columns].mask(mask)
    return X_missing


def make_imputer(method):
    if method == "mean":
        return SimpleImputer(strategy="mean")
    if method == "median":
        return SimpleImputer(strategy="median")
    if method == "mice":
        return IterativeImputer(
            random_state=SEED_IMPUTE,
            max_iter=40,
            tol=1e-3,
            sample_posterior=True,
        )
    raise ValueError(f"Unknown imputation method: {method}")


def make_mice_imputers(n_imputations):
    return [
        IterativeImputer(
            random_state=SEED_IMPUTE + m,
            max_iter=40,
            tol=1e-3,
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
            solver="liblinear",
            random_state=SEED_MODEL,
            max_iter=10000,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, random_state=SEED_MODEL, n_jobs=1
        )
    if name == "rbf_svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED_MODEL)
    raise ValueError(f"Unknown classifier: {name}")


# ------------------------------------------------------------
# Run factorial experiment
# ------------------------------------------------------------
results = []

for split_number, (train_idx, val_idx) in enumerate(cv_splits, start=1):
    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    y_train = y.iloc[train_idx].to_numpy()
    y_val = y.iloc[val_idx].to_numpy()

    train_z, val_z = standardize_driver(X_train[MAR_DRIVER], X_val[MAR_DRIVER])
    alpha = calibrate_intercept(train_z, beta=MAR_BETA, target_rate=TARGET_MISSING_RATE)
    train_prob = expit(alpha + MAR_BETA * train_z)
    val_prob = expit(alpha + MAR_BETA * val_z)

    for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
        train_seed = mask_seed + split_number * 1000
        val_seed = train_seed + 100

        train_mask, val_mask = generate_mar_mask(
            X_train=X_train,
            X_val=X_val,
            train_prob=train_prob,
            val_prob=val_prob,
            incomplete_predictors=incomplete_predictors,
            train_seed=train_seed,
            val_seed=val_seed,
        )

        X_train_mar = apply_missingness(X_train, train_mask)
        X_val_mar = apply_missingness(X_val, val_mask)

        assert X_train_mar[incomplete_predictors].isna().equals(train_mask)
        assert X_val_mar[incomplete_predictors].isna().equals(val_mask)
        assert X_train_mar[MAR_DRIVER].notna().all()
        assert X_val_mar[MAR_DRIVER].notna().all()

        unit_id = f"split_{split_number}_mask_{mask_number}"

        for imputation in IMPUTATIONS:
            if imputation == "mice":
                mice_imputers = make_mice_imputers(N_MICE_IMPUTATIONS)
                X_train_imp_list = [imp.fit_transform(X_train_mar) for imp in mice_imputers]
                X_val_imp_list = [imp.transform(X_val_mar) for imp in mice_imputers]
                if not all(
                    np.isfinite(X_train_imp_list[m]).all()
                    and np.isfinite(X_val_imp_list[m]).all()
                    for m in range(N_MICE_IMPUTATIONS)
                ):
                    raise ValueError(f"Non-finite imputed values in {unit_id}, imputation=mice.")
            else:
                imputer = make_imputer(imputation)
                X_train_imp = imputer.fit_transform(X_train_mar)
                X_val_imp = imputer.transform(X_val_mar)
                if not (np.isfinite(X_train_imp).all() and np.isfinite(X_val_imp).all()):
                    raise ValueError(f"Non-finite imputed values in {unit_id}, imputation={imputation}.")

            for scaling in SCALINGS:
                for classifier_name in CLASSIFIERS:
                    if imputation == "mice":
                        val_scores_list = []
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
                                val_scores_list.append(model.predict_proba(X_val_final)[:, 1])
                                uses_probability = True
                            else:
                                val_scores_list.append(model.decision_function(X_val_final))
                                uses_probability = False
                        val_scores = np.mean(val_scores_list, axis=0)
                        threshold = 0.50 if uses_probability else 0.0
                    else:
                        scaler = make_scaler(scaling)
                        if scaler is None:
                            X_train_final = X_train_imp
                            X_val_final = X_val_imp
                        else:
                            X_train_final = scaler.fit_transform(X_train_imp)
                            X_val_final = scaler.transform(X_val_imp)
                        model = make_classifier(classifier_name)
                        model.fit(X_train_final, y_train)
                        if hasattr(model, "predict_proba"):
                            val_scores = model.predict_proba(X_val_final)[:, 1]
                            threshold = 0.50
                        else:
                            val_scores = model.decision_function(X_val_final)
                            threshold = 0.0

                    val_predictions = (val_scores >= threshold).astype(int)
                    auc = roc_auc_score(y_val, val_scores)
                    f1 = f1_score(y_val, val_predictions, zero_division=0)

                    results.append({
                        "dataset": "Wisconsin",
                        "missing_rate_target": TARGET_MISSING_RATE,
                        "split": split_number,
                        "mask_id": mask_number,
                        "mask_seed": mask_seed,
                        "unit_id": unit_id,
                        "imputation": imputation,
                        "scaling": scaling,
                        "classifier": classifier_name,
                        "auc": auc,
                        "f1": f1,
                        "train_missing_rate": train_mask.to_numpy().mean(),
                        "val_missing_rate": val_mask.to_numpy().mean(),
                    })

    print(f"Completed split {split_number}/{len(cv_splits)}")

# ------------------------------------------------------------
# Validate and save
# ------------------------------------------------------------
results_df = pd.DataFrame(results)

expected_rows = (
    len(cv_splits)
    * len(MASK_SEEDS)
    * len(IMPUTATIONS)
    * len(SCALINGS)
    * len(CLASSIFIERS)
)

print("\nExperiment completed.")
print("Expected evaluations:", expected_rows)
print("Actual evaluations:", len(results_df))
print("Unique evaluation units:", results_df["unit_id"].nunique())

assert len(results_df) == expected_rows
assert results_df[["auc", "f1"]].notna().all().all()
assert np.isfinite(results_df[["auc", "f1"]].to_numpy()).all()
assert results_df["auc"].between(0, 1).all()
assert results_df["f1"].between(0, 1).all()
assert not results_df.duplicated(subset=["unit_id", "imputation", "scaling", "classifier"]).any()
assert (results_df.groupby("unit_id").size() == 27).all()

results_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nResults saved to: {OUTPUT_FILE.resolve()}")

summary = (
    results_df.groupby(["classifier", "imputation", "scaling"], observed=True)
    .agg(mean_auc=("auc", "mean"), sd_auc=("auc", "std"), n=("auc", "size"))
    .reset_index()
)
print("\nDescriptive summary:")
print(summary.round(4).to_string(index=False))
