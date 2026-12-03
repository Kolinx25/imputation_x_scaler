# Loading necessary libs and setting up the environment for the analysis
import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

# Master_seed
MASTER_SEED = 2026

# Sequential seed assignment
SEED_SPLIT = MASTER_SEED + 0
SEED_MISSING = MASTER_SEED + 1
SEED_CV = MASTER_SEED + 2
SEED_IMPUTE = MASTER_SEED + 3
SEED_MODEL = MASTER_SEED + 4
N_MICE_IMPUTATIONS = 5

print(f"Data split seed: {SEED_SPLIT}")
print(f"Missingness_sim seed: {SEED_MISSING}")
print(f"cross validation seed: {SEED_CV}")
print(f"imputation seed: {SEED_IMPUTE}")
print(f"model seed: {SEED_MODEL}")


# importing and loading the datasets
ws_data = pd.read_csv("data/raw/wdbc.data", header=None)

# building column names for ws_data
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

column_names = ["id", "diagnosis"] + [
    f"{feat}_{sfx}" for feat in base_features for sfx in suffixes
]

# Assigning the column names
ws_data.columns = column_names
print(ws_data.columns.tolist())
print(ws_data.shape)

# encoding outcome variable
ws_data["diagnosis"] = ws_data["diagnosis"].map({"M": 1, "B": 0})

# Dropping ID since it's not a feature
ws_data = ws_data.drop(columns="id")
ws_data.duplicated()
ws_data.isna().sum()

ws_data.describe().sum()

# Separate predictors and outcome
X = ws_data.drop(columns="diagnosis")
y = ws_data["diagnosis"]

# Verify
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Missing X values:", X.isna().sum().sum())
print("Missing y values:", y.isna().sum())

# create the CV structure
from sklearn.model_selection import RepeatedStratifiedKFold

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED_CV)

for repeat, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
    print(repeat, len(train_idx), len(val_idx))


cv_splits = list(cv.split(X, y))

print("Number of CV splits:", len(cv_splits))

# sensitivity condition
N_INCOMPLETE_PREDICTORS = 10

# Create the target columns
MAR_DRIVER = "radius_mean"
N_INCOMPLETE_PREDICTORS = 10
TARGET_MISSING_RATE = 0.20
MAR_BETA = 0.8

MISSINGNESS_TARGETS = [col for col in X.columns if col != MAR_DRIVER]


print("MAR driver:", MAR_DRIVER)
print("Number of target variables:", len(MISSINGNESS_TARGETS))


# Standardize the driver
def standardize_driver(train_driver, val_driver):
    mean = train_driver.mean()
    std = train_driver.std()

    train_z = (train_driver - mean) / std
    val_z = (val_driver - mean) / std

    return train_z, val_z


# create the calibration function
from scipy.special import expit
from scipy.optimize import brentq


def calibrate_intercept(z, beta, target_rate):
    def objective(alpha):
        probabilities = expit(alpha + beta * z)
        return probabilities.mean() - target_rate

    return brentq(objective, -20, 20)


# Test it on one fold
train_idx, val_idx = cv_splits[0]

X_train = X.iloc[train_idx].copy()
X_val = X.iloc[val_idx].copy()

train_z, val_z = standardize_driver(X_train[MAR_DRIVER], X_val[MAR_DRIVER])

alpha = calibrate_intercept(train_z, beta=MAR_BETA, target_rate=TARGET_MISSING_RATE)

print("Calibrated intercept:", alpha)

# Then calculate the probabilities:
train_prob = expit(alpha + MAR_BETA * train_z)
val_prob = expit(alpha + MAR_BETA * val_z)

print("Mean training probability:", train_prob.mean())
print("Mean validation probability:", val_prob.mean())

# create a reproducible random-number generator
rng_targets = np.random.default_rng(SEED_MISSING)

# 10 different predictors
incomplete_predictors = rng_targets.choice(
    MISSINGNESS_TARGETS, size=N_INCOMPLETE_PREDICTORS, replace=False
)

print("Incomplete predictors:")
print(incomplete_predictors)

# Create the missingness RNG
rng_missing = np.random.default_rng(SEED_MISSING)

# Generate probabilities for the 10 incomplete predictors
missing_prob_matrix = np.tile(
    train_prob.to_numpy()[:, np.newaxis], (1, N_INCOMPLETE_PREDICTORS)
)

# Generate the actual 455 × 10 mask
missing_mask_matrix = (
    rng_missing.random((len(train_prob), N_INCOMPLETE_PREDICTORS)) < missing_prob_matrix
)

# Put the mask into a DataFrame
missing_mask_df = pd.DataFrame(
    missing_mask_matrix, index=X_train.index, columns=incomplete_predictors
)

print("Mask shape:", missing_mask_df.shape)
print("Total artificially missing cells:", missing_mask_df.sum().sum())
print("Overall realized missingness:", missing_mask_df.to_numpy().mean())


# Maintaining original training data by creating a copy
X_train_mar = X_train.copy()

# Applying the 10-variable mask
X_train_mar.loc[:, incomplete_predictors] = X_train_mar.loc[
    :, incomplete_predictors
].mask(missing_mask_df)

# Checking missingness count
print(
    pd.DataFrame(
        {"missing_count": missing_mask_df.sum(), "missing_rate": missing_mask_df.mean()}
    )
)

# Confirming the other 20 predictors remain fully observed
fully_observed_predictors = [
    col for col in X.columns if col not in incomplete_predictors
]

print(
    "Missing values in fully observed predictors:",
    X_train_mar[fully_observed_predictors].isna().sum().sum(),
)

# Confirming the MAR driver is untouched
print("Missing radius_mean values:", X_train_mar[MAR_DRIVER].isna().sum())

# Confirming if actual data matches our generated mask
actual_mask = X_train_mar[incomplete_predictors].isna()

print("Mask matches data:", actual_mask.equals(missing_mask_df))

# Generate the validation missingness mask using a separate reproducible random stream
rng_val_missing = np.random.default_rng(SEED_MISSING + 1)

missing_prob_matrix_val = np.tile(
    val_prob.to_numpy()[:, np.newaxis], (1, N_INCOMPLETE_PREDICTORS)
)

missing_mask_matrix_val = (
    rng_val_missing.random((len(val_prob), N_INCOMPLETE_PREDICTORS))
    < missing_prob_matrix_val
)
missing_mask_df_val = pd.DataFrame(
    missing_mask_matrix_val, index=X_val.index, columns=incomplete_predictors
)


# Validation mask check
print("Validation mask shape:", missing_mask_df_val.shape)
print(
    pd.DataFrame(
        {
            "missing_count": missing_mask_df_val.sum(),
            "missing_rate": missing_mask_df_val.mean(),
        }
    )
)

print("Overall validation missingness rate:", missing_mask_df_val.to_numpy().mean())

# apply validated 114 x 10 masks
X_val_mar = X_val.copy()
X_val_mar.loc[:, incomplete_predictors] = X_val_mar.loc[:, incomplete_predictors].mask(
    missing_mask_df_val
)

# Verify X_val_mar
actual_mask_val = X_val_mar[incomplete_predictors].isna()
print("Mask matches validation data:", actual_mask_val.equals(missing_mask_df_val))
fully_observed_predictors = [
    col for col in X.columns if col not in incomplete_predictors
]
print(
    "Missing values in fully observed predictors:",
    X_val_mar[fully_observed_predictors].isna().sum().sum(),
)
print("Missing radius_mean values:", X_val_mar[MAR_DRIVER].isna().sum())
print("Missing outcome values:", y.iloc[val_idx].isna().sum())


# Imputation Step
# Fitting mean imputation on the training
mean_imputer = SimpleImputer(strategy="mean")
mean_imputed_train = mean_imputer.fit_transform(X_train_mar)

# For validation we must only transform
mean_imputed_val = mean_imputer.transform(X_val_mar)

# Control imputed data remains unchanged
mean_no_scale_train = mean_imputed_train
mean_no_scale_val = mean_imputed_val

# Scaling Stage
# Standard Scaler
standard_scaler = StandardScaler()

# fit_transform
standard_train = standard_scaler.fit_transform(mean_imputed_train)
mean_imputed_train = pd.DataFrame(mean_imputed_train)
mean_imputed_train.isna().sum()

# Transform validation
standard_val = standard_scaler.transform(mean_imputed_val)

mean_imputed_val = pd.DataFrame(mean_imputed_val)

# Robust Scaler
robust_scaler = RobustScaler()

# Fit_transform
robust_train = robust_scaler.fit_transform(mean_imputed_train)

# Transform val data
robust_val = robust_scaler.transform(mean_imputed_val)

## Median Imputation

median_imputer = SimpleImputer(strategy="median")
median_imputed_train = median_imputer.fit_transform(X_train_mar)
median_imputed_val = median_imputer.transform(X_val_mar)

# Imputation conditions for median
median_no_scale_train = median_imputed_train
median_no_scale_val = median_imputed_val


# Median to Standard Scaler
median_standard_scaler = StandardScaler()
median_standard_train = median_standard_scaler.fit_transform(median_imputed_train)
median_standard_val = median_standard_scaler.transform(median_imputed_val)

# Median to RobustScaler
median_robust_scaler = RobustScaler()
median_robust_train = median_robust_scaler.fit_transform(median_imputed_train)
median_robust_val = median_robust_scaler.transform(median_imputed_val)


# Exploratory single-imputation example with IterativeImputer
# (the actual experiments below use full MICE with sample_posterior=True
# and probability pooling per Mertens et al., 2020).
mice_imputer = IterativeImputer(random_state=SEED_IMPUTE, max_iter=50)
mice_imputed_train = mice_imputer.fit_transform(X_train_mar)
mice_imputed_val = mice_imputer.transform(X_val_mar)


# Iterative-Bayesian imputation to No Scaling
mice_no_scale_train = mice_imputed_train
mice_no_scale_val = mice_imputed_val

# Iterative-Bayesian imputation to StandardScaler
mice_standard_scaler = StandardScaler()
mice_standard_train = mice_standard_scaler.fit_transform(mice_imputed_train)
mice_standard_val = mice_standard_scaler.transform(mice_imputed_val)


# Iterative-Bayesian imputation to RobustScaler
mice_robust_scaler = RobustScaler()
mice_robust_train = mice_robust_scaler.fit_transform(mice_imputed_train)
mice_robust_val = mice_robust_scaler.transform(mice_imputed_val)


# LR model building
from sklearn.linear_model import LogisticRegression

logistic_model = LogisticRegression(
    random_state=SEED_MODEL, max_iter=10000, solver="liblinear"
)

# Fit on training data
# Starting with mean_imputation

model_mean_no_scale = LogisticRegression(random_state=SEED_MODEL, max_iter=10000)

model_mean_no_scale.fit(mean_no_scale_train, y.iloc[train_idx])

# Generate validation probabilities
mean_no_scale_prob = model_mean_no_scale.predict_proba(mean_no_scale_val)[:, 1]

# Calculating ROC-AUC
from sklearn.metrics import roc_auc_score

auc_mean_no_scale = roc_auc_score(y.iloc[val_idx], mean_no_scale_prob)

print("ROC-AUC:", auc_mean_no_scale)

# Classifier threshold
mean_no_scale_pred = (mean_no_scale_prob >= 0.50).astype(int)


from sklearn.metrics import f1_score

f1_mean_no_scale = f1_score(y.iloc[val_idx], mean_no_scale_pred)

print("F1:", f1_mean_no_scale)

# defining the 9 conditions
conditions = {
    "mean_none": {"imputation": "mean", "scaling": "none"},
    "mean_standard": {"imputation": "mean", "scaling": "standard"},
    "mean_robust": {"imputation": "mean", "scaling": "robust"},
    "median_none": {"imputation": "median", "scaling": "none"},
    "median_standard": {"imputation": "median", "scaling": "standard"},
    "median_robust": {"imputation": "median", "scaling": "robust"},
    "mice_none": {"imputation": "mice", "scaling": "none"},
    "mice_standard": {"imputation": "mice", "scaling": "standard"},
    "mice_robust": {"imputation": "mice", "scaling": "robust"},
}


# Experimental function
def run_condition(X_train_mar, X_val_mar, y_train, y_val, imputation, scaling):

    # 1. Imputation

    if imputation == "mean":
        imputer = SimpleImputer(strategy="mean")
        X_train_imp = imputer.fit_transform(X_train_mar)
        X_val_imp = imputer.transform(X_val_mar)

    elif imputation == "median":
        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train_mar)
        X_val_imp = imputer.transform(X_val_mar)

    elif imputation == "mice":
        # Full MICE: M independent imputations, then probability pooling
        # (Mertens et al., 2020) across the M logistic regression models.
        mice_imputers = [
            IterativeImputer(
                random_state=SEED_IMPUTE + m,
                max_iter=40,
                tol=1e-3,
                sample_posterior=True,
            )
            for m in range(N_MICE_IMPUTATIONS)
        ]
        X_train_imp_list = [imp.fit_transform(X_train_mar) for imp in mice_imputers]
        X_val_imp_list = [imp.transform(X_val_mar) for imp in mice_imputers]
    else:
        raise ValueError("Unknown imputation method")

    # 2. Scaling + model + predictions

    if imputation == "mice":
        val_prob_list = []
        for m in range(N_MICE_IMPUTATIONS):
            if scaling == "none":
                X_train_final = X_train_imp_list[m]
                X_val_final = X_val_imp_list[m]
            elif scaling == "standard":
                scaler = StandardScaler()
                X_train_final = scaler.fit_transform(X_train_imp_list[m])
                X_val_final = scaler.transform(X_val_imp_list[m])
            elif scaling == "robust":
                scaler = RobustScaler()
                X_train_final = scaler.fit_transform(X_train_imp_list[m])
                X_val_final = scaler.transform(X_val_imp_list[m])
            else:
                raise ValueError("Unknown scaling method")

            model = LogisticRegression(
                solver="liblinear",
                random_state=SEED_MODEL + m,
                max_iter=10000,
            )
            model.fit(X_train_final, y_train)
            val_prob_list.append(model.predict_proba(X_val_final)[:, 1])

        val_prob = np.mean(val_prob_list, axis=0)

    else:
        if scaling == "none":
            X_train_final = X_train_imp
            X_val_final = X_val_imp
        elif scaling == "standard":
            scaler = StandardScaler()
            X_train_final = scaler.fit_transform(X_train_imp)
            X_val_final = scaler.transform(X_val_imp)
        elif scaling == "robust":
            scaler = RobustScaler()
            X_train_final = scaler.fit_transform(X_train_imp)
            X_val_final = scaler.transform(X_val_imp)
        else:
            raise ValueError("Unknown scaling method")

        model = LogisticRegression(
            solver="liblinear", random_state=SEED_MODEL, max_iter=10000
        )
        model.fit(X_train_final, y_train)
        val_prob = model.predict_proba(X_val_final)[:, 1]

    val_pred = (val_prob >= 0.50).astype(int)

    # 3. Evaluation

    auc = roc_auc_score(y_val, val_prob)

    f1 = f1_score(y_val, val_pred)

    return {"auc": auc, "f1": f1}


# mean + no scaling
test_result = run_condition(
    X_train_mar=X_train_mar,
    X_val_mar=X_val_mar,
    y_train=y.iloc[train_idx],
    y_val=y.iloc[val_idx],
    imputation="mean",
    scaling="none",
)

print(test_result)

# All 9 conditions
results = []

for condition_name, settings in conditions.items():
    result = run_condition(
        X_train_mar=X_train_mar,
        X_val_mar=X_val_mar,
        y_train=y.iloc[train_idx],
        y_val=y.iloc[val_idx],
        imputation=settings["imputation"],
        scaling=settings["scaling"],
    )

    results.append(
        {
            "condition": condition_name,
            "imputation": settings["imputation"],
            "scaling": settings["scaling"],
            "auc": result["auc"],
            "f1": result["f1"],
        }
    )

results_df = pd.DataFrame(results)

print(results_df)


# MASK SEED
MASK_SEEDS = [3001, 3002, 3003]

print("Mask seeds:", MASK_SEEDS)


# One MASK Generation
def generate_mar_mask(
    X_train, X_val, train_prob, val_prob, incomplete_predictors, train_seed, val_seed
):

    # Training mask

    rng_train = np.random.default_rng(train_seed)

    train_prob_matrix = np.tile(
        train_prob.to_numpy()[:, np.newaxis], (1, len(incomplete_predictors))
    )

    train_mask_matrix = rng_train.random(train_prob_matrix.shape) < train_prob_matrix

    train_mask = pd.DataFrame(
        train_mask_matrix, index=X_train.index, columns=incomplete_predictors
    )

    # Validation mask

    rng_val = np.random.default_rng(val_seed)

    val_prob_matrix = np.tile(
        val_prob.to_numpy()[:, np.newaxis], (1, len(incomplete_predictors))
    )

    val_mask_matrix = rng_val.random(val_prob_matrix.shape) < val_prob_matrix

    val_mask = pd.DataFrame(
        val_mask_matrix, index=X_val.index, columns=incomplete_predictors
    )

    return train_mask, val_mask


# Test the 3 masks on the current folds
mar_masks = {}

for mask_number, seed in enumerate(MASK_SEEDS, start=1):
    train_mask, val_mask = generate_mar_mask(
        X_train=X_train,
        X_val=X_val,
        train_prob=train_prob,
        val_prob=val_prob,
        incomplete_predictors=incomplete_predictors,
        train_seed=seed,
        val_seed=seed + 100,
    )

    mar_masks[f"mask_{mask_number}"] = {"train": train_mask, "val": val_mask}

    print(
        f"Mask {mask_number}:",
        "train missingness =",
        train_mask.to_numpy().mean(),
        "| validation missingness =",
        val_mask.to_numpy().mean(),
    )


# Create the experiment loop
# Full 20% MAR factorial experiment
results = []

for split_number, (train_idx, val_idx) in enumerate(cv_splits, start=1):
    # 1. Obtain the current training and validation partitions
    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # 2. Standardize the MAR driver using training statistics only
    train_z, val_z = standardize_driver(X_train[MAR_DRIVER], X_val[MAR_DRIVER])

    # 3. Calibrate the intercept using training data only
    alpha = calibrate_intercept(train_z, beta=MAR_BETA, target_rate=TARGET_MISSING_RATE)

    # 4. Generate training and validation probabilities
    train_prob = expit(alpha + MAR_BETA * train_z)
    val_prob = expit(alpha + MAR_BETA * val_z)

    # 5. Repeat the experiment with three independent masks
    for mask_number, mask_seed in enumerate(MASK_SEEDS, start=1):
        # Derive reproducible seeds for this split and mask
        train_seed = mask_seed + (split_number * 1000)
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

        # Apply identical masks to all nine conditions
        X_train_mar = X_train.copy()
        X_val_mar = X_val.copy()

        X_train_mar.loc[:, incomplete_predictors] = X_train_mar.loc[
            :, incomplete_predictors
        ].mask(train_mask)

        X_val_mar.loc[:, incomplete_predictors] = X_val_mar.loc[
            :, incomplete_predictors
        ].mask(val_mask)

        # 6. Verify the masks were applied correctly
        assert X_train_mar[incomplete_predictors].isna().equals(train_mask)

        assert X_val_mar[incomplete_predictors].isna().equals(val_mask)

        assert X_train_mar[MAR_DRIVER].notna().all()
        assert X_val_mar[MAR_DRIVER].notna().all()

        # 7. Evaluate all nine preprocessing conditions
        for condition_name, settings in conditions.items():
            result = run_condition(
                X_train_mar=X_train_mar,
                X_val_mar=X_val_mar,
                y_train=y_train,
                y_val=y_val,
                imputation=settings["imputation"],
                scaling=settings["scaling"],
            )

            results.append(
                {
                    "dataset": "Wisconsin",
                    "missing_rate_target": TARGET_MISSING_RATE,
                    "split": split_number,
                    "mask_id": mask_number,
                    "mask_seed": mask_seed,
                    "unit_id": f"split_{split_number}_mask_{mask_number}",
                    "condition": condition_name,
                    "imputation": settings["imputation"],
                    "scaling": settings["scaling"],
                    "auc": result["auc"],
                    "f1": result["f1"],
                    "train_missing_rate": train_mask.to_numpy().mean(),
                    "val_missing_rate": val_mask.to_numpy().mean(),
                }
            )

    # Progress report after each train-validation split
    print(f"Completed split {split_number}/{len(cv_splits)}")

# Convert all results to a DataFrame
results_df = pd.DataFrame(results)

print("\nExperiment completed.")
print("Total model evaluations:", len(results_df))
print("Unique splits:", results_df["split"].nunique())
print("Unique masks:", results_df["mask_id"].nunique())
print("Preprocessing conditions:", results_df["condition"].nunique())

print(results_df.head())

# Check that the experiment is complete

# Expected design: 25 splits × 3 masks × 9 conditions

expected_rows = len(cv_splits) * len(MASK_SEEDS) * len(conditions)

assert len(results_df) == expected_rows
assert not results_df[["auc", "f1"]].isna().any().any()

# Every matched split-mask unit must contain all nine conditions
condition_counts = results_df.groupby("unit_id")["condition"].nunique()

assert (condition_counts == 9).all()

# Each matched unit must contain each condition exactly once
duplicate_conditions = results_df.duplicated(subset=["unit_id", "condition"]).sum()

assert duplicate_conditions == 0

print("Expected rows:", expected_rows)
print("Actual rows:", len(results_df))
print("All units contain nine conditions:", (condition_counts == 9).all())
print("Duplicate unit-condition records:", duplicate_conditions)
print("\nMean realized missingness:")
print(results_df[["train_missing_rate", "val_missing_rate"]].mean())

# Save your results

from pathlib import Path

output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(output_dir / "wisconsin_mar20_results.csv", index=False)

print("Results saved to results/wisconsin_mar20_results.csv")


# plot
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Load the experiment results
df = pd.read_csv("results/wisconsin_mar20_results.csv")

# Set visualization style
sns.set_theme(style="whitegrid", font_scale=1.1)
fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)

# Custom color palette for scaling
palette = {"none": "#e74c3c", "standard": "#3498db", "robust": "#2ecc71"}
order_imp = ["mean", "median", "mice"]
hue_order = ["none", "standard", "robust"]

# 1. ROC-AUC Plot
sns.boxplot(
    data=df,
    x="imputation",
    y="auc",
    hue="scaling",
    order=order_imp,
    hue_order=hue_order,
    palette=palette,
    ax=axes[0],
    showmeans=True,
    meanprops={
        "marker": "o",
        "markerfacecolor": "white",
        "markeredgecolor": "black",
    },
)
axes[0].set_title(
    "Test ROC-AUC across 675 Evaluations (20% MAR)",
    fontsize=14,
    fontweight="bold",
)
axes[0].set_xlabel("Imputation Method", fontweight="bold")
axes[0].set_ylabel("ROC-AUC", fontweight="bold")
axes[0].legend(title="Scaling", loc="lower right")

# 2. F1-Score Plot
sns.boxplot(
    data=df,
    x="imputation",
    y="f1",
    hue="scaling",
    order=order_imp,
    hue_order=hue_order,
    palette=palette,
    ax=axes[1],
    showmeans=True,
    meanprops={
        "marker": "o",
        "markerfacecolor": "white",
        "markeredgecolor": "black",
    },
)
axes[1].set_title(
    "Test F1-Score across 675 Evaluations (20% MAR)",
    fontsize=14,
    fontweight="bold",
)
axes[1].set_xlabel("Imputation Method", fontweight="bold")
axes[1].set_ylabel("F1-Score (Threshold = 0.50)", fontweight="bold")
axes[1].legend(title="Scaling", loc="lower right")

plt.tight_layout()
plt.savefig("results/wisconsin_mar20_performance.png", dpi=300)
plt.show()


# STATISTICAL ANALYSIS: WISCONSIN 20% MAR EXPERIMENT

import pingouin as pg
import statsmodels.formula.api as smf
from pathlib import Path

# 1. Load and validate results
results_path = Path("results/wisconsin_mar20_results.csv")

if not results_path.exists():
    raise FileNotFoundError(f"Results file not found: {results_path.resolve()}")

df = pd.read_csv(results_path)

required_columns = {
    "split",
    "mask_id",
    "condition",
    "imputation",
    "scaling",
    "auc",
    "f1",
}

missing_columns = required_columns.difference(df.columns)

if missing_columns:
    raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

# Preserve a consistent identifier for each matched split-mask unit.
df["unit_id"] = (
    "split_" + df["split"].astype(str) + "_mask_" + df["mask_id"].astype(str)
)

df["imputation"] = pd.Categorical(
    df["imputation"], categories=["mean", "median", "mice"], ordered=True
)

df["scaling"] = pd.Categorical(
    df["scaling"], categories=["none", "standard", "robust"], ordered=True
)

if df[["auc", "f1"]].isna().any().any():
    raise ValueError("AUC or F1 contains missing values.")

if not np.isfinite(df[["auc", "f1"]].to_numpy()).all():
    raise ValueError("AUC or F1 contains infinite values.")

# Confirm complete factorial design
expected_conditions = 9
condition_counts = df.groupby("unit_id", observed=True)["condition"].nunique()

if not (condition_counts == expected_conditions).all():
    raise ValueError("Some split-mask units do not contain all nine conditions.")

if df.duplicated(["unit_id", "condition"]).any():
    raise ValueError("Duplicate unit-condition observations detected.")

print("Total evaluations:", len(df))
print("Matched split-mask units:", df["unit_id"].nunique())
print("Imputation levels:", df["imputation"].nunique())
print("Scaling levels:", df["scaling"].nunique())

# 2. Descriptive statistics
summary = (
    df.groupby(["imputation", "scaling"], observed=True)
    .agg(
        mean_auc=("auc", "mean"),
        sd_auc=("auc", "std"),
        median_auc=("auc", "median"),
        mean_f1=("f1", "mean"),
        sd_f1=("f1", "std"),
        n=("auc", "size"),
    )
    .reset_index()
)

print("\nDESCRIPTIVE PERFORMANCE")
print(summary.round(4).to_string(index=False))

# 3. Two-way repeated-measures ANOVA
print("\n" + "=" * 65)
print("TWO-WAY REPEATED-MEASURES ANOVA: ROC-AUC")
print("=" * 65)

aov_auc = pg.rm_anova(
    data=df,
    dv="auc",
    within=["imputation", "scaling"],
    subject="unit_id",
    detailed=True,
    effsize="np2",
)

print(aov_auc.to_string(index=False))

# Display Greenhouse-Geisser corrected p-values where available.
if "p-GG-corr" in aov_auc.columns:
    print("\nGreenhouse-Geisser corrected p-values:")
    print(aov_auc[["Source", "p-GG-corr"]].to_string(index=False))
else:
    print(
        "\nThis Pingouin version did not return p-GG-corr. "
        "Check the installed version and ANOVA output."
    )

# 4. Post-hoc comparisons: imputation within each scaling level
print("\n" + "=" * 65)
print("POST-HOC IMPUTATION COMPARISONS WITHIN EACH SCALING LEVEL")
print("=" * 65)

for scale in ["none", "standard", "robust"]:
    subset = df.loc[df["scaling"] == scale].copy()

    # Explicitly verify the matched design.
    counts = subset.groupby("unit_id", observed=True)["imputation"].nunique()

    if not (counts == 3).all():
        raise ValueError(f"Incomplete imputation comparisons for scaling={scale}")

    posthoc = pg.pairwise_tests(
        data=subset,
        dv="auc",
        within="imputation",
        subject="unit_id",
        padjust="bonf",
        effsize="hedges",
        return_desc=True,
    )

    print(f"\n--- Scaling: {scale.upper()} ---")
    print(posthoc.to_string(index=False))

# 5. Linear mixed-effects model: exploratory sensitivity analysis
print("\n" + "=" * 65)
print("LINEAR MIXED-EFFECTS MODEL")
print("=" * 65)

lmm = smf.mixedlm(
    "auc ~ C(imputation, Treatment(reference='mean'))"
    " * C(scaling, Treatment(reference='none'))",
    data=df,
    groups=df["unit_id"],
)

try:
    lmm_result = lmm.fit(reml=True, method="lbfgs")
    print(lmm_result.summary())
except Exception as exc:
    print("Mixed-effects model did not converge successfully.")
    print(f"Error: {exc}")

# 6. Save the descriptive summary and ANOVA output
summary.to_csv("results/wisconsin_mar20_descriptive_summary.csv", index=False)

aov_auc.to_csv("results/wisconsin_mar20_anova.csv", index=False)

print("\nAnalysis tables saved in the results/ directory.")
print(
    "Note: repeated CV splits overlap in their training data. "
    "Treat conventional inferential p-values as exploratory."
)

# Fit the repeated-measures interaction model:
import pandas as pd
import statsmodels.formula.api as smf


from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_FILE = RESULTS_DIR / "wisconsin_mar20_results.csv"
ALL_CLASSIFIERS_FILE = RESULTS_DIR / "wisconsin_mar20_all_classifiers.csv"

IMPUTATIONS = ["mean", "median", "mice"]
SCALINGS = ["none", "standard", "robust"]
CLASSIFIERS = ["logistic_regression", "random_forest", "rbf_svm"]

# ============================================================
# HELPERS
# ============================================================


def load_and_validate(path, include_classifier=False):
    """Load results and validate the factorial experiment."""

    df = pd.read_csv(path)

    required = ["split", "mask_id", "imputation", "scaling", "auc", "f1"]
    if include_classifier:
        required.append("classifier")

    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    df["unit_id"] = (
        "split_" + df["split"].astype(str) + "_mask_" + df["mask_id"].astype(str)
    )

    if df[required].isnull().any().any():
        raise ValueError(f"{path}: missing values found in required columns.")

    for metric in ["auc", "f1"]:
        df[metric] = pd.to_numeric(df[metric], errors="raise")
        if not np.isfinite(df[metric]).all():
            raise ValueError(f"{path}: {metric} contains NaN or infinity.")

    if not df["auc"].between(0, 1).all():
        raise ValueError("ROC-AUC values must be between 0 and 1.")

    if not df["f1"].between(0, 1).all():
        raise ValueError("F1 values must be between 0 and 1.")

    expected_levels = {
        "imputation": IMPUTATIONS,
        "scaling": SCALINGS,
    }
    if include_classifier:
        expected_levels["classifier"] = CLASSIFIERS

    for col, levels in expected_levels.items():
        unexpected = sorted(set(df[col].dropna().astype(str)) - set(levels))
        if unexpected:
            raise ValueError(
                f"Unexpected values in {col}: {unexpected}. Expected values: {levels}"
            )

        df[col] = pd.Categorical(df[col], categories=levels, ordered=True)

    # Each evaluation unit must have every factorial combination once.
    factors = ["imputation", "scaling"]
    expected_per_unit = len(IMPUTATIONS) * len(SCALINGS)

    if include_classifier:
        factors.append("classifier")
        expected_per_unit *= len(CLASSIFIERS)

    if df.duplicated(["unit_id"] + factors).any():
        raise ValueError("Duplicate evaluation-unit/factor combinations found.")

    counts = df.groupby("unit_id", observed=True).size()
    bad_units = counts[counts != expected_per_unit]

    if not bad_units.empty:
        raise ValueError(
            f"Some units do not have all {expected_per_unit} conditions:\n"
            f"{bad_units.to_string()}"
        )

    return df


def fit_mixed_model(formula, df):
    """Fit an exploratory mixed model with optimizer fallbacks."""

    last_error = None

    for method in ["lbfgs", "bfgs", "powell"]:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")

                result = smf.mixedlm(
                    formula, data=df, groups=df["unit_id"], re_formula="1"
                ).fit(reml=True, method=method, maxiter=2000, disp=False)

            print(f"\nOptimizer: {method}")
            print(f"Converged: {result.converged}")

            for warning in caught:
                print(f"MODEL WARNING: {warning.message}")

            if result.converged:
                return result

            last_error = RuntimeError(f"Model did not converge using {method}")

        except Exception as exc:
            last_error = exc
            print(f"Fit failed using {method}: {exc}")

    raise RuntimeError(f"All model-fitting attempts failed. Last error: {last_error}")


def joint_wald_test(result, term_labels, output_name):
    """
    Joint Wald test of specified fixed-effect coefficients.

    This tests whether all selected coefficients equal zero.
    """

    fixed_names = list(result.fe_params.index)
    selected = [
        name
        for name in fixed_names
        if all(label in name for label in term_labels) and ":" in name
    ]

    if not selected:
        raise ValueError(f"No coefficients found for interaction: {term_labels}")

    # MixedLM parameter vector starts with fixed effects.
    # Add zero columns for variance parameters.
    n_parameters = len(result.params)
    R = np.zeros((len(selected), n_parameters))

    for row, name in enumerate(selected):
        R[row, fixed_names.index(name)] = 1.0

    test = result.wald_test(R, use_f=False, scalar=True)

    output = {
        "test": output_name,
        "coefficients_tested": "; ".join(selected),
        "chi2": float(np.asarray(test.statistic).squeeze()),
        "df": len(selected),
        "p_value": float(np.asarray(test.pvalue).squeeze()),
    }

    print(f"\nJOINT TEST: {output_name}")
    print(f"Coefficients: {', '.join(selected)}")
    print(f"Chi-square = {output['chi2']:.4f}")
    print(f"df = {output['df']}")
    print(f"p-value = {output['p_value']:.6g}")

    return output


def save_descriptives(df, filename, factors):
    summary = (
        df.groupby(factors, observed=True)
        .agg(
            mean_auc=("auc", "mean"),
            sd_auc=("auc", "std"),
            mean_f1=("f1", "mean"),
            sd_f1=("f1", "std"),
            n=("auc", "size"),
        )
        .reset_index()
    )

    summary.to_csv(RESULTS_DIR / filename, index=False)
    print("\nDESCRIPTIVE PERFORMANCE")
    print(summary.to_string(index=False))
    return summary


# ============================================================
# PART A: CURRENT LOGISTIC-REGRESSION BASELINE
# ============================================================

if not BASELINE_FILE.exists():
    raise FileNotFoundError(f"Cannot find {BASELINE_FILE}")

df = load_and_validate(BASELINE_FILE, include_classifier=False)

print("\n============================================================")
print("BASELINE: IMPUTATION × SCALING")
print("============================================================")
print(f"Rows: {len(df)}")
print(f"Evaluation units: {df['unit_id'].nunique()}")

save_descriptives(
    df, "wisconsin_mar20_descriptive_summary.csv", ["imputation", "scaling"]
)

formula_baseline = (
    "auc ~ "
    "C(imputation, Treatment(reference='mean')) * "
    "C(scaling, Treatment(reference='none'))"
)

baseline_model = fit_mixed_model(formula_baseline, df)

print("\nBASELINE MIXED MODEL")
print(baseline_model.summary())

baseline_tests = [
    joint_wald_test(
        baseline_model, ["imputation", "scaling"], "Imputation × scaling interaction"
    )
]

pd.DataFrame(baseline_tests).to_csv(
    RESULTS_DIR / "wisconsin_mar20_interaction_tests.csv", index=False
)

# Save fixed-effect coefficients and confidence intervals.
# Save fixed-effect coefficients and confidence intervals
ci = baseline_model.conf_int()

fixed_effects = pd.DataFrame(
    {
        "term": baseline_model.fe_params.index.astype(str).tolist(),
        "estimate": baseline_model.fe_params.to_numpy(),
        "std_error": baseline_model.bse_fe.to_numpy(),
        "p_value": baseline_model.pvalues.loc[
            baseline_model.fe_params.index
        ].to_numpy(),
        "ci_lower": ci.iloc[: len(baseline_model.fe_params), 0].to_numpy(),
        "ci_upper": ci.iloc[: len(baseline_model.fe_params), 1].to_numpy(),
    }
)

fixed_effects.to_csv(
    RESULTS_DIR / "wisconsin_mar20_baseline_coefficients.csv", index=False
)

print("\nBASELINE FIXED EFFECTS")
print(fixed_effects.to_string(index=False))

# ============================================================
# PART B: OPTIONAL THREE-CLASSIFIER ANALYSIS
#
# This section runs only if the combined classifier results file
# exists and contains all 3 classifiers and all 27 conditions
# per evaluation unit.
# ============================================================

if ALL_CLASSIFIERS_FILE.exists():
    df3 = load_and_validate(ALL_CLASSIFIERS_FILE, include_classifier=True)

    print("\n============================================================")
    print("THREE-CLASSIFIER ANALYSIS")
    print("============================================================")
    print(f"Rows: {len(df3)}")
    print(f"Evaluation units: {df3['unit_id'].nunique()}")

    save_descriptives(
        df3,
        "wisconsin_mar20_all_classifiers_summary.csv",
        ["classifier", "imputation", "scaling"],
    )

    formula_three_way = (
        "auc ~ C(imputation, Treatment(reference='mean')) * "
        "C(scaling, Treatment(reference='none')) * "
        "C(classifier, Treatment(reference='logistic_regression'))"
    )

    model3 = fit_mixed_model(formula_three_way, df3)

    print("\nTHREE-CLASSIFIER MIXED MODEL")
    print(model3.summary())

    three_way_tests = [
        joint_wald_test(
            model3,
            ["imputation", "scaling"],
            "Imputation × scaling interaction (averaged over classifiers)",
        ),
        joint_wald_test(
            model3,
            ["imputation", "scaling", "classifier"],
            "Imputation × scaling × classifier interaction",
        ),
    ]

    pd.DataFrame(three_way_tests).to_csv(
        RESULTS_DIR / "wisconsin_mar20_three_classifier_interactions.csv", index=False
    )

    model3_ci = model3.conf_int()
    model3_names = list(model3.fe_params.index)

    model3_effects = pd.DataFrame(
        {
            "term": model3_names,
            "estimate": [model3.fe_params[n] for n in model3_names],
            "std_error": [model3.bse_fe.loc[n] for n in model3_names],
            "p_value": [model3.pvalues[n] for n in model3_names],
            "ci_lower": [model3_ci.loc[n, 0] for n in model3_names],
            "ci_upper": [model3_ci.loc[n, 1] for n in model3_names],
        }
    )

    model3_effects.to_csv(
        RESULTS_DIR / "wisconsin_mar20_three_classifier_coefficients.csv", index=False
    )

else:
    print("\nTHREE-CLASSIFIER ANALYSIS SKIPPED")
    print(f"File not found: {ALL_CLASSIFIERS_FILE}")
    print(
        "First evaluate logistic regression, Random Forest, and RBF-SVM "
        "under all 27 conditions and save the combined results to this file."
    )

print("\nAnalysis finished. Output files are in:", RESULTS_DIR.resolve())
print(
    "\nIMPORTANT: Mixed-model p-values are exploratory. "
    "The random intercept does not account for patient overlap "
    "across repeated cross-validation splits."
)


# Evaluate all three classifiers

# ============================================================
# THREE-CLASSIFIER FACTORIAL EXPERIMENT
# 3 imputers × 3 scalers × 3 classifiers
# 25 CV splits × 3 masks = 75 matched evaluation units
# Expected total: 75 × 27 = 2,025 evaluations
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.special import expit
from scipy.optimize import brentq

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, f1_score

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

TARGET_MISSING_RATE = 0.20
MAR_DRIVER = "radius_mean"
MAR_BETA = 0.8
N_INCOMPLETE_PREDICTORS = 10
MASK_SEEDS = [3001, 3002, 3003]
N_MICE_IMPUTATIONS = 5

IMPUTATIONS = ["mean", "median", "mice"]
SCALINGS = ["none", "standard", "robust"]

CLASSIFIERS = [
    "logistic_regression",
    "random_forest",
    "rbf_svm",
]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "wisconsin_mar20_all_classifiers.csv"

# ------------------------------------------------------------
# 2. VALIDATE EXISTING DATA AND CV SETUP
# ------------------------------------------------------------

if "X" not in globals() or "y" not in globals():
    raise NameError("X and y must exist before running this experiment.")

if "cv_splits" not in globals():
    raise NameError("Create cv_splits using RepeatedStratifiedKFold first.")

if len(X) != len(y):
    raise ValueError("X and y have different numbers of rows.")

if X.isna().any().any():
    raise ValueError(
        "The original X contains missing values. Check the raw dataset "
        "before applying the simulated MAR mechanism."
    )

if MAR_DRIVER not in X.columns:
    raise ValueError(f"MAR driver {MAR_DRIVER!r} is not in X.")

if y.isna().any():
    raise ValueError("The outcome y contains missing values.")

if set(pd.Series(y).unique()) != {0, 1}:
    raise ValueError("This experiment expects a binary outcome coded 0 and 1.")

print("Dataset shape:", X.shape)
print("Number of CV splits:", len(cv_splits))
print("Target MAR rate:", TARGET_MISSING_RATE)
print("Mask seeds:", MASK_SEEDS)

# ------------------------------------------------------------
# 3. SELECT THE SAME 10 INCOMPLETE PREDICTORS REPRODUCIBLY
# ------------------------------------------------------------

missingness_targets = [c for c in X.columns if c != MAR_DRIVER]

if len(missingness_targets) < N_INCOMPLETE_PREDICTORS:
    raise ValueError("Not enough predictors to create the requested MAR mask.")

rng_targets = np.random.default_rng(SEED_MISSING)

incomplete_predictors = rng_targets.choice(
    missingness_targets,
    size=N_INCOMPLETE_PREDICTORS,
    replace=False,
).tolist()

print("\nPredictors subject to simulated missingness:")
print(incomplete_predictors)

# ------------------------------------------------------------
# 4. MAR HELPER FUNCTIONS
# ------------------------------------------------------------


def standardize_driver(train_driver, val_driver):
    """Standardize the MAR driver using training-fold statistics."""
    mean = train_driver.mean()
    std = train_driver.std(ddof=1)

    if not np.isfinite(std) or std == 0:
        raise ValueError("The MAR driver has zero or invalid training SD.")

    train_z = (train_driver - mean) / std
    val_z = (val_driver - mean) / std

    return train_z, val_z


def calibrate_intercept(z, beta, target_rate):
    """Calibrate the MAR intercept to the target training missingness rate."""

    def objective(alpha):
        return expit(alpha + beta * z).mean() - target_rate

    return brentq(objective, -30, 30)


def generate_mar_mask(
    X_train,
    X_val,
    train_prob,
    val_prob,
    incomplete_predictors,
    train_seed,
    val_seed,
):
    """Generate matched MAR masks for training and validation data."""

    rng_train = np.random.default_rng(train_seed)
    train_prob_matrix = np.tile(
        train_prob.to_numpy()[:, None],
        (1, len(incomplete_predictors)),
    )
    train_mask = pd.DataFrame(
        rng_train.random(train_prob_matrix.shape) < train_prob_matrix,
        index=X_train.index,
        columns=incomplete_predictors,
    )

    rng_val = np.random.default_rng(val_seed)
    val_prob_matrix = np.tile(
        val_prob.to_numpy()[:, None],
        (1, len(incomplete_predictors)),
    )
    val_mask = pd.DataFrame(
        rng_val.random(val_prob_matrix.shape) < val_prob_matrix,
        index=X_val.index,
        columns=incomplete_predictors,
    )

    return train_mask, val_mask


def apply_missingness(X_part, mask):
    """Apply a pre-generated mask without changing the original data."""
    X_missing = X_part.copy()
    X_missing.loc[:, mask.columns] = X_missing.loc[:, mask.columns].mask(mask)
    return X_missing


# ------------------------------------------------------------
# 5. IMPUTATION AND SCALING HELPERS
# ------------------------------------------------------------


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
    """Return M independent IterativeImputer instances for full MICE."""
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

    elif name == "random_forest":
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


# ------------------------------------------------------------
# 6. RUN THE COMPLETE FACTORIAL EXPERIMENT
# ------------------------------------------------------------

results = []

for split_number, (train_idx, val_idx) in enumerate(cv_splits, start=1):
    # Original train/validation partitions
    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()

    y_train = y.iloc[train_idx].to_numpy()
    y_val = y.iloc[val_idx].to_numpy()

    # Derive MAR probabilities from training-fold statistics
    train_z, val_z = standardize_driver(
        X_train[MAR_DRIVER],
        X_val[MAR_DRIVER],
    )

    alpha = calibrate_intercept(
        train_z,
        beta=MAR_BETA,
        target_rate=TARGET_MISSING_RATE,
    )

    train_prob = expit(alpha + MAR_BETA * train_z)
    val_prob = expit(alpha + MAR_BETA * val_z)

    # Three independent missingness masks per split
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

        # Verify mask integrity
        assert X_train_mar[incomplete_predictors].isna().equals(train_mask)
        assert X_val_mar[incomplete_predictors].isna().equals(val_mask)
        assert X_train_mar[MAR_DRIVER].notna().all()
        assert X_val_mar[MAR_DRIVER].notna().all()

        unit_id = f"split_{split_number}_mask_{mask_number}"

        # Fit each imputer once (or M times for full MICE), then reuse for
        # all scalers. For MICE, M completed datasets are generated and
        # analysed independently; predicted probabilities are pooled by
        # averaging (Mertens et al., 2020) before AUC/F1 computation.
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
                    raise ValueError(
                        f"Non-finite imputed values in {unit_id}, imputation=mice."
                    )
            else:
                imputer = make_imputer(imputation)

                X_train_imp = imputer.fit_transform(X_train_mar)
                X_val_imp = imputer.transform(X_val_mar)

                if not (np.isfinite(X_train_imp).all() and np.isfinite(X_val_imp).all()):
                    raise ValueError(
                        f"Non-finite imputed values in {unit_id}, imputation={imputation}."
                    )

            # Three scaling conditions
            for scaling in SCALINGS:
                # Three classifiers on the (possibly multiply imputed) data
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
                                val_scores_list.append(
                                    model.predict_proba(X_val_final)[:, 1]
                                )
                                uses_probability = True
                            else:
                                val_scores_list.append(
                                    model.decision_function(X_val_final)
                                )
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

                        # Use probabilities when available; otherwise use the
                        # SVM decision function (native threshold = 0)
                        if hasattr(model, "predict_proba"):
                            val_scores = model.predict_proba(X_val_final)[:, 1]
                            threshold = 0.50
                        else:
                            val_scores = model.decision_function(X_val_final)
                            threshold = 0.0

                    val_predictions = (val_scores >= threshold).astype(int)

                    auc = roc_auc_score(y_val, val_scores)
                    f1 = f1_score(
                        y_val,
                        val_predictions,
                        zero_division=0,
                    )

                    results.append(
                        {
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
                        }
                    )

    print(f"Completed split {split_number}/{len(cv_splits)}")

# ------------------------------------------------------------
# 7. VALIDATE THE EXPERIMENT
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

factor_columns = ["imputation", "scaling", "classifier"]

assert not results_df.duplicated(subset=["unit_id"] + factor_columns).any()

condition_counts = results_df.groupby("unit_id").size()
assert (condition_counts == 27).all()

print("All evaluation units contain all 27 combinations.")
print(
    "Duplicate combinations:",
    results_df.duplicated(subset=["unit_id"] + factor_columns).sum(),
)

# ------------------------------------------------------------
# 8. SAVE THE COMBINED RESULTS
# ------------------------------------------------------------

results_df.to_csv(OUTPUT_FILE, index=False)

print(f"\nResults saved to: {OUTPUT_FILE.resolve()}")

# ------------------------------------------------------------
# 9. DESCRIPTIVE PERFORMANCE SUMMARY
# ------------------------------------------------------------

summary = (
    results_df.groupby(
        ["classifier", "imputation", "scaling"],
        observed=True,
    )
    .agg(
        mean_auc=("auc", "mean"),
        sd_auc=("auc", "std"),
        median_auc=("auc", "median"),
        mean_f1=("f1", "mean"),
        sd_f1=("f1", "std"),
        n=("auc", "size"),
    )
    .reset_index()
)

summary_path = RESULTS_DIR / "wisconsin_mar20_all_classifiers_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nDESCRIPTIVE PERFORMANCE BY CLASSIFIER, IMPUTATION, AND SCALING")
print(summary.round(4).to_string(index=False))

# ------------------------------------------------------------
# 10. CLASSIFIER-LEVEL SUMMARY
# ------------------------------------------------------------

classifier_summary = (
    results_df.groupby("classifier", observed=True)
    .agg(
        mean_auc=("auc", "mean"),
        sd_auc=("auc", "std"),
        mean_f1=("f1", "mean"),
        sd_f1=("f1", "std"),
        n=("auc", "size"),
    )
    .reset_index()
    .sort_values("mean_auc", ascending=False)
)

classifier_summary_path = RESULTS_DIR / "wisconsin_mar20_classifier_summary.csv"
classifier_summary.to_csv(classifier_summary_path, index=False)

print("\nOVERALL CLASSIFIER SUMMARY")
print(classifier_summary.round(4).to_string(index=False))

print("\nOutput files:")
print(OUTPUT_FILE.resolve())
print(summary_path.resolve())
print(classifier_summary_path.resolve())


# Load and validate the results
from pathlib import Path

# Project results
RESULTS_DIR = Path("results")
RESULTS_FILE = RESULTS_DIR / "wisconsin_mar20_all_classifiers.csv"

df = pd.read_csv(RESULTS_FILE)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isna().sum()[df.isna().sum() > 0])

print("\nUnique levels:")
for col in ["classifier", "imputation", "scaling"]:
    if col in df.columns:
        print(f"{col}: {sorted(df[col].dropna().unique())}")

print("\nROC-AUC summary:")
print(
    df["roc_auc"].describe()
    if "roc_auc" in df.columns
    else df.filter(regex="auc", axis=1).head()
)

# Fit the factorial model

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

# Adjust this if your CSV uses a different AUC column name.
AUC_COL = "auc"

required = [AUC_COL, "classifier", "imputation", "scaling"]

missing_columns = set(required) - set(df.columns)
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

analysis_df = df[required].dropna().copy()

# Treat experimental factors as categorical.
for col in ["classifier", "imputation", "scaling"]:
    analysis_df[col] = analysis_df[col].astype("category")

# Full factorial model: all main effects and interactions.
formula = f"{AUC_COL} ~ C(classifier) * C(imputation) * C(scaling)"

model = smf.ols(formula, data=analysis_df).fit()

print(model.summary())

# Type II ANOVA: exploratory tests of factor effects.
anova_results = anova_lm(model, typ=2)

print("\nType II ANOVA:")
print(anova_results)

anova_results.to_csv(RESULTS_DIR / "roc_auc_factorial_anova.csv")
