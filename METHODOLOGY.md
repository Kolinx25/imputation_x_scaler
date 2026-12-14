# Methodology summary

This document reconstructs the study methodology from the scripts in `scripts/` and the raw data in `data/raw/`. It is intended to help clarify what was actually implemented before revising the manuscript.

## 1. Datasets

| Dataset | Source file | N | Predictors | Outcome | Missingness |
|---------|-------------|---|------------|---------|-------------|
| Wisconsin Diagnostic Breast Cancer (WDBC) | `wdbc.data` | 569 | 30 real-valued nuclear features | Diagnosis (M=1, B=0) | Complete; missingness is simulated |
| Pima Indians Diabetes | `pima-indians-diabetes.csv` | 767 | 8 clinical features | Diabetes onset (0/1) | Zero-coded values in Glucose, BloodPressure, SkinThickness, Insulin and BMI treated as missing; additional MAR missingness is simulated |

### Dataset provenance

- **Wisconsin Diagnostic Breast Cancer (WDBC):** UCI Machine Learning Repository, dataset ID 17, DOI [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). The original dataset was donated on November 1, 1995; the underlying data were collected in 1993. It is also available through scikit-learn and Kaggle distributions.
- **Pima Indians Diabetes:** Active canonical mirrors include Kaggle's Pima Indians Diabetes Database, OpenML dataset 37 (`diabetes`), and OpenML dataset 43582. The legacy UCI page is [Pima Indians Diabetes](https://archive.ics.uci.edu/ml/datasets/pima+indians+diabetes), which is archived/inactive.
- **Download dates:** Not recorded.

> Note: `data/raw/pima-indians-diabetes.csv` contains 768 lines total (1 header row + 767 observations; the first record of the standard 768-row UCI Pima release is absent). All Pima scripts analyze N = 767 observations.

### Pima zero-coding policy
Zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI` are recoded to `NaN` before analysis. Zero is retained for `Pregnancies`, `DiabetesPedigreeFunction` and `Age`. This is stated explicitly in the code because the raw CSV uses zeros as placeholders for missing physiological measurements.

## 2. Experimental design

The final 20%-MAR analysis uses a fully crossed factorial design:

- **Imputation**: mean (single), median (single), deterministic iterative single imputation (`iterative_single`), and MICE with probability pooling (`mice`; M=5)
- **Scaling**: none, StandardScaler, RobustScaler
- **Classifier**: logistic regression, random forest, RBF-SVM

This yields **4 × 3 × 3 = 36 conditions** per evaluation unit.

Cross-validation:
- `RepeatedStratifiedKFold(n_splits=5, n_repeats=5)` → 25 CV splits
- For each split, **3 matched MAR masks** are generated (`MASK_SEEDS = [3001, 3002, 3003]`)
- One split + one mask = one **evaluation unit**
- Total units: 25 splits × 3 masks = **75 units**
- Total evaluations: 75 units × 36 conditions = **2,700 per dataset**

The same unit structure is used for both Wisconsin and Pima.

## 3. Missingness mechanism (MAR)

### Driver variable
- **Wisconsin**: `radius_mean` is fully observed and drives missingness in 10 other predictors.
- **Pima**: `Age` is fully observed and drives missingness in the other 7 predictors.

### Probability model
For each split, the driver is standardized using training-fold statistics. Missingness probabilities are obtained from a logistic model:

```
p = expit(alpha + beta * z_driver)
```

where `beta = 0.8` and `alpha` is calibrated by Brent’s method so that the **training-fold missingness rate equals 20%** (`TARGET_MISSING_RATE = 0.20`).

### Mask generation
- A separate Bernoulli mask is drawn for each of the eligible target predictors using the same per-observation probability.
- The mask is applied to both training and validation folds within the split.
- The driver variable itself is never masked.
- In Wisconsin, the **same 10 predictors** are used as incomplete targets across all splits (selected once via `np.random.default_rng(SEED_MISSING)`).
- In Pima, **all predictors except Age** are eligible for simulated MAR; the code currently masks all eligible predictors, so the simulated missingness is spread across all non-driver features.

### Important data-flow detail
For Pima, the **existing zero-coded missing values** and the **simulated MAR missing values** are both present in `X_train_mar` and `X_val_mar` before imputation. Both are imputed using statistics from the training fold only.

## 4. Imputation methods

Four imputation strategies are compared.

### 4.1 Mean imputation
```python
SimpleImputer(strategy="mean")
```
Each feature’s missing values are replaced by the training-fold mean of that feature.

### 4.2 Median imputation
```python
SimpleImputer(strategy="median")
```
Each feature’s missing values are replaced by the training-fold median of that feature.

### 4.3 Full multiple imputation by chained equations (MICE) with probability pooling (labeled `mice` in code)
```python
# M = 5 imputed datasets per train/validation fold
IterativeImputer(
    random_state=SEED_IMPUTE + m,   # m = 0, ..., M-1
    max_iter=40,
    tol=1e-3,
    initial_strategy="median",   # in Pima scripts
    skip_complete=False,         # in Pima scripts
    sample_posterior=True,       # stochastic draws from the posterior predictive
)
```

This is full MICE, implemented with scikit-learn’s experimental `IterativeImputer`. Key facts:

- **Default estimator**: Bayesian ridge regression.
- **`sample_posterior=True`**: each of the `M=5` imputers draws a stochastic completion from the posterior predictive distribution, yielding genuine multiple imputations.
- The imputation model is fit on the training fold only; each imputer is then applied to the validation fold to generate `M` completed validation sets.
- For each scaling × classifier combination, `M` separate classifiers are trained (one per completed dataset) and their predicted probabilities are averaged. This **probability pooling** follows the recommendation of Mertens et al. (2020) for combining classifiers with multiply imputed data.
- Final predictions and performance metrics (ROC-AUC, F1) are computed from the pooled probabilities, not from a single imputation or from Rubin-style pooling of coefficients.

Therefore, the `mice` condition is now genuine **multiple imputation by chained equations with probability pooling**.

### 4.4 Deterministic iterative single imputation
The `iterative_single` condition uses one scikit-learn `IterativeImputer` completion per train–validation split:

```python
IterativeImputer(
    random_state=SEED_IMPUTE,
    max_iter=40,
    tol=1e-3,
    sample_posterior=False,
    initial_strategy="median",
)
```

For Pima, `skip_complete=False` is also set. The default Bayesian ridge estimator iteratively predicts missing feature values; with `sample_posterior=False`, this is a single deterministic completion, not multiple imputation. The imputer is fit on the training fold and applied to the validation fold, then evaluated with the same scaling and classifier conditions as the other methods.

### Imputation leakage control
Each imputer is fit on the training fold only and applied to the validation fold:

```python
X_train_imp = imputer.fit_transform(X_train_mar)
X_val_imp = imputer.transform(X_val_mar)
```

This applies to mean, median and MICE imputation.

## 5. Scaling methods

Scaling is applied **after** imputation, again fitted on the training fold only:

- **none**: no transformation
- **standard**: `StandardScaler` (zero mean, unit variance)
- **robust**: `RobustScaler` (median subtracted, divided by IQR)

## 6. Classifiers

| Classifier | Implementation | Key hyperparameters |
|------------|----------------|---------------------|
| Logistic regression | `LogisticRegression(solver="liblinear", max_iter=10000)` | default `C=1.0`, `random_state=SEED_MODEL` |
| Random forest | `RandomForestClassifier(n_estimators=100, n_jobs=1)` | `random_state=SEED_MODEL` |
| RBF-SVM | `SVC(kernel="rbf", C=1.0, gamma="scale")` | `random_state=SEED_MODEL` |

All classifiers use a shared `SEED_MODEL` for reproducibility.

### Prediction and thresholding
- Models with `predict_proba` use probability scores and a 0.50 threshold.
- SVM uses `decision_function` scores and a 0.0 threshold.
- ROC-AUC is computed from the continuous scores; F1 is computed from the thresholded predictions.

## 7. Outcome measures

- **Discrimination**: ROC-AUC and PR-AUC (average precision), computed from continuous validation scores for all classifiers.
- **Thresholded classification**: F1 score, using a 0.50 threshold for probability outputs and a 0.0 threshold for RBF-SVM decision scores.
- **Calibration**: Brier score, log loss, calibration slope, calibration intercept, and fixed-slope calibration intercept for probability-producing classifiers (logistic regression and random forest). Calibration metrics are not calculated for RBF-SVM, which supplies decision scores rather than probabilities.

The factorial analysis is performed on ROC-AUC. PR-AUC and calibration metrics are reported in supplementary summaries and the Table 8 analysis.

## 8. Statistical analysis

### Factorial model
A three-way ANOVA-style OLS model is fit:

```
auc ~ C(classifier, Sum) * C(imputation, Sum) * C(scaling, Sum)
```

- Sum contrasts are used.
- Standard errors are **cluster-robust by CV split**.
- Joint Wald tests are reported for main effects and interactions.

### Paired contrasts
Within each split-mask unit, AUC is averaged over the irrelevant factors, and pairwise contrasts are computed (e.g., standard vs. none scaling). Split-level bootstrap confidence intervals (2.5th and 97.5th percentiles) are reported. These are described in the scripts as **exploratory**, not definitive, because the 25 CV splits overlap.

### Robustness checks
- Results are summarized by CV repeat (5 repeats) and by mask seed (3 seeds).
- Key contrasts are tracked across repeats and mask seeds.

## 9. Sensitivity analyses

1. **Pima excluding Insulin** (`pima_excluding_insulin.py`): Re-runs the full Pima experiment after dropping `Insulin`, to test whether findings are driven by the heavily zero-coded Insulin variable.
2. **Artefact diagnostics** (`pima_artefact_diagnostics.py`): Examines Insulin IQR after mean vs. median imputation and the resulting RobustScaler scale factors.
3. **Original vs. no-Insulin comparison** (`pima_compare_original_vs_no_insulin.py`): Compares condition means and Wald tests between the full Pima analysis and the no-Insulin analysis.
4. **Multi-rate MAR summaries (Table 7)**: Summarize ROC-AUC by dataset, MAR rate, classifier, imputation, and scaling using the corresponding repeated-CV results.
5. **PR-AUC supplementary tables (Tables S1–S2)**: Report condition-level PR-AUC summaries for Wisconsin and Pima, including full and compact formats.
6. **PR-AUC and calibration at 20% MAR (Table 8)**: Evaluate all four imputation methods across the 75 split-mask units, three scalings, and three classifiers. Calibration summaries include only probability-producing classifiers.
7. **Pima imputation diagnostics**: For `iterative_single` at 20% MAR, imputation error (RMSE, MAE, and NRMSE) is calculated on artificially masked validation values; pre-existing zero-coded missing values are excluded from evaluation. NRMSE is normalized by the feature's training-fold standard deviation. RobustScaler diagnostics record the frequency of zero-IQR features across training-fold imputations.

## 10. Seeds and reproducibility

All random elements are controlled by a master seed:

```python
MASTER_SEED = 2026
SEED_SPLIT    = MASTER_SEED + 0   # not used in final Pima/Wisconsin scripts
SEED_MISSING  = MASTER_SEED + 1
SEED_CV       = MASTER_SEED + 2
SEED_IMPUTE   = MASTER_SEED + 3
SEED_MODEL    = MASTER_SEED + 4
```

- `SEED_CV` controls `RepeatedStratifiedKFold`.
- `SEED_MISSING` controls the selection of incomplete predictors in Wisconsin and is reused as a RNG seed in mask generation.
- `SEED_IMPUTE` controls `IterativeImputer`.
- `SEED_MODEL` controls classifier randomness.

## 11. Key methodological point for the manuscript

The condition labeled `mice` in the scripts is now **full multiple imputation by chained equations (MICE) with probability pooling**, as recommended by Mertens et al. (2020) for classification with multiply imputed data. The manuscript should:

1. Describe the condition as “multiple imputation by chained equations (MICE) with probability pooling of predicted probabilities” (or equivalent).
2. State that `M=5` imputed datasets are generated per train–validation split using `IterativeImputer(sample_posterior=True)` with Bayesian ridge regression as the conditional model.
3. Clarify that predictions are combined by averaging the predicted probabilities from the `M` separately trained classifiers (probability pooling), not by applying Rubin’s rules to model coefficients.
4. Retain mean and median imputation as single-imputation comparison conditions.
