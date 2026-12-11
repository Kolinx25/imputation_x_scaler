# Pima RobustScaler Diagnostic Report

**Design:** 5-fold CV × 5 repeats = 25 splits; 3 MAR masks per split = 75 split-mask units.

## (a) Feature-level missingness breakdown

Mean missingness rates by component (across train and validation folds):

| feature | pre_existing_mean | simulated_mean | total_mean |
|---|---|---|---|
| Insulin | 0.486 | 0.197 | 0.574 |
| SkinThickness | 0.296 | 0.200 | 0.423 |
| BloodPressure | 0.046 | 0.201 | 0.238 |
| BMI | 0.014 | 0.201 | 0.213 |
| Glucose | 0.007 | 0.202 | 0.207 |
| DiabetesPedigreeFunction | 0.000 | 0.199 | 0.199 |
| Pregnancies | 0.000 | 0.199 | 0.199 |
| Age | 0.000 | 0.000 | 0.000 |

Mean total missingness rate with range:

| feature | total_mean | total_min | total_max |
|---|---|---|---|
| Insulin | 0.574 | 0.455 | 0.656 |
| SkinThickness | 0.423 | 0.344 | 0.532 |
| BloodPressure | 0.238 | 0.169 | 0.307 |
| BMI | 0.213 | 0.150 | 0.327 |
| Glucose | 0.207 | 0.137 | 0.288 |
| DiabetesPedigreeFunction | 0.199 | 0.136 | 0.261 |
| Pregnancies | 0.199 | 0.137 | 0.273 |
| Age | 0.000 | 0.000 | 0.000 |

**Features with >50% total missingness:** Insulin

## (b) RobustScaler zero-IQR audit

Frequency of zero-IQR features after imputation (training folds only). For MICE, each of the 5 imputed draws is counted separately.

| feature | mean | median | mice |
|---|---|---|---|
| Age | 0.00 | 0.00 | 0.00 |
| BMI | 0.00 | 0.00 | 0.00 |
| BloodPressure | 0.00 | 0.00 | 0.00 |
| DiabetesPedigreeFunction | 0.00 | 0.00 | 0.00 |
| Glucose | 0.00 | 0.00 | 0.00 |
| Insulin | 6.67 | 100.00 | 0.00 |
| Pregnancies | 0.00 | 0.00 | 0.00 |
| SkinThickness | 0.00 | 0.00 | 0.00 |

**Insulin under median imputation:** zero IQR in 100.0% of training partitions (because >50% of its values are missing and imputed to the same median).

## (c) RBF-SVM sensitivity reruns (ROC-AUC)

| condition | mean_auc | sd_auc | ci95_lower | ci95_upper |
|---|---|---|---|---|
| mice_robust | 0.8072 | 0.0312 | 0.7950 | 0.8191 |
| median_standard | 0.7987 | 0.0287 | 0.7874 | 0.8090 |
| mean_robust | 0.7957 | 0.0394 | 0.7801 | 0.8106 |
| median_robust_sd_fallback | 0.7951 | 0.0302 | 0.7833 | 0.8063 |
| median_robust_drop_insulin | 0.7935 | 0.0275 | 0.7828 | 0.8038 |
| median_robust | 0.7572 | 0.0484 | 0.7376 | 0.7758 |

### Paired contrasts vs. Median + RobustScaler baseline

| comparison | mean_auc_difference | ci95_lower | ci95_upper |
|---|---|---|---|
| mean_robust | 0.0385 | 0.0288 | 0.0488 |
| median_robust_drop_insulin | 0.0364 | 0.0230 | 0.0515 |
| median_robust_sd_fallback | 0.0380 | 0.0248 | 0.0518 |
| median_standard | 0.0416 | 0.0284 | 0.0558 |
| mice_robust | 0.0500 | 0.0361 | 0.0646 |

## (d) Interpretation

- Baseline Median + RobustScaler: 0.7572 (95% CI 0.7376–0.7758).

- Variant 1 (drop Insulin): 0.7935 (95% CI 0.7828–0.8038). This raises AUC substantially but the 95% CI still includes values below 0.80.

- Variant 2 (SD fallback for zero-IQR features): 0.7951 (95% CI 0.7833–0.8063). This also raises AUC, yet the lower CI remains just below 0.80.

- Reference MICE (m=5) + RobustScaler: 0.8072 (95% CI 0.7950–0.8191). Only this reference reliably returns the RBF-SVM AUC to the ~0.80 region (lower CI ≥ 0.795).

**Conclusion:** The low AUC under Median + RobustScaler appears driven by the interaction between median imputation of heavily missing features (especially Insulin) and RobustScaler's zero-IQR fallback. Both proposed fixes move AUC back toward ~0.80, but MICE-based imputation is the only condition that clearly restores performance.

## (e) Scaled-matrix range per cell (min–max of X_train / X_val)

| condition | imputation | scaling | train_min_mean | train_max_mean | train_range | val_min_mean | val_max_mean | val_range | n_cells |
|---|---|---|---|---|---|---|---|---|---|
| mean_robust | mean | robust | -32.0815 | 138.9966 | 171.0781 | -30.2795 | 128.2903 | 158.5698 | 75 |
| median_robust | median | robust | -107.0133 | 651.2800 | 758.2933 | -100.6667 | 479.3200 | 579.9867 | 75 |
| median_robust_drop_insulin | median | robust_no_insulin | -6.8298 | 14.5756 | 21.4054 | -6.0993 | 9.4756 | 15.5749 | 75 |
| median_robust_sd_fallback | median | robust_sd_fallback | -6.8298 | 14.6944 | 21.5242 | -6.0993 | 9.7687 | 15.8680 | 75 |
| median_standard | median | standard | -4.1906 | 8.4148 | 12.6054 | -3.3586 | 6.7752 | 10.1338 | 75 |
| mice_robust | mice | robust | -2.8742 | 5.0892 | 7.9634 | -2.4246 | 4.3715 | 6.7961 | 375 |

Values are averaged across all 75 split-mask units (MICE: per-draw averages pooled).  A large `train_range` indicates that after imputation + scaling, features still span a wide numeric interval, which directly affects the RBF kernel bandwidth.

## (f) Effective RBF kernel gamma per cell

`gamma_effective = 1 / (n_features * var(X_train_scaled))`, i.e. what `SVC(gamma='scale')` actually uses internally.  Larger variance in the scaled matrix → smaller gamma → wider RBF basis function.

| condition | imputation | scaling | gamma_mean | gamma_sd | gamma_min | gamma_max | n_cells |
|---|---|---|---|---|---|---|---|
| mean_robust | mean | robust | 0.020552 | 0.012920 | 0.000006 | 0.045461 | 75 |
| median_robust | median | robust | 0.000167 | 0.000026 | 0.000129 | 0.000264 | 75 |
| median_robust_drop_insulin | median | robust_no_insulin | 0.088654 | 0.017885 | 0.044744 | 0.129399 | 75 |
| median_robust_sd_fallback | median | robust_sd_fallback | 0.081177 | 0.015155 | 0.042827 | 0.114572 | 75 |
| median_standard | median | standard | 0.125000 | 0.000000 | 0.125000 | 0.125000 | 75 |
| mice_robust | mice | robust | 0.215086 | 0.005230 | 0.200670 | 0.232846 | 375 |

- **mean+Robust:** γ̄ = 0.020552 (SD = 0.012920)

- **median+Robust:** γ̄ = 0.000167 (SD = 0.000026)

- **mice+Robust:** γ̄ = 0.215086 (SD = 0.005230)
