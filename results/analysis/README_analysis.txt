ROC-AUC analysis completed.
Input: /workspaces/imputation_x_scaler/results/wisconsin_mar20_all_classifiers.csv
Rows: 2025
Units: 75
Splits: 25

Interpretation cautions:
- Joint factorial tests use a restricted wild cluster bootstrap (Rademacher
  weights at the split level, B=9999, seed=20261021).
- Paired contrasts use the Nadeau & Bengio (2003) corrected resampled t-test
  (rho = n_test/n_train = 0.25 for 5-fold CV; df = 24).
- There are only 25 split clusters, and CV training sets overlap across splits;
  corrected p-values are still best treated as supportive, not definitive.
- Repeat mapping assumes splits were stored as five consecutive folds per repeat.
- Mask-seed analyses are descriptive robustness checks, not independent validation.