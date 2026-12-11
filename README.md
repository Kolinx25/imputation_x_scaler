# Imputation and Scaling in Classification

This project explores how filling in missing data and scaling numbers affect the performance of classification models. It compares different approaches on two example datasets and repeats the experiments with different amounts of simulated missing data.

## What the project does

The experiments use:

- **Datasets:** Wisconsin Diagnostic Breast Cancer and Pima Indians Diabetes.
- **Ways to fill in missing values:** mean, median, iterative imputation, and multiple imputation (MICE).
- **Ways to scale values:** no scaling, standard scaling, and robust scaling.
- **Models:** logistic regression, random forest, and a support vector machine (SVM).
- **Simulated missing data:** 5%, 10%, and 20% rates.

The scripts compare combinations of these choices using repeated cross-validation. In plain terms, each model is tested on data it did not train on, across multiple splits, to make the comparisons less dependent on one lucky split. The experiments use fixed random seeds to make results reproducible.

## Getting started

You need Python and pip installed. From the project folder, install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

Run an experiment with:

```bash
python scripts/run_pima_mar20_all_classifiers.py
python scripts/run_wisconsin_mar20_all_classifiers.py
```

These scripts run the experiments for their respective datasets. They may take a while because they fit many models across repeated data splits. The Pima script also accepts `--analysis-only` to skip model training and analyze existing multi-rate results:

```bash
python scripts/run_pima_mar20_all_classifiers.py --analysis-only
```

## Where things are

- `scripts/` contains the experiment, analysis, and reporting code.
- `data/raw/` contains the input datasets used by the scripts.
- `results/` contains saved result tables and generated analysis outputs.
- `METHODOLOGY.md` describes the study design, missing-data handling, model settings, and statistical analysis in more detail.

## Notes on the data

The Pima dataset uses zero as a placeholder for missing measurements in Glucose, Blood Pressure, Skin Thickness, Insulin, and BMI. The scripts treat those values as missing before analysis. The Wisconsin dataset starts without missing predictor values; the experiments create missing values in selected predictors to study how the methods perform.

For the MICE approach, the scripts create several completed versions of the training data and combine model predictions across those versions. The imputation and scaling steps are fit using training data only, then applied to held-out data, to avoid using test information during training.
