# Exploratory Dataset Summary — Key Findings

## 1. Pima Indians Diabetes

- **Rows:** 767  |  **Predictors:** 8  |  **Outcome prevalence (diabetes):** 34.8%

### 1.1 Pre-existing missingness (zero-recoded to NaN)

- **Insulin:** 373 missing (48.6%)
- **SkinThickness:** 227 missing (29.6%)
- **BloodPressure:** 35 missing (4.6%)
- **BMI:** 11 missing (1.4%)
- **Glucose:** 5 missing (0.7%)

### 1.2 Scale disparities (observed ranges)

- Largest range: **Insulin** (scale of hundreds)

- Smallest range: **DiabetesPedigreeFunction** (near 0–2.5)

- Right-skewed features (skewness > 1.5): 
**Insulin** (2.17), **DiabetesPedigreeFunction** (1.92)
)

  - Insulin: [14.0, 846.0]  mean=155.5482  median=125.0  skew=2.1665
  - DiabetesPedigreeFunction: [0.078, 2.42]  mean=0.4717  median=0.371  skew=1.9212
  - Age: [21.0, 81.0]  mean=33.219  median=29.0  skew=1.1352

## 2. Wisconsin Diagnostic Breast Cancer (WBCD)

- **Rows:** 569  |  **Predictors:** 30  |  **Outcome prevalence (malignant):** 37.3%

- **Pre-existing missingness:** None (all 30 features fully observed)


### 2.1 Scale disparities across nuclear features

**Five widest-range features:**

- area_worst: [185.2, 4254.0]  (range ≈ 4068.8)
- area_mean: [143.5, 2501.0]  (range ≈ 2357.5)
- area_se: [6.802, 542.2]  (range ≈ 535.4)
- perimeter_worst: [50.41, 251.2]  (range ≈ 200.8)
- perimeter_mean: [43.79, 188.5]  (range ≈ 144.7)

**Five narrowest-range features:**

- fractal_dimension_se: [0.0009, 0.0298]  (range ≈ 0.0289)
- smoothness_se: [0.0017, 0.0311]  (range ≈ 0.0294)
- fractal_dimension_mean: [0.05, 0.0974]  (range ≈ 0.0474)
- concave_points_se: [0.0, 0.0528]  (range ≈ 0.0528)
- symmetry_se: [0.0079, 0.079]  (range ≈ 0.0711)

**Five most right-skewed features:**

- area_se: skewness = 5.45  (mean=40.3371, median=24.53)
- concavity_se: skewness = 5.11  (mean=0.0319, median=0.0259)
- fractal_dimension_se: skewness = 3.92  (mean=0.0038, median=0.0032)
- perimeter_se: skewness = 3.44  (mean=2.8661, median=2.287)
- radius_se: skewness = 3.09  (mean=0.4052, median=0.3242)

## 3. Implications for analysis

- Pima's **Insulin** (~49% missing) and **SkinThickness** (~30% missing) have substantial pre-existing missingness that compounds with simulated MAR.

- Large cross-feature scale differences in both datasets motivate the use of **standardisation/normalisation** before distance- or gradient-based classifiers (SVM, logistic regression).

- Right-skewed distributions (especially Pima's Insulin and DiabetesPedigreeFunction, and WBCD's area/perimeter features) may benefit from **robust scaling** or transformations.
