"""Exploratory dataset summary for Pima Indians Diabetes and WBCD.

Addresses Reviewer 3 (Comment 4) and Reviewer 2 (Item 1a):
  - Feature-level distributional summaries (median, IQR, Q1/Q3, min–max,
    mean ± SD, skewness).
  - Pre-existing missingness counts and percentages.
  - Cross-feature scale comparisons and right-skewness highlights.

Outputs:
    results/exploratory_summary/pima_feature_summary.csv
    results/exploratory_summary/wbcd_feature_summary.csv
    results/exploratory_summary/dataset_comparison.md   (markdown highlight)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew as sp_skew

# ------------------------------------------------------------------ config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "results" / "exploratory_summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pima-specific
PIMA_FILE = PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv"
PIMA_ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# WBCD-specific
WBCD_FILE = PROJECT_ROOT / "data" / "raw" / "wdbc.data"

WBCD_COL_NAMES = [
    "ID", "Diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst",
]

# Rounding for display
DP = 4


# -------------------------------------------------------------- helpers
def compute_feature_summary(df: pd.DataFrame, feature_cols: list[str], label: str) -> pd.DataFrame:
    """Return one-row-per-feature summary table with all requested stats."""
    rows = []
    for col in feature_cols:
        series = df[col].dropna()
        n_total = len(df[col])
        n_missing = int(df[col].isna().sum())
        pct_missing = 100.0 * n_missing / n_total if n_total > 0 else 0.0

        if len(series) < 2:
            rows.append({
                "Dataset": label,
                "Feature": col,
                "N": n_total,
                "n_missing": n_missing,
                "pct_missing": round(pct_missing, 2),
                "Mean": np.nan,
                "SD": np.nan,
                "Median": np.nan,
                "Q1": np.nan,
                "Q3": np.nan,
                "IQR": np.nan,
                "Min": np.nan,
                "Max": np.nan,
                "Skewness": np.nan,
            })
            continue

        vals = series.to_numpy(dtype=float)
        rows.append({
            "Dataset": label,
            "Feature": col,
            "N": n_total,
            "n_missing": n_missing,
            "pct_missing": round(pct_missing, 2),
            "Mean": round(float(np.mean(vals)), DP),
            "SD": round(float(np.std(vals, ddof=1)), DP),
            "Median": round(float(np.median(vals)), DP),
            "Q1": round(float(np.percentile(vals, 25)), DP),
            "Q3": round(float(np.percentile(vals, 75)), DP),
            "IQR": round(float(np.percentile(vals, 75)) - float(np.percentile(vals, 25)), DP),
            "Min": round(float(np.min(vals)), DP),
            "Max": round(float(np.max(vals)), DP),
            "Skewness": round(float(sp_skew(vals, bias=False)), DP),
        })

    return pd.DataFrame(rows)


def load_pima(path: Path):
    """Load Pima and recode biologically implausible zeros to NaN."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        key = c.lower().replace("_", "").replace(" ", "")
        mapping = {
            "pregnancies": "Pregnancies", "glucose": "Glucose",
            "bloodpressure": "BloodPressure", "skinthickness": "SkinThickness",
            "insulin": "Insulin", "bmi": "BMI",
            "diabetespedigreefunction": "DiabetesPedigreeFunction",
            "age": "Age", "outcome": "Outcome", "class": "Outcome",
        }
        if key in mapping:
            rename[c] = mapping[key]
    df = df.rename(columns=rename)
    expected = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
    ]
    df = df[expected].copy()
    for c in expected:
        df[c] = pd.to_numeric(df[c], errors="raise")
    for c in PIMA_ZERO_AS_MISSING:
        df.loc[df[c] == 0, c] = np.nan
    return df


def load_wbcd(path: Path):
    """Load WDBC and assign column names."""
    df = pd.read_csv(path, header=None)
    df.columns = WBCD_COL_NAMES
    # Encode Diagnosis as 0/1: B=benign=0, M=malignant=1
    df["Diagnosis"] = df["Diagnosis"].map({"B": 0, "M": 1})
    return df


# ================================================================ MAIN
if __name__ == "__main__":

    # -------------------------- PIMA --------------------------------
    print("=" * 72)
    print("PIMA INDIANS DIABETES — Feature Summary")
    print("=" * 72)
    pima = load_pima(PIMA_FILE)
    pima_features = [c for c in pima.columns if c != "Outcome"]
    pima_summary = compute_feature_summary(pima, pima_features, label="Pima")
    pima_out = OUT_DIR / "pima_feature_summary.csv"
    pima_summary.to_csv(pima_out, index=False)
    print(f"Saved: {pima_out}")
    print(pima_summary.to_string(index=False))

    # Outcome prevalence
    n_pima = len(pima)
    n_pos_pima = int(pima["Outcome"].sum())
    print(f"\n  Rows: {n_pima}  |  Outcome=1 (diabetes): {n_pos_pima} ({100*n_pos_pima/n_pima:.1f}%)")

    # -------------------------- WBCD --------------------------------
    print("\n" + "=" * 72)
    print("WISCONSIN DIAGNOSTIC BREAST CANCER (WBCD) — Feature Summary")
    print("=" * 72)
    wbcd = load_wbcd(WBCD_FILE)
    wbcd_features = [c for c in wbcd.columns if c not in ("ID", "Diagnosis")]
    wbcd_summary = compute_feature_summary(wbcd, wbcd_features, label="WBCD")
    wbcd_out = OUT_DIR / "wbcd_feature_summary.csv"
    wbcd_summary.to_csv(wbcd_out, index=False)
    print(f"Saved: {wbcd_out}")
    print(wbcd_summary.to_string(index=False))

    # Outcome prevalence
    n_wbcd = len(wbcd)
    n_pos_wbcd = int(wbcd["Diagnosis"].sum())
    print(f"\n  Rows: {n_wbcd}  |  Diagnosis=M (malignant): {n_pos_wbcd} ({100*n_pos_wbcd/n_wbcd:.1f}%)")
    print(f"  Missing values in WBCD features: {wbcd[wbcd_features].isna().sum().sum()}")

    # -------------------- MARKDOWN HIGHLIGHTS ------------------------
    md_lines = [
        "# Exploratory Dataset Summary — Key Findings\n",
        "## 1. Pima Indians Diabetes\n",
        f"- **Rows:** {n_pima}  |  **Predictors:** {len(pima_features)}  |  "
        f"**Outcome prevalence (diabetes):** {100*n_pos_pima/n_pima:.1f}%\n",
        "### 1.1 Pre-existing missingness (zero-recoded to NaN)\n",
    ]
    # Sort by missing % descending for the markdown summary
    pima_miss = pima_summary[pima_summary["pct_missing"] > 0].sort_values(
        "pct_missing", ascending=False
    )
    for _, r in pima_miss.iterrows():
        md_lines.append(
            f"- **{r['Feature']}:** {r['n_missing']} missing "
            f"({r['pct_missing']:.1f}%)"
        )

    md_lines += [
        "\n### 1.2 Scale disparities (observed ranges)\n",
        "- Largest range: **Insulin** (scale of hundreds)\n",
        "- Smallest range: **DiabetesPedigreeFunction** (near 0–2.5)\n",
        "- Right-skewed features (skewness > 1.5): ",
    ]
    skewed = pima_summary[pima_summary["Skewness"] > 1.5]["Feature"].tolist()
    md_lines.append(", ".join(f"**{f}** ({pima_summary.loc[pima_summary['Feature']==f, 'Skewness'].iloc[0]:.2f})" for f in skewed))
    md_lines.append(")\n")

    # Show min-max for extreme-scale features
    for feat in ["Insulin", "DiabetesPedigreeFunction", "Age"]:
        row = pima_summary[pima_summary["Feature"] == feat].iloc[0]
        md_lines.append(
            f"  - {feat}: [{row['Min']}, {row['Max']}]  "
            f"mean={row['Mean']}  median={row['Median']}  "
            f"skew={row['Skewness']}"
        )

    md_lines += [
        "\n## 2. Wisconsin Diagnostic Breast Cancer (WBCD)\n",
        f"- **Rows:** {n_wbcd}  |  **Predictors:** {len(wbcd_features)}  |  "
        f"**Outcome prevalence (malignant):** {100*n_pos_wbcd/n_wbcd:.1f}%\n",
        "- **Pre-existing missingness:** None (all 30 features fully observed)\n",
        "\n### 2.1 Scale disparities across nuclear features\n",
    ]
    # Find widest and narrowest range features
    wbcd_summary["_range"] = wbcd_summary["Max"] - wbcd_summary["Min"]
    widest = wbcd_summary.nlargest(5, "_range")
    narrowest = wbcd_summary.nsmallest(5, "_range")
    most_skewed = wbcd_summary.nlargest(5, "Skewness")

    md_lines.append("**Five widest-range features:**\n")
    for _, r in widest.iterrows():
        md_lines.append(
            f"- {r['Feature']}: [{r['Min']}, {r['Max']}]  (range ≈ {r['_range']:.1f})"
        )
    md_lines.append("\n**Five narrowest-range features:**\n")
    for _, r in narrowest.iterrows():
        md_lines.append(
            f"- {r['Feature']}: [{r['Min']}, {r['Max']}]  (range ≈ {r['_range']:.4f})"
        )
    md_lines.append("\n**Five most right-skewed features:**\n")
    for _, r in most_skewed.iterrows():
        md_lines.append(
            f"- {r['Feature']}: skewness = {r['Skewness']:.2f}  "
            f"(mean={r['Mean']}, median={r['Median']})"
        )

    md_lines += [
        "\n## 3. Implications for analysis\n",
        "- Pima's **Insulin** (~49% missing) and **SkinThickness** (~30% missing) "
        "have substantial pre-existing missingness that compounds with simulated MAR.\n",
        "- Large cross-feature scale differences in both datasets motivate the use of "
        "**standardisation/normalisation** before distance- or gradient-based classifiers "
        "(SVM, logistic regression).\n",
        "- Right-skewed distributions (especially Pima's Insulin and DiabetesPedigreeFunction, "
        "and WBCD's area/perimeter features) may benefit from **robust scaling** or transformations.\n",
    ]

    md_path = OUT_DIR / "dataset_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nMarkdown summary saved: {md_path}")
    print("\nAll outputs saved under:", OUT_DIR.resolve())
