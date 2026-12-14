"""Re-run the WBCD and Pima analyses on the final_4imputation 4-imputation CSVs
and save the outputs under results/final_4imputation/item1_20pct/analysis_wbcd/ and
results/final_4imputation/item1_20pct/analysis_pima/."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"

# Legacy paths the analysis scripts read from.
LEGACY_WBCD = RESULTS / "wisconsin_mar20_all_classifiers.csv"
LEGACY_PIMA = RESULTS / "pima_mar20_all_classifiers.csv"

# Final 4-imputation combined files.
F4_WBCD = RESULTS / "final_4imputation" / "item1_20pct" / "wisconsin_mar20_4imputation_all_classifiers.csv"
F4_PIMA = RESULTS / "final_4imputation" / "item1_20pct" / "pima_mar20_4imputation_all_classifiers.csv"

# Output destinations.
OUT_WBCD = RESULTS / "final_4imputation" / "item1_20pct" / "analysis_wbcd"
OUT_PIMA = RESULTS / "final_4imputation" / "item1_20pct" / "analysis_pima"


def backup(path: Path) -> Path:
    bkp = path.with_suffix(path.suffix + ".bkp")
    shutil.copy2(path, bkp)
    return bkp


def restore(bkp: Path, target: Path) -> None:
    shutil.move(bkp, target)


def copytree_safe(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def run(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    if not F4_WBCD.exists() or not F4_PIMA.exists():
        raise FileNotFoundError("Missing final_4imputation 4-imputation CSVs.")

    # Backup legacy files.
    bkp_wbcd = backup(LEGACY_WBCD)
    bkp_pima = backup(LEGACY_PIMA)

    try:
        # Replace legacy files with final 4-imputation versions.
        shutil.copy2(F4_WBCD, LEGACY_WBCD)
        shutil.copy2(F4_PIMA, LEGACY_PIMA)

        # WBCD analysis.
        run([sys.executable, str(PROJECT_ROOT / "scripts" / "wisconsin_auc_complete_analysis.py")])
        copytree_safe(RESULTS / "analysis", OUT_WBCD)

        # Pima analysis.
        run([sys.executable, str(PROJECT_ROOT / "scripts" / "pima_auc_external_validation.py"), "--analysis-only"])
        copytree_safe(RESULTS / "pima_analysis", OUT_PIMA)

    finally:
        # Always restore legacy files.
        restore(bkp_wbcd, LEGACY_WBCD)
        restore(bkp_pima, LEGACY_PIMA)

    print("\nFinal 4imputation analyses updated.")


if __name__ == "__main__":
    main()
