"""Stage 5: external validation analyses and Table 8 PR-AUC/calibration.

This stage:
  1. Re-runs the WBCD and Pima analyses on the final 4-imputation CSVs and
     saves the outputs under results/final_4imputation/item1_20pct/.
  2. Runs the detailed Table 8 PR-AUC + calibration analysis.

The legacy analysis scripts read from the top-level legacy result files
(results/wisconsin_mar20_all_classifiers.csv and results/pima_mar20_all_classifiers.csv),
so those files are temporarily replaced by the final 4-imputation versions and
restored afterwards.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
LEGACY = PROJECT_ROOT / "legacy"
RESULTS = PROJECT_ROOT / "results"

LEGACY_WBCD = RESULTS / "wisconsin_mar20_all_classifiers.csv"
LEGACY_PIMA = RESULTS / "pima_mar20_all_classifiers.csv"
F4_WBCD = RESULTS / "final_4imputation" / "item1_20pct" / "wisconsin_mar20_4imputation_all_classifiers.csv"
F4_PIMA = RESULTS / "final_4imputation" / "item1_20pct" / "pima_mar20_4imputation_all_classifiers.csv"
OUT_WBCD = RESULTS / "final_4imputation" / "item1_20pct" / "analysis_wbcd"
OUT_PIMA = RESULTS / "final_4imputation" / "item1_20pct" / "analysis_pima"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    prefixes = [str(SCRIPT_DIR), str(LEGACY)]
    env["PYTHONPATH"] = f"{os.pathsep.join(prefixes)}{os.pathsep}{existing}" if existing else os.pathsep.join(prefixes)
    return env


def _backup(path: Path) -> Path:
    bkp = path.with_suffix(path.suffix + ".bkp")
    shutil.copy2(path, bkp)
    return bkp


def _restore(bkp: Path, target: Path) -> None:
    shutil.move(bkp, target)


def _copytree_safe(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def run_legacy(name: str, *, args: list[str] | None = None) -> None:
    path = LEGACY / name
    if not path.exists():
        raise FileNotFoundError(f"Legacy script not found: {path}")
    cmd = [sys.executable, str(path), *(args or [])]
    print(f"[05_external_validation_and_table8] Running {name} ...")
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=_env(), check=True)


def _run_final_4imputation_analyses() -> None:
    if not F4_WBCD.exists() or not F4_PIMA.exists():
        raise FileNotFoundError(
            "Missing final 4-imputation CSVs. Run stage 2 first."
        )

    bkp_wbcd = _backup(LEGACY_WBCD)
    bkp_pima = _backup(LEGACY_PIMA)

    try:
        shutil.copy2(F4_WBCD, LEGACY_WBCD)
        shutil.copy2(F4_PIMA, LEGACY_PIMA)

        run_legacy("wisconsin_auc_complete_analysis.py")
        _copytree_safe(RESULTS / "analysis", OUT_WBCD)

        run_legacy("pima_auc_external_validation.py", args=["--analysis-only"])
        _copytree_safe(RESULTS / "pima_analysis", OUT_PIMA)
    finally:
        _restore(bkp_wbcd, LEGACY_WBCD)
        _restore(bkp_pima, LEGACY_PIMA)


def main() -> None:
    _run_final_4imputation_analyses()
    run_legacy("run_table8_pr_auc_calibration.py")
    print("\nStage 5 complete.")


if __name__ == "__main__":
    main()
