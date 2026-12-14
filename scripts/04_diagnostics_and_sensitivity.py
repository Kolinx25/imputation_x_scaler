"""Stage 4: Pima diagnostic checks and SVM tuning sensitivity.

Runs the legacy Pima RobustScaler/RBF-SVM diagnostic and the inner-CV
RBF-SVM hyperparameter sensitivity analysis.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
LEGACY = PROJECT_ROOT / "legacy"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    prefixes = [str(SCRIPT_DIR), str(LEGACY)]
    env["PYTHONPATH"] = f"{os.pathsep.join(prefixes)}{os.pathsep}{existing}" if existing else os.pathsep.join(prefixes)
    return env


def run_legacy(name: str) -> None:
    path = LEGACY / name
    if not path.exists():
        raise FileNotFoundError(f"Legacy script not found: {path}")
    print(f"[04_diagnostics_and_sensitivity] Running {name} ...")
    subprocess.run([sys.executable, str(path)], cwd=PROJECT_ROOT, env=_env(), check=True)


def main() -> None:
    run_legacy("pima_robust_scaler_diagnostic.py")
    run_legacy("svm_inner_cv_tuning_sensitivity.py")
    print("\nStage 4 complete.")


if __name__ == "__main__":
    main()
