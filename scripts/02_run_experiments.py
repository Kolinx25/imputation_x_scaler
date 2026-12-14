"""Stage 2: main factorial experiments at 20% MAR.

Runs the legacy WBCD and Pima 20%-MAR experiment scripts, appends the
iterative_single condition, and computes imputation accuracy on the same
simulated masks.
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
    print(f"[02_run_experiments] Running {name} ...")
    subprocess.run([sys.executable, str(path)], cwd=PROJECT_ROOT, env=_env(), check=True)


def main() -> None:
    run_legacy("run_wisconsin_mar20_all_classifiers.py")
    run_legacy("run_pima_mar20_all_classifiers.py")
    run_legacy("run_iterative_single_mar20_append.py")
    run_legacy("compute_imputation_accuracy.py")
    print("\nStage 2 complete.")


if __name__ == "__main__":
    main()
