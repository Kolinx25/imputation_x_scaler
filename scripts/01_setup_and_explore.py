"""Stage 1: dataset setup and exploratory summaries.

Runs the legacy exploratory script that produces distributional summaries
for both datasets under results/exploratory_summary/.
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
    """Return an environment with scripts and scripts/_legacy on PYTHONPATH.

    This lets legacy scripts import shared modules (calibration_metrics,
    reporting_utils) and each other (e.g. finish_remaining_tables importing
    run_iterative_single_mar20_append) after they are moved into _legacy/.
    """
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    prefixes = [str(SCRIPT_DIR), str(LEGACY)]
    env["PYTHONPATH"] = f"{os.pathsep.join(prefixes)}{os.pathsep}{existing}" if existing else os.pathsep.join(prefixes)
    return env


def run_legacy(name: str) -> None:
    path = LEGACY / name
    if not path.exists():
        raise FileNotFoundError(f"Legacy script not found: {path}")
    print(f"[01_setup_and_explore] Running {name} ...")
    subprocess.run([sys.executable, str(path)], cwd=PROJECT_ROOT, env=_env(), check=True)


def main() -> None:
    run_legacy("exploratory_dataset_summary.py")
    print("\nStage 1 complete.")


if __name__ == "__main__":
    main()
