"""Stage 3: aggregate results and export summary tables.

Produces the multi-rate MAR summary (Table 7), the PR-AUC/calibration summary
(Table 8), the imputation-accuracy summary, calibration summaries, and the
formatted supplementary F1/PR-AUC tables.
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
    print(f"[03_summarize_tables] Running {name} ...")
    subprocess.run([sys.executable, str(path)], cwd=PROJECT_ROOT, env=_env(), check=True)


def main() -> None:
    run_legacy("finish_remaining_tables.py")
    run_legacy("update_calibration_summaries.py")
    run_legacy("export_supplementary_f1_tables.py")
    run_legacy("export_supplementary_pr_auc_tables.py")
    run_legacy("update_pr_auc_supplementary.py")
    print("\nStage 3 complete.")


if __name__ == "__main__":
    main()
