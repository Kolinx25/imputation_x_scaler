# Running the pipeline natively

This directory contains the reproducible analysis pipeline. The scripts run with a standard Python environment (no `pi` harness required).

## Required environment

Install dependencies:

```bash
pip install -r requirements.txt
```

## Pipeline stages

Run the numbered scripts in order:

```bash
python scripts/01_setup_and_explore.py
python scripts/02_run_experiments.py
python scripts/03_summarize_tables.py
python scripts/04_diagnostics_and_sensitivity.py
python scripts/05_external_validation_and_table8.py
```

- Stages 2–4 and the Table 8 portion of stage 5 are compute-intensive (repeated cross-validation + MICE).
- Each stage is independent once the previous stage has completed.

## Layout

- Numbered `01_*.py` … `05_*.py` scripts are the user-facing pipeline.
- `calibration_metrics.py` and `reporting_utils.py` are shared helper modules.
- The `legacy/` folder at the repository root preserves the original individual scripts unchanged.
