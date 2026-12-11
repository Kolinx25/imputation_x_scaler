"""Shared classification metric computation for the imputation × scaling experiment.

Provides a single entry point ``compute_classification_metrics`` that returns
ROC-AUC, threshold-free PR-AUC, and — for probability-emitting classifiers —
Brier score, log-loss, calibration slope and intercept.  This module is used by
both ``run_wisconsin_mar20_all_classifiers.py`` and
``run_pima_mar20_all_classifiers.py`` so that metric logic stays in one place.

Calibration slope / intercept follow the standard approach:
    Fit  P(Y=1) = sigmoid(β₀ + β₁ · logit(p̂))
    • Calibration slope     = β₁  (ideal = 1.0)
    • Calibration intercept  = β₀  (ideal = 0.0)

For the *fixed-slope* intercept we fit an OLS regression of y on logit(p̂)
and return its intercept as a practical approximation of the offset needed
when the slope is constrained to 1.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)


def compute_classification_metrics(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    is_probability: bool = True,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, and optional calibration metrics.

    Parameters
    ----------
    y_val : np.ndarray of int, shape (n,)
        Ground-truth binary labels (0 or 1).
    val_scores : np.ndarray of float, shape (n,)
        Predicted scores.  For LR/RF this is ``predict_proba[:, 1]``
        (probabilities in [0, 1]).  For RBF-SVM this is
        ``decision_function`` (unbounded real values).
    is_probability : bool, default True
        If *True*, compute Brier score, log-loss, calibration slope &
        intercept.  If *False* (e.g. RBF-SVM), those fields are returned
        as ``np.nan``.

    Returns
    -------
    dict
        Always present:
            - ``roc_auc``   : float  (area under ROC curve)
            - ``pr_auc``    : float  (average precision / area under PR curve)
        Present only when ``is_probability=True``:
            - ``brier_score``                      : float
            - ``log_loss``                         : float
            - ``calibration_slope``                : float  (ideal ≈ 1.0)
            - ``calibration_intercept``            : float  (ideal ≈ 0.0)
            - ``calibration_intercept_fixed_slope`` : float (ideal ≈ 0.0)
        When ``is_probability=False``, those five keys map to ``np.nan``.
    """
    y = np.asarray(y_val, dtype=float)
    s = np.asarray(val_scores, dtype=float)

    result: dict[str, float] = {
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
    }

    if not is_probability:
        nan_keys = [
            "brier_score",
            "log_loss",
            "calibration_slope",
            "calibration_intercept",
            "calibration_intercept_fixed_slope",
        ]
        for k in nan_keys:
            result[k] = float("nan")
        return result

    # --- Probability-calibrated metrics (LR & RF only) ---
    p_hat = s  # already predict_proba[:, 1]
    result["brier_score"] = float(brier_score_loss(y, p_hat))
    result["log_loss"] = float(log_loss(y, np.clip(p_hat, 1e-15, 1.0 - 1e-15)))

    # Calibration slope & intercept via logistic regression of y on logit(p̂).
    p_clipped = np.clip(p_hat, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)

    cal_model = LogisticRegression(fit_intercept=True, solver="lbfgs", max_iter=1000)
    cal_model.fit(logit_p, y.astype(int))
    result["calibration_slope"] = float(cal_model.coef_[0, 0])
    result["calibration_intercept"] = float(cal_model.intercept_[0])

    # Fixed-slope intercept: OLS of y ~ logit(p̂) gives intercept ≈ α when β≈1.
    lr_fixed = LinearRegression(fit_intercept=True)
    lr_fixed.fit(logit_p, y)
    result["calibration_intercept_fixed_slope"] = float(lr_fixed.intercept_)

    return result
