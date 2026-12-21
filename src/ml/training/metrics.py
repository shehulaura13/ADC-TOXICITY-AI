"""Binary classification metrics for model development."""

from __future__ import annotations

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


def probability_metrics(
    y_true,
    probability,
) -> dict[str, float]:

    y_true = np.asarray(y_true)
    probability = np.asarray(probability)

    return {
        "pr_auc": float(
            average_precision_score(
                y_true,
                probability,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probability,
            )
        ),
        "brier": float(
            brier_score_loss(
                y_true,
                probability,
            )
        ),
        "log_loss": float(
            log_loss(
                y_true,
                probability,
                labels=[0, 1],
            )
        ),
    }



