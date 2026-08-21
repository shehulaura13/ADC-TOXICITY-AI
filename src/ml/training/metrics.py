from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    
)

from src.utils.config import REPORTS_DIR


BASELINE_REPORTS = (
    REPORTS_DIR /
    "baseline"
)

BASELINE_REPORTS.mkdir(
    parents=True,
    exist_ok=True,
)


def calculate_metrics(
    y_true,
    y_pred,
    y_prob,
    model_name: str,
    target: str,
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    metrics = pd.DataFrame(
        {

            "Model": [model_name],

            "Target": [target],

            "ROC_AUC": [

                roc_auc_score(
                    y_true,
                    y_prob,
                )

            ],

            "PR_AUC": [

                average_precision_score(
                    y_true,
                    y_prob,
                )

            ],

            "Precision": [

                precision_score(
                    y_true,
                    y_pred,
                )

            ],

            "Recall": [

                recall_score(
                    y_true,
                    y_pred,
                )

            ],

            "Specificity": [

                specificity

            ],

            "F1": [

                f1_score(
                    y_true,
                    y_pred,
                )

            ],

            "MCC": [

                matthews_corrcoef(
                    y_true,
                    y_pred,
                )

            ],

            "Balanced_Accuracy": [

        balanced_accuracy_score(

            y_true,

            y_pred,

        )

    ],

        "Brier_Score": [

            brier_score_loss(

                y_true,

                y_prob,

            )

        ],

        "Log_Loss": [

            log_loss(

                y_true,

                y_prob,

            )

        ],





        }

    )

    return metrics


def save_metrics(
    metrics: pd.DataFrame,
    model_name: str,
    target: str,
):

    report_dir = (
        BASELINE_REPORTS /
        model_name
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(

        report_dir /

        f"{target}.csv",

        index=False,

    )


def load_metrics(
    model_name: str,
    target: str,
):

    path = (

        BASELINE_REPORTS /

        model_name /

        f"{target}.csv"

    )

    return pd.read_csv(path)

