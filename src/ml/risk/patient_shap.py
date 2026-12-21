from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.utils.config import (
    MODEL_VERSION,
    REPORTS_DIR,
)

if TYPE_CHECKING:
    from src.ml.risk.ensemble import (
        FrozenEndpointRunner,
    )


TOP_K = 10


def clean_feature_name(
    name: str,
) -> str:
    """
    Remove ColumnTransformer prefixes for readability.
    """

    if "__" in name:
        return name.split("__", 1)[1]

    return name


def to_dense(
    X,
) -> np.ndarray:

    if hasattr(X, "toarray"):
        return X.toarray()

    return np.asarray(X)


def _extract_shap(
    model,
    X_processed,
):

    """
    Calculate SHAP values for one patient-cycle.

    SHAP explains the frozen raw XGBoost model,
    not the probability calibrator or threshold.
    """

    X_dense = to_dense(
        X_processed
    )

    explainer = shap.TreeExplainer(
        model
    )

    explanation = explainer(
        X_dense
    )

    values = np.asarray(
        explanation.values
    )

    if values.ndim == 3:
        values = values[:, :, 1]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP shape: "
            f"{values.shape}"
        )

    base_values = np.asarray(
        explanation.base_values
    )

    if base_values.ndim > 1:

        # Defensive handling for binary multi-output format.
        if base_values.shape[-1] == 2:
            base_values = (
                base_values[..., 1]
            )

    base_value = float(
        np.asarray(
            base_values
        ).reshape(-1)[0]
    )

    return (
        explainer,
        explanation,
        values[0],
        base_value,
        X_dense[0],
    )


def build_shap_table(
    feature_names: list[str],
    feature_values: np.ndarray,
    shap_values: np.ndarray,
) -> pd.DataFrame:

    if (
        len(feature_names)
        != len(shap_values)
        or
        len(feature_values)
        != len(shap_values)
    ):
        raise ValueError(
            "SHAP feature dimensions do not match."
        )

    table = pd.DataFrame({
        "FEATURE":
            feature_names,

        "FEATURE_VALUE":
            feature_values,

        "SHAP_VALUE":
            shap_values,
    })

    table[
        "ABS_SHAP"
    ] = np.abs(
        table["SHAP_VALUE"]
    )

    table[
        "DIRECTION"
    ] = np.select(
        [
            table[
                "SHAP_VALUE"
            ] > 0,

            table[
                "SHAP_VALUE"
            ] < 0,
        ],
        [
            "INCREASES_MODEL_SCORE",
            "DECREASES_MODEL_SCORE",
        ],
        default="NEUTRAL",
    )

    table = (
        table
        .sort_values(
            "ABS_SHAP",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    table.insert(
        0,
        "RANK",
        np.arange(
            1,
            len(table) + 1,
        ),
    )

    return table


def save_waterfall(
    *,
    shap_values: np.ndarray,
    base_value: float,
    feature_values: np.ndarray,
    feature_names: list[str],
    output_path: Path,
):

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=feature_values,
        feature_names=feature_names,
    )

    plt.figure(
        figsize=(10, 7)
    )

    shap.plots.waterfall(
        explanation,
        max_display=TOP_K,
        show=False,
    )

    plt.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def explain_history(
    *,
    patient_history: pd.DataFrame,
    target: str,
    runner: "FrozenEndpointRunner",
    save_plot: bool = False,
) -> dict[str, Any]:

    """
    Explain the current prediction point for one patient history.

    The same frozen v1.3.0 preparation path used for inference
    is reused here.
    """

    if runner.target != target:
        raise ValueError(
            "Runner target does not match "
            f"requested target: {target}"
        )

    latest, _, X_processed = (
        runner.prepare_history(
            patient_history
        )
    )

    patient_id = str(
        latest.iloc[0][
            "USUBJID"
        ]
    )

    cycle = int(
        latest.iloc[0][
            "CYCLE"
        ]
    )

    raw_probability = float(
        runner.model
        .predict_proba(
            X_processed
        )[0, 1]
    )

    final_probability = float(
        runner.calibrator
        .predict_proba(
            X_processed
        )[0, 1]
    )

    (
        _,
        _,
        shap_values,
        base_value,
        feature_values,
    ) = _extract_shap(
        runner.model,
        X_processed,
    )

    feature_names = [
        clean_feature_name(
            name
        )
        for name
        in runner.processed_features
    ]

    table = build_shap_table(
        feature_names=(
            feature_names
        ),
        feature_values=(
            feature_values
        ),
        shap_values=(
            shap_values
        ),
    )

    top = table.head(
        TOP_K
    )

    increasing = (
        top[
            top[
                "SHAP_VALUE"
            ] > 0
        ]
    )

    decreasing = (
        top[
            top[
                "SHAP_VALUE"
            ] < 0
        ]
    )

    result = {
        "patient_id":
            patient_id,

        "cycle":
            cycle,

        "endpoint":
            target,

        "model_version":
            MODEL_VERSION,

        "raw_probability":
            raw_probability,

        "final_probability":
            final_probability,

        "explanation_target":
            "frozen_raw_xgboost_model",

        "shap_output_space":
            "xgboost_model_output",

        "base_value":
            base_value,

        "top_features": (
            top[
                [
                    "RANK",
                    "FEATURE",
                    "FEATURE_VALUE",
                    "SHAP_VALUE",
                    "DIRECTION",
                ]
            ]
            .to_dict(
                orient="records"
            )
        ),

        "top_risk_increasing_features": (
            increasing[
                [
                    "FEATURE",
                    "FEATURE_VALUE",
                    "SHAP_VALUE",
                ]
            ]
            .to_dict(
                orient="records"
            )
        ),

        "top_risk_decreasing_features": (
            decreasing[
                [
                    "FEATURE",
                    "FEATURE_VALUE",
                    "SHAP_VALUE",
                ]
            ]
            .to_dict(
                orient="records"
            )
        ),

        "interpretation_note": (
            "SHAP values describe attribution within "
            "the frozen XGBoost model. They do not "
            "establish causality and do not represent "
            "treatment recommendations."
        ),

        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
    }

    if save_plot:

        output_dir = (
            REPORTS_DIR
            / "risk_copilot"
            / "patient_shap"
            / target
            / patient_id
            / f"cycle_{cycle}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        table.to_csv(
            output_dir
            / "shap_values.csv",
            index=False,
        )

        with open(
            output_dir
            / "shap_summary.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                indent=2,
                default=str,
            )

        save_waterfall(
            shap_values=(
                shap_values
            ),
            base_value=(
                base_value
            ),
            feature_values=(
                feature_values
            ),
            feature_names=(
                feature_names
            ),
            output_path=(
                output_dir
                / "waterfall.png"
            ),
        )

        result[
            "artifact_directory"
        ] = str(
            output_dir
        )

    return result

