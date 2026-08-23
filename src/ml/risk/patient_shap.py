from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
)

from src.ml.training.population import (
    get_modeling_population,
)

from src.ml.training.preprocessing import (
    split_features_target,
    prepare_clinical_features,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_MODEL_VERSION = "v1.0.0"
RELEASE_VERSION = "v1.1.0"

TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

MODEL_ROOT = (
    Path("models")
    / BASE_MODEL_VERSION
)

TEST_DATASET = (
    ML_DATA
    / "test_final.csv"
)

OUTPUT_ROOT = (
    REPORTS_DIR
    / "patient_shap"
)

RANDOM_STATE = 42

# Number of TRAIN rows used as SHAP background.
BACKGROUND_SIZE = 100

# Number of features retained in the patient-facing explanation.
TOP_K = 10


# =============================================================================
# HELPERS
# =============================================================================

def get_model_dir(
    target: str,
) -> Path:

    return (
        MODEL_ROOT
        / target
        / "xgboost"
    )


def load_required_artifact(
    path: Path,
):

    if not path.exists():

        raise FileNotFoundError(
            f"Required artifact not found:\n{path}"
        )

    return joblib.load(path)


def load_test_dataset() -> pd.DataFrame:

    if not TEST_DATASET.exists():

        raise FileNotFoundError(
            f"TEST dataset not found:\n"
            f"{TEST_DATASET}"
        )

    df = pd.read_csv(
        TEST_DATASET
    )

    if df.empty:

        raise ValueError(
            "TEST dataset is empty."
        )

    return df


# =============================================================================
# PATIENT/CYCLE SELECTION
# =============================================================================

def get_patient_cycle(
    test_df: pd.DataFrame,
    patient_id: str,
    cycle: int,
):

    if "USUBJID" not in test_df.columns:

        raise ValueError(
            "TEST dataset does not contain USUBJID."
        )

    if "CYCLE" not in test_df.columns:

        raise ValueError(
            "TEST dataset does not contain CYCLE."
        )

    matches = test_df.loc[
        (
            test_df["USUBJID"].astype(str)
            == str(patient_id)
        )
        &
        (
            pd.to_numeric(
                test_df["CYCLE"],
                errors="raise",
            )
            == int(cycle)
        )
    ].copy()

    if matches.empty:

        available_cycles = (
            test_df.loc[
                test_df["USUBJID"].astype(str)
                == str(patient_id),
                "CYCLE",
            ]
            .dropna()
            .astype(int)
            .tolist()
        )

        raise ValueError(
            f"No patient-cycle found for "
            f"USUBJID={patient_id}, CYCLE={cycle}.\n"
            f"Available cycles: {available_cycles}"
        )

    if len(matches) > 1:

        raise ValueError(
            f"Multiple rows found for "
            f"USUBJID={patient_id}, CYCLE={cycle}."
        )

    return matches.iloc[[0]].copy()


# =============================================================================
# TRAIN BACKGROUND
# =============================================================================

def prepare_train_background(
    target: str,
):

    train_path = (
        ML_DATA
        / "train_final.csv"
    )

    if not train_path.exists():

        raise FileNotFoundError(
            f"TRAIN dataset not found:\n"
            f"{train_path}"
        )

    train_df = pd.read_csv(
        train_path
    )

    train_model = (
        get_modeling_population(
            train_df
        )
    )

    X_train, _ = (
        split_features_target(
            train_model,
            target,
        )
    )

    X_train = (
        prepare_clinical_features(
            X_train,
            dataset_name=(
                "SHAP_BACKGROUND"
            ),
        )
    )

    model_dir = get_model_dir(
        target
    )

    preprocessor = load_required_artifact(
        model_dir
        / "preprocessor.joblib"
    )

    X_train_processed = (
        preprocessor.transform(
            X_train
        )
    )

    if len(X_train_processed) > BACKGROUND_SIZE:

        rng = np.random.default_rng(
            RANDOM_STATE
        )

        indices = rng.choice(
            len(X_train_processed),
            size=BACKGROUND_SIZE,
            replace=False,
        )

        X_background = (
            X_train_processed[
                indices
            ]
        )

    else:

        X_background = (
            X_train_processed
        )

    return (
        preprocessor,
        X_background,
    )


# =============================================================================
# PATIENT PREPROCESSING
# =============================================================================

def prepare_patient_row(
    patient_df: pd.DataFrame,
    target: str,
    preprocessor,
):

    X_patient, _ = (
        split_features_target(
            patient_df,
            target,
        )
    )

    X_patient = (
        prepare_clinical_features(
            X_patient,
            dataset_name=(
                "SHAP_PATIENT"
            ),
        )
    )

    X_patient_processed = (
        preprocessor.transform(
            X_patient
        )
    )

    return (
        X_patient,
        X_patient_processed,
    )


# =============================================================================
# SHAP EXPLAINER
# =============================================================================

def build_explainer(
    model,
    background,
):

    """
    Use TreeExplainer with an interventional background.

    model_output='probability' makes the SHAP values additive
    to the model's predicted probability rather than to the
    raw XGBoost margin.

    This gives a more intuitive patient-facing interpretation.
    """

    return shap.TreeExplainer(
        model,
        background,
        feature_perturbation=(
            "interventional"
        ),
        model_output="probability",
    )


# =============================================================================
# SHAP VALUE EXTRACTION
# =============================================================================

def calculate_patient_shap(
    explainer,
    X_patient_processed,
    feature_names,
):

    explanation = explainer(
        X_patient_processed
    )

    values = np.asarray(
        explanation.values
    )

    if values.ndim == 3:

        # Defensive handling for possible multi-output shape.
        values = values[:, :, 1]

    if values.ndim != 2:

        raise ValueError(
            "Unexpected SHAP value shape: "
            f"{values.shape}"
        )

    patient_values = (
        values[0]
    )

    if len(patient_values) != len(
        feature_names
    ):

        raise ValueError(
            "SHAP feature count does not "
            "match processed feature count."
        )

    base_value = explanation.base_values

    base_value = np.asarray(
        base_value
    ).reshape(-1)

    if len(base_value) == 0:

        raise ValueError(
            "Could not extract SHAP base value."
        )

    return (
        patient_values,
        float(base_value[0]),
    )


# =============================================================================
# FEATURE TABLE
# =============================================================================

def build_shap_table(
    patient_processed,
    feature_names,
    shap_values,
):

    values = np.asarray(
        patient_processed
    )

    if hasattr(
        values,
        "toarray",
    ):

        values = values.toarray()

    patient_values = (
        values[0]
    )

    table = pd.DataFrame({
        "Feature": feature_names,
        "Feature_Value": patient_values,
        "SHAP_Value": shap_values,
    })

    table[
        "Absolute_SHAP"
    ] = np.abs(
        table["SHAP_Value"]
    )

    table[
        "Direction"
    ] = np.where(
        table["SHAP_Value"] > 0,
        "INCREASES_RISK",
        np.where(
            table["SHAP_Value"] < 0,
            "DECREASES_RISK",
            "NEUTRAL",
        ),
    )

    table = (
        table
        .sort_values(
            "Absolute_SHAP",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    table.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(table) + 1,
        ),
    )

    return table


# =============================================================================
# HUMAN-READABLE EXPLANATION
# =============================================================================

def build_patient_summary(
    target: str,
    patient_id: str,
    cycle: int,
    raw_probability: float,
    calibrated_probability: float | None,
    table: pd.DataFrame,
    base_value: float,
):

    top_features = (
        table
        .head(TOP_K)
    )

    increasing = (
        top_features[
            top_features[
                "SHAP_Value"
            ] > 0
        ]
    )

    decreasing = (
        top_features[
            top_features[
                "SHAP_Value"
            ] < 0
        ]
    )

    summary = {
        "patient_id": str(
            patient_id
        ),

        "cycle": int(
            cycle
        ),

        "endpoint": target,

        "base_model_version": (
            BASE_MODEL_VERSION
        ),

        "release_version": (
            RELEASE_VERSION
        ),

        "raw_probability": float(
            raw_probability
        ),

        "calibrated_probability": (
            None
            if calibrated_probability is None
            else float(
                calibrated_probability
            )
        ),

        "shap_base_value": float(
            base_value
        ),

        "explanation_target": (
            "XGBoost base-model probability"
        ),

        "top_risk_increasing_features": (
            increasing[
                [
                    "Feature",
                    "Feature_Value",
                    "SHAP_Value",
                ]
            ]
            .to_dict(
                orient="records"
            )
        ),

        "top_risk_decreasing_features": (
            decreasing[
                [
                    "Feature",
                    "Feature_Value",
                    "SHAP_Value",
                ]
            ]
            .to_dict(
                orient="records"
            )
        ),

        "interpretation_note": (
            "SHAP values describe model attribution "
            "for this patient-cycle prediction. "
            "They do not establish causality and "
            "do not constitute a treatment recommendation."
        ),

        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
    }

    return summary


# =============================================================================
# SAVE WATERFALL PLOT
# =============================================================================

def save_waterfall_plot(
    explainer,
    X_patient_processed,
    feature_names,
    output_path: Path,
):

    explanation = explainer(
        X_patient_processed
    )

    # Create a one-row Explanation with explicit
    # feature names for the waterfall plot.

    values = np.asarray(
        explanation.values
    )

    if values.ndim == 3:

        values = values[:, :, 1]

        base_values = np.asarray(
            explanation.base_values
        ).reshape(-1)

        explanation = shap.Explanation(
            values=values[0],
            base_values=base_values[0],
            data=(
                X_patient_processed
                .toarray()[0]
                if hasattr(
                    X_patient_processed,
                    "toarray",
                )
                else np.asarray(
                    X_patient_processed
                )[0]
            ),
            feature_names=feature_names,
        )

    else:

        explanation = shap.Explanation(
            values=values[0],
            base_values=float(
                np.asarray(
                    explanation.base_values
                ).reshape(-1)[0]
            ),
            data=(
                X_patient_processed
                .toarray()[0]
                if hasattr(
                    X_patient_processed,
                    "toarray",
                )
                else np.asarray(
                    X_patient_processed
                )[0]
            ),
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

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# =============================================================================
# RUN ONE PATIENT
# =============================================================================

def explain_patient(
    target: str,
    patient_id: str,
    cycle: int,
):

    print()
    print("=" * 80)
    print(
        f"PATIENT-LEVEL SHAP | {target}"
    )
    print("=" * 80)

    test_df = (
        load_test_dataset()
    )

    patient_df = (
        get_patient_cycle(
            test_df=test_df,
            patient_id=patient_id,
            cycle=cycle,
        )
    )

    model_dir = (
        get_model_dir(
            target
        )
    )

    model = load_required_artifact(
        model_dir
        / "model.joblib"
    )

    calibrator_path = (
        model_dir
        / "calibrator.joblib"
    )

    calibrator = None

    if calibrator_path.exists():

        calibrator = (
            load_required_artifact(
                calibrator_path
            )
        )

    (
        preprocessor,
        background,
    ) = prepare_train_background(
        target
    )

    (
        X_patient,
        X_patient_processed,
    ) = prepare_patient_row(
        patient_df=patient_df,
        target=target,
        preprocessor=preprocessor,
    )

    feature_names = list(
        preprocessor
        .get_feature_names_out()
    )

    raw_probability = float(
        model
        .predict_proba(
            X_patient_processed
        )[0, 1]
    )

    calibrated_probability = None

    if calibrator is not None:

        calibrated_probability = float(
            calibrator
            .predict_proba(
                X_patient_processed
            )[0, 1]
        )

    print(
        f"Patient : {patient_id}"
    )

    print(
        f"Cycle   : {cycle}"
    )

    print(
        f"Raw probability: "
        f"{raw_probability:.6f}"
    )

    if calibrated_probability is not None:

        print(
            f"Calibrated probability: "
            f"{calibrated_probability:.6f}"
        )

    explainer = (
        build_explainer(
            model=model,
            background=background,
        )
    )

    (
        shap_values,
        base_value,
    ) = calculate_patient_shap(
        explainer=explainer,
        X_patient_processed=(
            X_patient_processed
        ),
        feature_names=feature_names,
    )

    shap_table = (
        build_shap_table(
            patient_processed=(
                X_patient_processed
            ),
            feature_names=feature_names,
            shap_values=shap_values,
        )
    )

    output_dir = (
        OUTPUT_ROOT
        / target
        / str(patient_id)
        / f"cycle_{int(cycle)}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Save full SHAP table
    # -------------------------------------------------------------------------

    shap_table.to_csv(
        output_dir
        / "patient_shap_values.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Save top features
    # -------------------------------------------------------------------------

    shap_table.head(
        TOP_K
    ).to_csv(
        output_dir
        / "patient_shap_top_features.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Save waterfall plot
    # -------------------------------------------------------------------------

    save_waterfall_plot(
        explainer=explainer,
        X_patient_processed=(
            X_patient_processed
        ),
        feature_names=feature_names,
        output_path=(
            output_dir
            / "patient_shap_waterfall.png"
        ),
    )

    # -------------------------------------------------------------------------
    # Human-readable summary
    # -------------------------------------------------------------------------

    summary = (
        build_patient_summary(
            target=target,
            patient_id=patient_id,
            cycle=cycle,
            raw_probability=(
                raw_probability
            ),
            calibrated_probability=(
                calibrated_probability
            ),
            table=shap_table,
            base_value=base_value,
        )
    )

    with open(
        output_dir
        / "patient_shap_summary.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    print()
    print(
        "Top SHAP drivers:"
    )

    print(
        shap_table[
            [
                "Rank",
                "Feature",
                "Feature_Value",
                "SHAP_Value",
                "Direction",
            ]
        ]
        .head(TOP_K)
        .to_string(
            index=False
        )
    )

    print()
    print(
        f"Saved -> {output_dir}"
    )

    return {
        "summary": summary,
        "shap_table": shap_table,
        "output_dir": output_dir,
    }


# =============================================================================
# CLI
# =============================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Generate a patient-level SHAP explanation "
            "for one simulated patient-cycle."
        )
    )

    parser.add_argument(
        "--target",
        required=True,
        choices=TARGETS,
        help="Toxicity endpoint.",
    )

    parser.add_argument(
        "--patient-id",
        required=True,
        help="USUBJID of the patient.",
    )

    parser.add_argument(
        "--cycle",
        required=True,
        type=int,
        help="Clinical cycle.",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    explain_patient(
        target=args.target,
        patient_id=args.patient_id,
        cycle=args.cycle,
    )


if __name__ == "__main__":
    main()
