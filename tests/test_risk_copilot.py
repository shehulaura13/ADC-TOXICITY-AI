from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.utils.config import (
    ML_DATA,
    MODEL_DIR,
    MODEL_VERSION,
    REPORTS_DIR,
)

from src.ml.risk.ensemble import (
    TARGETS,
    RiskCopilotEngine,
    build_clinical_context,
    build_label_context,
    decode_conformal_set,
)

from src.ml.risk.risk_policy import (
    assess_endpoint,
)

from src.ml.risk.types import (
    EndpointPrediction,
)

from src.ml.fda.decision_engine import (
    build_label_decision,
)

from src.ml.fda.types import (
    LabelContext,
)


def load_test_observed():

    path = (
        ML_DATA
        / "test_observed.csv"
    )

    assert path.exists()

    return pd.read_csv(
        path
    )


def choose_patient_history():

    predictions_path = (
        REPORTS_DIR
        / "final_test"
        / "NEXT_ANY_G3"
        / "predictions.csv"
    )

    predictions = pd.read_csv(
        predictions_path
    )

    # Use a non-baseline prediction point so temporal
    # features are genuinely exercised.
    candidate = (
        predictions.loc[
            pd.to_numeric(
                predictions["CYCLE"]
            ) >= 2
        ]
        .iloc[0]
    )

    patient_id = str(
        candidate["USUBJID"]
    )

    cycle = int(
        candidate["CYCLE"]
    )

    observed = (
        load_test_observed()
    )

    observed[
        "CYCLE"
    ] = pd.to_numeric(
        observed["CYCLE"],
        errors="raise",
    ).astype(int)

    history = observed.loc[
        (
            observed[
                "USUBJID"
            ].astype(str)
            == patient_id
        )
        &
        (
            observed["CYCLE"]
            <= cycle
        )
    ].copy()

    history = (
        history
        .sort_values("CYCLE")
        .reset_index(drop=True)
    )

    return (
        patient_id,
        cycle,
        history,
    )


def test_all_frozen_artifacts_exist():

    required = (
        "model.joblib",
        "preprocessor.joblib",
        "calibrator.joblib",
        "threshold.joblib",
        "conformal.joblib",
        "clinical_imputation.json",
        "source_feature_names.csv",
        "processed_feature_names.csv",
        "metadata.json",
    )

    for target in TARGETS:

        directory = (
            MODEL_DIR
            / MODEL_VERSION
            / target
            / "xgboost"
        )

        for filename in required:

            assert (
                directory
                / filename
            ).exists(), (
                f"Missing "
                f"{target}/{filename}"
            )


def test_real_risk_copilot_inference():

    (
        patient_id,
        cycle,
        history,
    ) = choose_patient_history()

    engine = (
        RiskCopilotEngine()
    )

    result = (
        engine.assess_history(
            history,
            patient_id=(
                patient_id
            ),
            include_shap=False,
        )
    )

    assert (
        result["model_version"]
        == MODEL_VERSION
    )

    assert (
        result["patient_id"]
        == patient_id
    )

    assert (
        result["cycle"]
        == cycle
    )

    endpoints = {
        prediction[
            "endpoint"
        ]
        for prediction
        in result[
            "endpoint_predictions"
        ]
    }

    assert endpoints == set(
        TARGETS
    )

    assert (
        result[
            "clinical_action_taken"
        ]
        is False
    )

    assert (
        "fda_label_decision"
        in result
    )

    for prediction in (
        result[
            "endpoint_predictions"
        ]
    ):

        assert (
            0.0
            <= prediction[
                "raw_probability"
            ]
            <= 1.0
        )

        assert (
            0.0
            <= prediction[
                "calibrated_probability"
            ]
            <= 1.0
        )

        assert (
            0.0
            < prediction[
                "threshold"
            ]
            < 1.0
        )

        assert (
            prediction[
                "predicted_class"
            ]
            in (0, 1)
        )

        assert set(
            prediction[
                "conformal_set"
            ]
        ).issubset(
            {0, 1}
        )

        assert (
            prediction[
                "uncertainty_state"
            ]
            in {
                "CERTAIN_NEGATIVE",
                "CERTAIN_POSITIVE",
                "AMBIGUOUS",
                "EMPTY_SET",
            }
        )


def test_target_columns_do_not_change_inference():

    (
        patient_id,
        _,
        history,
    ) = choose_patient_history()

    engine = (
        RiskCopilotEngine()
    )

    first = (
        engine.assess_history(
            history,
            patient_id=(
                patient_id
            ),
        )
    )

    changed = (
        history.copy()
    )

    for target in TARGETS:

        if target in (
            changed.columns
        ):

            changed[
                target
            ] = (
                1
                -
                pd.to_numeric(
                    changed[target],
                    errors="coerce",
                )
                .fillna(0)
                .astype(int)
            )

    second = (
        engine.assess_history(
            changed,
            patient_id=(
                patient_id
            ),
        )
    )

    for a, b in zip(
        first[
            "endpoint_predictions"
        ],
        second[
            "endpoint_predictions"
        ],
    ):

        assert np.isclose(
            a[
                "raw_probability"
            ],
            b[
                "raw_probability"
            ],
        )

        assert np.isclose(
            a[
                "calibrated_probability"
            ],
            b[
                "calibrated_probability"
            ],
        )

        assert (
            a[
                "predicted_class"
            ]
            ==
            b[
                "predicted_class"
            ]
        )

        assert (
            tuple(
                a[
                    "conformal_set"
                ]
            )
            ==
            tuple(
                b[
                    "conformal_set"
                ]
            )
        )


def test_threshold_matches_artifact():

    engine = (
        RiskCopilotEngine()
    )

    for target in TARGETS:

        path = (
            MODEL_DIR
            / MODEL_VERSION
            / target
            / "xgboost"
            / "threshold.joblib"
        )

        artifact = float(
            joblib.load(
                path
            )
        )

        assert np.isclose(
            engine.runners[
                target
            ].threshold,
            artifact,
        )


def test_empty_conformal_set_supported():

    decoded_set, state = (
        decode_conformal_set(
            np.array(
                [False, False]
            )
        )
    )

    assert decoded_set == ()
    assert state == "EMPTY_SET"

    prediction = (
        EndpointPrediction(
            endpoint=(
                "NEXT_ANY_G3"
            ),
            raw_probability=0.2,
            calibrated_probability=(
                0.2
            ),
            threshold=0.5,
            predicted_class=0,
            conformal_set=(),
            uncertainty_state=(
                "EMPTY_SET"
            ),
            model_version=(
                MODEL_VERSION
            ),
            conformal_version=(
                MODEL_VERSION
            ),
        )
    )

    assessment = (
        assess_endpoint(
            prediction
        )
    )

    assert (
        assessment.status
        == "UNAVAILABLE"
    )


def test_fda_engine_is_deterministic():

    context = LabelContext(
        cycle=6,
        platelet_count=45_000,
        indication="MBC",
    )

    first = (
        build_label_decision(
            context
        )
    )

    second = (
        build_label_decision(
            context
        )
    )

    assert first == second

    platelet = next(
        result
        for result
        in first.results
        if result.endpoint
        == "THROMBOCYTOPENIA"
    )

    assert (
        platelet.status
        == "TRIGGERED"
    )

    assert (
        first.human_review_required
        is True
    )


def test_platelet_unit_conversion():

    row = pd.DataFrame([
        {
            "CYCLE": 5,
            "PLAT": 45.0,
        }
    ])

    clinical = (
        build_clinical_context(
            row
        )
    )

    label = (
        build_label_context(
            row,
            clinical,
        )
    )

    assert (
        label.platelet_count
        == 45_000.0
    )


def test_patient_shap_optional_path():

    (
        patient_id,
        _,
        history,
    ) = choose_patient_history()

    engine = (
        RiskCopilotEngine()
    )

    result = (
        engine.assess_history(
            history,
            patient_id=(
                patient_id
            ),
            include_shap=True,
        )
    )

    assert (
        "patient_shap"
        in result
    )

    assert set(
        result[
            "patient_shap"
        ]
    ) == set(
        TARGETS
    )

    for target in TARGETS:

        explanation = (
            result[
                "patient_shap"
            ][target]
        )

        assert (
            explanation[
                "endpoint"
            ]
            == target
        )

        assert len(
            explanation[
                "top_features"
            ]
        ) > 0


def test_json_serializable():

    (
        patient_id,
        _,
        history,
    ) = choose_patient_history()

    engine = (
        RiskCopilotEngine()
    )

    result = (
        engine.assess_history(
            history,
            patient_id=(
                patient_id
            ),
            include_shap=False,
        )
    )

    json.dumps(
        result,
        default=str,
    )

