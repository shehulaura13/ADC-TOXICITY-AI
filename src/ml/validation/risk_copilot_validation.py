from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
    MODEL_VERSION,
)

from src.utils.constants import (
    PREDICTION_TARGET_COLUMNS,
)

from src.ml.risk.ensemble import (
    RiskCopilotEngine,
)


ATOL = 1e-7
RTOL = 1e-7


def load_observed_test():

    path = (
        ML_DATA
        / "test_observed.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    df = pd.read_csv(
        path
    )

    df[
        "CYCLE"
    ] = pd.to_numeric(
        df["CYCLE"],
        errors="raise",
    ).astype(int)

    return df


def load_locked_predictions(
    target: str,
):

    path = (
        REPORTS_DIR
        / "final_test"
        / target
        / "predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    df = pd.read_csv(
        path
    )

    df[
        "CYCLE"
    ] = pd.to_numeric(
        df["CYCLE"],
        errors="raise",
    ).astype(int)

    df[
        "USUBJID"
    ] = df[
        "USUBJID"
    ].astype(str)

    return df


def patient_history_through_cycle(
    observed: pd.DataFrame,
    patient_id: str,
    cycle: int,
):

    history = observed.loc[
        (
            observed[
                "USUBJID"
            ].astype(str)
            == str(
                patient_id
            )
        )
        &
        (
            observed["CYCLE"]
            <= int(cycle)
        )
    ].copy()

    if history.empty:
        raise ValueError(
            f"No history found for "
            f"{patient_id}, cycle {cycle}"
        )

    return (
        history
        .sort_values("CYCLE")
        .reset_index(drop=True)
    )


def run_validation():

    print("=" * 80)
    print(
        "RISK COPILOT END-TO-END VALIDATION"
    )
    print("=" * 80)

    observed = (
        load_observed_test()
    )

    locked = {
        target:
            load_locked_predictions(
                target
            )
        for target
        in PREDICTION_TARGET_COLUMNS
    }

    # All final prediction files should refer to
    # the same patient-cycle population.
    reference = (
        locked[
            PREDICTION_TARGET_COLUMNS[
                0
            ]
        ][
            [
                "USUBJID",
                "CYCLE",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "USUBJID",
                "CYCLE",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    for target in (
        PREDICTION_TARGET_COLUMNS
    ):

        current = (
            locked[target][
                [
                    "USUBJID",
                    "CYCLE",
                ]
            ]
            .drop_duplicates()
            .sort_values(
                [
                    "USUBJID",
                    "CYCLE",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        if not reference.equals(
            current
        ):
            raise AssertionError(
                f"{target}: locked TEST "
                "population mismatch."
            )

    engine = (
        RiskCopilotEngine()
    )

    failures = []

    n_rows = len(
        reference
    )

    for i, row in (
        reference.iterrows()
    ):

        patient_id = str(
            row["USUBJID"]
        )

        cycle = int(
            row["CYCLE"]
        )

        history = (
            patient_history_through_cycle(
                observed,
                patient_id,
                cycle,
            )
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

        result_by_target = {
            prediction[
                "endpoint"
            ]:
                prediction
            for prediction
            in result[
                "endpoint_predictions"
            ]
        }

        for target in (
            PREDICTION_TARGET_COLUMNS
        ):

            expected_rows = (
                locked[target]
                .loc[
                    (
                        locked[target][
                            "USUBJID"
                        ]
                        == patient_id
                    )
                    &
                    (
                        locked[target][
                            "CYCLE"
                        ]
                        == cycle
                    )
                ]
            )

            if len(
                expected_rows
            ) != 1:

                failures.append({
                    "USUBJID":
                        patient_id,
                    "CYCLE":
                        cycle,
                    "TARGET":
                        target,
                    "ERROR":
                        (
                            "Locked prediction "
                            "row not unique."
                        ),
                })

                continue

            expected = (
                expected_rows.iloc[0]
            )

            actual = (
                result_by_target[
                    target
                ]
            )

            checks = {
                "raw_probability":
                    np.isclose(
                        actual[
                            "raw_probability"
                        ],
                        float(
                            expected[
                                "RAW_PROBABILITY"
                            ]
                        ),
                        atol=ATOL,
                        rtol=RTOL,
                    ),

                "final_probability":
                    np.isclose(
                        actual[
                            "calibrated_probability"
                        ],
                        float(
                            expected[
                                "CALIBRATED_PROBABILITY"
                            ]
                        ),
                        atol=ATOL,
                        rtol=RTOL,
                    ),

                "threshold":
                    np.isclose(
                        actual[
                            "threshold"
                        ],
                        float(
                            expected[
                                "THRESHOLD"
                            ]
                        ),
                        atol=ATOL,
                        rtol=RTOL,
                    ),

                "predicted_class":
                    (
                        int(
                            actual[
                                "predicted_class"
                            ]
                        )
                        ==
                        int(
                            expected[
                                "PREDICTED_CLASS"
                            ]
                        )
                    ),

                "uncertainty_state":
                    (
                        actual[
                            "uncertainty_state"
                        ]
                        ==
                        str(
                            expected[
                                "UNCERTAINTY_STATE"
                            ]
                        )
                    ),
            }

            failed_checks = [
                name
                for name, passed
                in checks.items()
                if not passed
            ]

            if failed_checks:

                failures.append({
                    "USUBJID":
                        patient_id,

                    "CYCLE":
                        cycle,

                    "TARGET":
                        target,

                    "FAILED_CHECKS":
                        ",".join(
                            failed_checks
                        ),

                    "ACTUAL_RAW":
                        actual[
                            "raw_probability"
                        ],

                    "EXPECTED_RAW":
                        expected[
                            "RAW_PROBABILITY"
                        ],

                    "ACTUAL_FINAL":
                        actual[
                            "calibrated_probability"
                        ],

                    "EXPECTED_FINAL":
                        expected[
                            "CALIBRATED_PROBABILITY"
                        ],

                    "ACTUAL_CLASS":
                        actual[
                            "predicted_class"
                        ],

                    "EXPECTED_CLASS":
                        expected[
                            "PREDICTED_CLASS"
                        ],

                    "ACTUAL_UNCERTAINTY":
                        actual[
                            "uncertainty_state"
                        ],

                    "EXPECTED_UNCERTAINTY":
                        expected[
                            "UNCERTAINTY_STATE"
                        ],
                })

        if (
            (i + 1) % 250
            == 0
        ):

            print(
                f"Validated "
                f"{i + 1:,}/"
                f"{n_rows:,} patient-cycles"
            )

    output_dir = (
        REPORTS_DIR
        / "risk_copilot"
        / "validation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    failures_df = (
        pd.DataFrame(
            failures
        )
    )

    failures_df.to_csv(
        output_dir
        / "integration_failures.csv",
        index=False,
    )

    summary = {
        "model_version":
            MODEL_VERSION,

        "patient_cycles_checked":
            int(
                n_rows
            ),

        "endpoint_predictions_checked":
            int(
                n_rows
                *
                len(
                    PREDICTION_TARGET_COLUMNS
                )
            ),

        "failure_count":
            int(
                len(
                    failures
                )
            ),

        "status":
            (
                "PASS"
                if not failures
                else "FAIL"
            ),

        "comparison_source":
            (
                "frozen locked TEST "
                "prediction artifacts"
            ),
    }

    with open(
        output_dir
        / "validation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    print()
    print("=" * 80)

    if failures:

        print(
            "RISK COPILOT VALIDATION FAILED"
        )

        print(
            f"Failures: "
            f"{len(failures):,}"
        )

        print(
            failures_df
            .head(20)
            .to_string(
                index=False
            )
        )

        raise AssertionError(
            "Risk Copilot does not reproduce "
            "the frozen TEST system."
        )

    print(
        "RISK COPILOT VALIDATION PASSED"
    )

    print(
        f"Patient-cycles checked: "
        f"{n_rows:,}"
    )

    print(
        "Endpoint predictions checked: "
        f"{n_rows * len(PREDICTION_TARGET_COLUMNS):,}"
    )

    print("=" * 80)


if __name__ == "__main__":
    run_validation()


