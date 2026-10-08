from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils.config import ML_DATA, MODEL_VERSION, REPORTS_DIR
from src.ml.risk.ensemble import RiskCopilotEngine, TARGETS


# =============================================================================
# PATHS
# =============================================================================

REPORT_ROOT = REPORTS_DIR / "risk_copilot"


# =============================================================================
# TEST SPLIT STRUCTURAL VALIDATION
# =============================================================================

def validate_split_identity(test_df: pd.DataFrame) -> dict:
    """
    Validate that test_final.csv has a valid patient-cycle structure.

    Required identity:
        USUBJID + CYCLE

    There must be exactly one row per patient-cycle.
    """

    required = {"USUBJID", "CYCLE"}

    missing = required - set(test_df.columns)

    if missing:
        raise AssertionError(
            f"TEST missing identity columns: {sorted(missing)}"
        )

    # Missing identity values are not allowed.
    if test_df["USUBJID"].isna().any():
        raise AssertionError(
            "TEST contains missing USUBJID values."
        )

    if test_df["CYCLE"].isna().any():
        raise AssertionError(
            "TEST contains missing CYCLE values."
        )

    # Convert cycle safely.
    cycle_numeric = pd.to_numeric(
        test_df["CYCLE"],
        errors="raise",
    )

    if not np.all(
        np.isclose(
            cycle_numeric,
            cycle_numeric.astype(int),
        )
    ):
        raise AssertionError(
            "TEST contains non-integer CYCLE values."
        )

    # Exactly one patient-cycle row.
    duplicates = test_df.duplicated(
        ["USUBJID", "CYCLE"]
    ).sum()

    if duplicates:
        raise AssertionError(
            f"TEST contains {duplicates} duplicate "
            f"patient-cycle rows."
        )

    return {
        "rows": int(len(test_df)),
        "patients": int(test_df["USUBJID"].nunique()),
        "duplicate_patient_cycles": int(duplicates),
        "min_cycle": int(cycle_numeric.min()),
        "max_cycle": int(cycle_numeric.max()),
    }


# =============================================================================
# DEBUG: TEST DATASET CYCLE DISTRIBUTION
# =============================================================================

def print_test_cycle_debug(test_df: pd.DataFrame) -> None:
    """
    Print the patient-cycle structure of test_final.csv.

    This is intentionally diagnostic. It helps verify that the
    locked prediction population corresponds to the current test set.
    """

    print()
    print("=" * 80)
    print("TEST CYCLE DISTRIBUTION DEBUG")
    print("=" * 80)

    print("\nROWS PER CYCLE:")
    print(
        test_df
        .groupby("CYCLE")
        .size()
        .to_string()
    )

    print()
    print("PATIENT CYCLE COUNT SUMMARY:")

    cycle_counts = (
        test_df
        .groupby("USUBJID")["CYCLE"]
        .agg(["min", "max", "count"])
    )

    print(
        cycle_counts
        .head(20)
        .to_string()
    )

    print()
    print("MAX CYCLE COUNTS:")

    print(
        cycle_counts["max"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print("MIN CYCLE COUNTS:")

    print(
        cycle_counts["min"]
        .value_counts()
        .sort_index()
        .to_string()
    )


# =============================================================================
# LOCKED PREDICTION COMPARISON
# =============================================================================

def compare_with_locked_predictions(
    target: str,
    generated: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """
    Compare current Risk Copilot predictions with frozen/locked predictions.

    Identity is based ONLY on:

        USUBJID + CYCLE

    Never compare by dataframe row position.
    """

    # -------------------------------------------------------------------------
    # Locate locked predictions
    # -------------------------------------------------------------------------

    locked_path = (
        ML_DATA
        / "final_test"
        / target
        / "final_test_predictions.csv"
    )

    if not locked_path.exists():
        raise FileNotFoundError(
            f"Locked prediction file missing: {locked_path}"
        )

    locked = pd.read_csv(locked_path)
    print()
    print("=" * 80)
    print(f"LOCKED VS GENERATED ROW-ORDER DIAGNOSTIC | {target}")
    print("=" * 80)

    print(f"Generated rows: {len(generated):,}")
    print(f"Locked rows   : {len(locked):,}")

    # Normalize IDs for comparison
    generated_debug = generated.copy()
    locked_debug = locked.copy()

    generated_debug["USUBJID"] = (
        generated_debug["USUBJID"].astype(str).str.strip()
    )

    locked_debug["USUBJID"] = (
        locked_debug["USUBJID"].astype(str).str.strip()
    )

    generated_debug["CYCLE"] = pd.to_numeric(
        generated_debug["CYCLE"],
        errors="raise",
    ).astype(int)

    locked_debug["CYCLE"] = pd.to_numeric(
        locked_debug["CYCLE"],
        errors="raise",
    ).astype(int)

    # Compare patient IDs in row order
    patient_id_order_match = np.array_equal(
        generated_debug["USUBJID"].to_numpy(),
        locked_debug["USUBJID"].to_numpy(),
    )

    print(
        f"Patient ID row-order match: "
        f"{patient_id_order_match}"
    )

    # Compare locked cycle against generated cycle - 1
    cycle_shift_match = np.array_equal(
        locked_debug["CYCLE"].to_numpy(),
        generated_debug["CYCLE"].to_numpy() - 1,
    )

    print(
        f"Locked CYCLE == Generated CYCLE - 1: "
        f"{cycle_shift_match}"
    )

    # Compare numeric predictions by row position
    raw_row_diff = np.max(
        np.abs(
            locked_debug["RAW_PROBABILITY"].to_numpy(dtype=float)
            -
            generated_debug["RAW_PROBABILITY"].to_numpy(dtype=float)
        )
    )

    cal_row_diff = np.max(
        np.abs(
            locked_debug["CALIBRATED_PROBABILITY"].to_numpy(dtype=float)
            -
            generated_debug["CALIBRATED_PROBABILITY"].to_numpy(dtype=float)
        )
    )

    threshold_row_diff = np.max(
        np.abs(
            locked_debug["SELECTED_THRESHOLD"].to_numpy(dtype=float)
            -
            generated_debug["SELECTED_THRESHOLD"].to_numpy(dtype=float)
        )
    )

    class_row_match = np.array_equal(
        locked_debug["PREDICTED_CLASS"].to_numpy(),
        generated_debug["PREDICTED_CLASS"].to_numpy(),
    )

    print()
    print("NUMERIC ROW-ORDER COMPARISON")
    print("-" * 80)

    print(
        f"Max raw probability diff        : "
        f"{raw_row_diff:.3e}"
    )

    print(
        f"Max calibrated probability diff : "
        f"{cal_row_diff:.3e}"
    )

    print(
        f"Max threshold diff              : "
        f"{threshold_row_diff:.3e}"
    )

    print(
        f"Predicted class row-order match : "
        f"{class_row_match}"
    )

    # -------------------------------------------------------------------------
    # Required locked columns
    # -------------------------------------------------------------------------

    required_locked = {
        "USUBJID",
        "CYCLE",
        "RAW_PROBABILITY",
        "CALIBRATED_PROBABILITY",
        "SELECTED_THRESHOLD",
        "PREDICTED_CLASS",
    }

    missing_locked = (
        required_locked
        - set(locked.columns)
    )

    if missing_locked:
        raise AssertionError(
            f"{target}: locked prediction file is missing "
            f"columns: {sorted(missing_locked)}"
        )

    # -------------------------------------------------------------------------
    # Required generated columns
    # -------------------------------------------------------------------------

    required_generated = {
        "USUBJID",
        "CYCLE",
        "RAW_PROBABILITY",
        "CALIBRATED_PROBABILITY",
        "SELECTED_THRESHOLD",
        "PREDICTED_CLASS",
        "UNCERTAINTY_STATE",
    }

    missing_generated = (
        required_generated
        - set(generated.columns)
    )

    if missing_generated:
        raise AssertionError(
            f"{target}: generated predictions are missing "
            f"columns: {sorted(missing_generated)}"
        )

    # -------------------------------------------------------------------------
    # Copy inputs
    # -------------------------------------------------------------------------

    generated = generated.copy()
    locked = locked.copy()

    # -------------------------------------------------------------------------
    # Normalize identity types
    # -------------------------------------------------------------------------

    generated["USUBJID"] = (
        generated["USUBJID"]
        .astype(str)
        .str.strip()
    )

    locked["USUBJID"] = (
        locked["USUBJID"]
        .astype(str)
        .str.strip()
    )

    generated["CYCLE"] = (
        pd.to_numeric(
            generated["CYCLE"],
            errors="raise",
        )
        .astype(int)
    )

    locked["CYCLE"] = (
        pd.to_numeric(
            locked["CYCLE"],
            errors="raise",
        )
        .astype(int)
    )

    # -------------------------------------------------------------------------
    # Basic output diagnostics
    # -------------------------------------------------------------------------

    print()
    print("-" * 80)
    print(f"LOCKED OUTPUT | {target}")
    print("-" * 80)

    print(
        f"Generated rows : {len(generated):,}"
    )

    print(
        f"Locked rows    : {len(locked):,}"
    )

    print(
        f"Generated patients : "
        f"{generated['USUBJID'].nunique():,}"
    )

    print(
        f"Locked patients    : "
        f"{locked['USUBJID'].nunique():,}"
    )

    print(
        f"Generated cycles   : "
        f"{generated['CYCLE'].min()} -> "
        f"{generated['CYCLE'].max()}"
    )

    print(
        f"Locked cycles      : "
        f"{locked['CYCLE'].min()} -> "
        f"{locked['CYCLE'].max()}"
    )

    # -------------------------------------------------------------------------
    # Cycle distribution debug
    # -------------------------------------------------------------------------

    print()
    print("=" * 80)
    print(f"CYCLE DISTRIBUTION DEBUG | {target}")
    print("=" * 80)

    print("\nLOCKED ROWS PER CYCLE:")

    print(
        locked
        .groupby("CYCLE")
        .size()
        .to_string()
    )

    print("\nGENERATED ROWS PER CYCLE:")

    print(
        generated
        .groupby("CYCLE")
        .size()
        .to_string()
    )

    # -------------------------------------------------------------------------
    # Validate uniqueness
    # -------------------------------------------------------------------------

    generated_duplicates = (
        generated
        .duplicated(
            ["USUBJID", "CYCLE"]
        )
        .sum()
    )

    locked_duplicates = (
        locked
        .duplicated(
            ["USUBJID", "CYCLE"]
        )
        .sum()
    )

    if generated_duplicates:
        raise AssertionError(
            f"{target}: generated predictions contain "
            f"{generated_duplicates} duplicate "
            f"patient-cycle rows."
        )

    if locked_duplicates:
        raise AssertionError(
            f"{target}: locked predictions contain "
            f"{locked_duplicates} duplicate "
            f"patient-cycle rows."
        )

    # -------------------------------------------------------------------------
    # Build identity sets
    # -------------------------------------------------------------------------

    generated_keys = set(
        zip(
            generated["USUBJID"],
            generated["CYCLE"],
        )
    )

    locked_keys = set(
        zip(
            locked["USUBJID"],
            locked["CYCLE"],
        )
    )

    missing_from_generated = (
        locked_keys
        - generated_keys
    )

    extra_in_generated = (
        generated_keys
        - locked_keys
    )

    # -------------------------------------------------------------------------
    # Identity diagnostics
    # -------------------------------------------------------------------------

    print()
    print("=" * 80)
    print(f"IDENTITY DEBUG | {target}")
    print("=" * 80)

    print(
        f"Generated keys : {len(generated_keys):,}"
    )

    print(
        f"Locked keys    : {len(locked_keys):,}"
    )

    print(
        f"Missing from generated : "
        f"{len(missing_from_generated):,}"
    )

    print(
        f"Extra in generated     : "
        f"{len(extra_in_generated):,}"
    )

    # -------------------------------------------------------------------------
    # Print examples of mismatched identities
    # -------------------------------------------------------------------------

    if missing_from_generated:

        print()
        print(
            "FIRST 30 LOCKED KEYS MISSING FROM GENERATED:"
        )

        for key in sorted(
            missing_from_generated
        )[:30]:
            print(f"    {key}")

    if extra_in_generated:

        print()
        print(
            "FIRST 30 GENERATED KEYS NOT IN LOCKED:"
        )

        for key in sorted(
            extra_in_generated
        )[:30]:
            print(f"    {key}")

    # -------------------------------------------------------------------------
    # Stop if populations differ
    # -------------------------------------------------------------------------

    if (
        missing_from_generated
        or extra_in_generated
    ):
        raise AssertionError(
            f"{target}: patient-cycle identity mismatch. "
            f"Locked-only={len(missing_from_generated)}, "
            f"Generated-only={len(extra_in_generated)}."
        )

    # -------------------------------------------------------------------------
    # Align by patient-cycle identity
    # -------------------------------------------------------------------------

    key_cols = [
        "USUBJID",
        "CYCLE",
    ]

    locked_aligned = (
        locked
        .sort_values(key_cols)
        .reset_index(drop=True)
    )

    generated_aligned = (
        generated
        .sort_values(key_cols)
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # Confirm identity after alignment
    # -------------------------------------------------------------------------

    if not np.array_equal(
        locked_aligned[key_cols].to_numpy(),
        generated_aligned[key_cols].to_numpy(),
    ):
        raise AssertionError(
            f"{target}: patient-cycle identity mismatch "
            f"after alignment."
        )

    # -------------------------------------------------------------------------
    # Numeric comparison
    # -------------------------------------------------------------------------

    raw_diff = float(
        np.max(
            np.abs(
                locked_aligned[
                    "RAW_PROBABILITY"
                ].to_numpy(dtype=float)
                -
                generated_aligned[
                    "RAW_PROBABILITY"
                ].to_numpy(dtype=float)
            )
        )
    )

    calibrated_diff = float(
        np.max(
            np.abs(
                locked_aligned[
                    "CALIBRATED_PROBABILITY"
                ].to_numpy(dtype=float)
                -
                generated_aligned[
                    "CALIBRATED_PROBABILITY"
                ].to_numpy(dtype=float)
            )
        )
    )

    threshold_diff = float(
        np.max(
            np.abs(
                locked_aligned[
                    "SELECTED_THRESHOLD"
                ].to_numpy(dtype=float)
                -
                generated_aligned[
                    "SELECTED_THRESHOLD"
                ].to_numpy(dtype=float)
            )
        )
    )

    class_match = bool(
        np.array_equal(
            locked_aligned[
                "PREDICTED_CLASS"
            ].to_numpy(),
            generated_aligned[
                "PREDICTED_CLASS"
            ].to_numpy(),
        )
    )

    # -------------------------------------------------------------------------
    # Strict frozen-output validation
    # -------------------------------------------------------------------------

    if (
        raw_diff > 1e-10
        or calibrated_diff > 1e-10
        or threshold_diff > 1e-12
        or not class_match
    ):
        raise AssertionError(
            f"{target}: frozen-output mismatch. "
            f"raw={raw_diff:.3e}, "
            f"calibrated={calibrated_diff:.3e}, "
            f"threshold={threshold_diff:.3e}, "
            f"class_match={class_match}"
        )

    # -------------------------------------------------------------------------
    # Return validation result
    # -------------------------------------------------------------------------

    return {
        "target": target,
        "rows": int(len(generated)),
        "patient_cycles_match": True,
        "max_raw_probability_diff": raw_diff,
        "max_calibrated_probability_diff": calibrated_diff,
        "max_threshold_diff": threshold_diff,
        "predicted_class_match": class_match,
        "conformal_states": (
            generated_aligned[
                "UNCERTAINTY_STATE"
            ]
            .value_counts()
            .to_dict()
        ),
    }


# =============================================================================
# END-TO-END COPILOT VALIDATION
# =============================================================================

def validate_end_to_end_assessment(
    engine: RiskCopilotEngine,
    test_df: pd.DataFrame,
) -> dict:
    """
    Run one complete Copilot assessment on a real post-baseline
    patient-cycle from the locked test split.
    """

    # -------------------------------------------------------------------------
    # Only post-baseline patient-cycles
    # -------------------------------------------------------------------------

    post_baseline_test = test_df.loc[
        pd.to_numeric(
            test_df["CYCLE"],
            errors="raise",
        ) > 0
    ].copy()

    if post_baseline_test.empty:
        raise AssertionError(
            "No post-baseline patient-cycle available "
            "for end-to-end validation."
        )

    # Use one real patient-cycle.
    sample = (
        post_baseline_test
        .iloc[[0]]
        .copy()
    )

    patient_id = str(
        sample.iloc[0]["USUBJID"]
    )

    cycle = int(
        sample.iloc[0]["CYCLE"]
    )

    print()
    print("=" * 80)
    print("END-TO-END COPILOT VALIDATION")
    print("=" * 80)

    print(
        f"Patient : {patient_id}"
    )

    print(
        f"Cycle   : {cycle}"
    )

    # -------------------------------------------------------------------------
    # Full Copilot assessment
    # -------------------------------------------------------------------------

    assessment = engine.assess_row(
        sample,
        patient_id=patient_id,
        include_shap=True,
    )

    # -------------------------------------------------------------------------
    # Structural assertions
    # -------------------------------------------------------------------------

    assert (
        assessment["model_version"]
        == MODEL_VERSION
    ), (
        "End-to-end assessment model_version "
        "does not match configured MODEL_VERSION."
    )

    assert (
        len(
            assessment["endpoint_predictions"]
        )
        == 4
    ), (
        "Expected exactly 4 endpoint predictions."
    )

    assert (
        assessment["clinical_action_taken"]
        is False
    ), (
        "Unexpected clinical action taken during "
        "validation example."
    )

    assert (
        "fda_label_decision"
        in assessment
    ), (
        "Missing fda_label_decision."
    )

    assert (
        "patient_shap"
        in assessment
    ), (
        "Missing patient_shap."
    )

    assert all(
        "endpoint" in endpoint
        for endpoint
        in assessment["endpoint_predictions"]
    ), (
        "One or more endpoint predictions are missing "
        "the endpoint field."
    )

    print(
        "PASS: End-to-end Copilot assessment "
        "structure is valid."
    )

    return {
        "assessment": assessment,
        "patient_id": patient_id,
        "cycle": cycle,
    }


# =============================================================================
# FULL VALIDATION
# =============================================================================

def run_full_validation() -> None:
    """
    Complete Risk Copilot v1.2.0 validation.

    Validation layers:

    1. Test split structural integrity
    2. Endpoint prediction row-count integrity
    3. Patient-cycle identity integrity
    4. Locked prediction population integrity
    5. Frozen raw probability comparison
    6. Frozen calibrated probability comparison
    7. Frozen threshold comparison
    8. Frozen predicted-class comparison
    9. End-to-end Copilot response validation
    10. Validation report generation
    """

    # =========================================================================
    # HEADER
    # =========================================================================

    print("=" * 80)
    print("RISK COPILOT v1.2.0 FULL VALIDATION")
    print("=" * 80)

    # =========================================================================
    # LOAD TEST DATA
    # =========================================================================

    test_path = (
        ML_DATA
        / "test_final.csv"
    )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset missing: {test_path}"
        )

    test_df = pd.read_csv(
        test_path
    )

    # =========================================================================
    # TEST DATASET DEBUG
    # =========================================================================

    print_test_cycle_debug(
        test_df
    )

    # =========================================================================
    # TEST SPLIT STRUCTURAL VALIDATION
    # =========================================================================

    split_info = validate_split_identity(
        test_df
    )

    print()
    print(
        f"TEST rows    : "
        f"{split_info['rows']:,}"
    )

    print(
        f"TEST patients: "
        f"{split_info['patients']:,}"
    )

    print(
        f"TEST cycles  : "
        f"{split_info['min_cycle']} -> "
        f"{split_info['max_cycle']}"
    )

    print(
        "PASS: TEST patient-cycle identity "
        "is structurally valid."
    )

    # =========================================================================
    # BUILD COPILOT ENGINE
    # =========================================================================

    print()
    print("=" * 80)
    print("INITIALIZING RISK COPILOT ENGINE")
    print("=" * 80)

    engine = RiskCopilotEngine()

    print(
        "PASS: Risk Copilot engine initialized."
    )

    # =========================================================================
    # ENDPOINT VALIDATION
    # =========================================================================

    summaries = []

    for target in TARGETS:

        print()
        print("=" * 80)
        print(f"VALIDATING {target}")
        print("=" * 80)

        # ---------------------------------------------------------------------
        # Build prediction population
        #
        # Baseline = CYCLE 0
        #
        # Predictions are generated only for CYCLE > 0.
        # ---------------------------------------------------------------------

        prediction_input = test_df.loc[
            pd.to_numeric(
                test_df["CYCLE"],
                errors="raise",
            ) > 0
        ].copy()

        prediction_input = (
            prediction_input
            .reset_index(drop=True)
        )

        # ---------------------------------------------------------------------
        # Generate predictions
        # ---------------------------------------------------------------------

        generated = (
            engine.runners[target]
            .predict_batch(
                prediction_input
            )
            .reset_index(drop=True)
        )

        # ---------------------------------------------------------------------
        # Row count validation
        # ---------------------------------------------------------------------

        print(
            f"Prediction input rows : "
            f"{len(prediction_input):,}"
        )

        print(
            f"Generated rows        : "
            f"{len(generated):,}"
        )

        if (
            len(generated)
            != len(prediction_input)
        ):
            raise AssertionError(
                f"{target}: generated prediction count "
                f"does not match prediction input count. "
                f"input={len(prediction_input)}, "
                f"generated={len(generated)}"
            )

        # ---------------------------------------------------------------------
        # IMPORTANT:
        #
        # Identity is taken from the EXACT rows used as model input.
        #
        # Never reconstruct identity from row position elsewhere.
        # ---------------------------------------------------------------------

        generated["USUBJID"] = (
            prediction_input[
                "USUBJID"
            ]
            .astype(str)
            .to_numpy()
        )

        generated["CYCLE"] = (
            pd.to_numeric(
                prediction_input["CYCLE"],
                errors="raise",
            )
            .astype(int)
            .to_numpy()
        )

        # ---------------------------------------------------------------------
        # Generated identity diagnostics
        # ---------------------------------------------------------------------

        print(
            f"Generated patients : "
            f"{generated['USUBJID'].nunique():,}"
        )

        print(
            f"Generated cycles   : "
            f"{generated['CYCLE'].min()} -> "
            f"{generated['CYCLE'].max()}"
        )

        # ---------------------------------------------------------------------
        # Compare against frozen/locked outputs
        # ---------------------------------------------------------------------

        result = compare_with_locked_predictions(
            target=target,
            generated=generated,
            test_df=test_df,
        )

        summaries.append(
            result
        )

        # ---------------------------------------------------------------------
        # Endpoint PASS
        # ---------------------------------------------------------------------

        print()
        print(
            f"PASS: {target} frozen "
            f"model/calibration/threshold outputs "
            f"match locked predictions."
        )

        print(
            f"      max raw diff        = "
            f"{result['max_raw_probability_diff']:.3e}"
        )

        print(
            f"      max calibrated diff = "
            f"{result['max_calibrated_probability_diff']:.3e}"
        )

        print(
            f"      max threshold diff  = "
            f"{result['max_threshold_diff']:.3e}"
        )

        print(
            f"      class match         = "
            f"{result['predicted_class_match']}"
        )

        print(
            f"      conformal states    = "
            f"{result['conformal_states']}"
        )

    # =========================================================================
    # END-TO-END COPILOT VALIDATION
    # =========================================================================

    e2e_result = validate_end_to_end_assessment(
        engine=engine,
        test_df=test_df,
    )

    assessment = e2e_result[
        "assessment"
    ]

    patient_id = e2e_result[
        "patient_id"
    ]

    cycle = e2e_result[
        "cycle"
    ]

    # =========================================================================
    # REPORT DIRECTORY
    # =========================================================================

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================================================================
    # SAVE END-TO-END PATIENT EXAMPLE
    # =========================================================================

    patient_example_path = (
        REPORT_ROOT
        / "full_validation_patient_example.json"
    )

    patient_example_path.write_text(
        json.dumps(
            assessment,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # BUILD VALIDATION SUMMARY
    # =========================================================================

    summary = {
        "model_version": MODEL_VERSION,
        "copilot_version": "v1.0.0",
        "validated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
        "test_rows": split_info[
            "rows"
        ],
        "test_patients": split_info[
            "patients"
        ],
        "test_min_cycle": split_info[
            "min_cycle"
        ],
        "test_max_cycle": split_info[
            "max_cycle"
        ],
        "prediction_population": {
            "rule": "CYCLE > 0",
            "rows": int(
                len(
                    test_df.loc[
                        pd.to_numeric(
                            test_df["CYCLE"],
                            errors="raise",
                        ) > 0
                    ]
                )
            ),
            "patients": int(
                test_df.loc[
                    pd.to_numeric(
                        test_df["CYCLE"],
                        errors="raise",
                    ) > 0
                ]["USUBJID"].nunique()
            ),
        },
        "endpoint_validations": summaries,
        "end_to_end_patient_example": {
            "patient_id": patient_id,
            "cycle": cycle,
            "overall_risk_level": (
                assessment[
                    "overall_risk_level"
                ]
            ),
            "review_status": (
                assessment[
                    "review_status"
                ]
            ),
            "fda_human_review_required": (
                assessment[
                    "fda_label_decision"
                ][
                    "human_review_required"
                ]
            ),
            "shap_endpoints": list(
                assessment[
                    "patient_shap"
                ].keys()
            ),
        },
        "status": "PASS",
    }

    # =========================================================================
    # SAVE JSON SUMMARY
    # =========================================================================

    summary_path = (
        REPORT_ROOT
        / "full_validation_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # SAVE ENDPOINT SUMMARY CSV
    # =========================================================================

    endpoint_summary_path = (
        REPORT_ROOT
        / "endpoint_validation_summary.csv"
    )

    pd.DataFrame(
        summaries
    ).to_csv(
        endpoint_summary_path,
        index=False,
    )

    # =========================================================================
    # FINAL PASS
    # =========================================================================

    print()
    print("=" * 80)
    print("RISK COPILOT FULL VALIDATION PASSED")
    print("=" * 80)

    print(
        f"Summary -> {summary_path}"
    )

    print(
        f"Patient example -> "
        f"{patient_example_path}"
    )

    print(
        f"Endpoint summary -> "
        f"{endpoint_summary_path}"
    )


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    run_full_validation()
