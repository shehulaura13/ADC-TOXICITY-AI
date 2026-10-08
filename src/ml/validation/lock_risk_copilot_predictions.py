from __future__ import annotations

import shutil
from datetime import datetime, timezone

import pandas as pd

from src.utils.config import ML_DATA
from src.ml.risk.ensemble import RiskCopilotEngine, TARGETS


def main() -> None:
    print("=" * 80)
    print("RISK COPILOT v1.2.0 — LOCK TEST PREDICTIONS")
    print("=" * 80)

    test_path = ML_DATA / "test_final.csv"

    if not test_path.exists():
        raise FileNotFoundError(
            f"Missing test dataset: {test_path}"
        )

    test_df = pd.read_csv(test_path)

    required = {"USUBJID", "CYCLE"}

    missing = required - set(test_df.columns)

    if missing:
        raise AssertionError(
            f"test_final.csv missing required columns: {sorted(missing)}"
        )

    test_df["CYCLE"] = pd.to_numeric(
        test_df["CYCLE"],
        errors="raise",
    ).astype(int)

    # ---------------------------------------------------------------
    # EXACT prediction population
    #
    # Baseline = CYCLE 0
    # Prediction population = post-baseline cycles only
    # ---------------------------------------------------------------

    prediction_input = (
        test_df.loc[test_df["CYCLE"] > 0]
        .copy()
        .reset_index(drop=True)
    )

    print()
    print(f"Test rows              : {len(test_df):,}")
    print(f"Test patients          : {test_df['USUBJID'].nunique():,}")
    print(f"Prediction rows        : {len(prediction_input):,}")
    print(
        f"Prediction patients    : "
        f"{prediction_input['USUBJID'].nunique():,}"
    )
    print(
        f"Prediction cycles      : "
        f"{prediction_input['CYCLE'].min()} -> "
        f"{prediction_input['CYCLE'].max()}"
    )

    assert len(prediction_input) == len(test_df) - test_df["CYCLE"].eq(0).sum()

    assert not prediction_input.duplicated(
        ["USUBJID", "CYCLE"]
    ).any()

    # ---------------------------------------------------------------
    # Initialize frozen engine
    # ---------------------------------------------------------------

    print()
    print("Initializing Risk Copilot engine...")

    engine = RiskCopilotEngine()

    print("PASS: Risk Copilot engine initialized.")

    # ---------------------------------------------------------------
    # Generate and lock predictions for every endpoint
    # ---------------------------------------------------------------

    for target in TARGETS:

        print()
        print("=" * 80)
        print(f"LOCKING {target}")
        print("=" * 80)

        generated = (
            engine.runners[target]
            .predict_batch(prediction_input)
            .reset_index(drop=True)
            .copy()
        )

        # Identity MUST come from the exact input used for prediction.
        generated["USUBJID"] = (
            prediction_input["USUBJID"]
            .astype(str)
            .to_numpy()
        )

        generated["CYCLE"] = (
            prediction_input["CYCLE"]
            .astype(int)
            .to_numpy()
        )

        # -----------------------------------------------------------
        # Structural validation
        # -----------------------------------------------------------

        assert len(generated) == len(prediction_input), (
            f"{target}: generated row count does not match "
            f"prediction input."
        )

        assert not generated.duplicated(
            ["USUBJID", "CYCLE"]
        ).any(), (
            f"{target}: duplicate patient-cycle predictions."
        )

        assert (
            generated["USUBJID"].nunique()
            == prediction_input["USUBJID"].nunique()
        )

        assert (
            generated["CYCLE"].min()
            == prediction_input["CYCLE"].min()
        )

        assert (
            generated["CYCLE"].max()
            == prediction_input["CYCLE"].max()
        )

        # -----------------------------------------------------------
        # Required prediction columns
        # -----------------------------------------------------------

        required_output = {
            "USUBJID",
            "CYCLE",
            "RAW_PROBABILITY",
            "CALIBRATED_PROBABILITY",
            "SELECTED_THRESHOLD",
            "PREDICTED_CLASS",
        }

        missing_output = required_output - set(generated.columns)

        if missing_output:
            raise AssertionError(
                f"{target}: generated predictions missing columns: "
                f"{sorted(missing_output)}"
            )

        # -----------------------------------------------------------
        # Output path
        # -----------------------------------------------------------

        output_dir = (
            ML_DATA
            / "final_test"
            / target
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_dir
            / "final_test_predictions.csv"
        )

        # -----------------------------------------------------------
        # Preserve old artifact before replacing it
        # -----------------------------------------------------------

        if output_path.exists():

            timestamp = datetime.now(
                timezone.utc
            ).strftime("%Y%m%dT%H%M%SZ")

            backup_path = (
                output_dir
                / f"final_test_predictions.stale.{timestamp}.csv"
            )

            shutil.copy2(
                output_path,
                backup_path,
            )

            print(
                f"Previous locked artifact backed up to:\n"
                f"{backup_path}"
            )

        # -----------------------------------------------------------
        # Write new frozen artifact
        # -----------------------------------------------------------

        generated.to_csv(
            output_path,
            index=False,
        )

        print()
        print(f"Rows       : {len(generated):,}")
        print(
            f"Patients   : "
            f"{generated['USUBJID'].nunique():,}"
        )
        print(
            f"Cycles     : "
            f"{generated['CYCLE'].min()} -> "
            f"{generated['CYCLE'].max()}"
        )
        print(f"LOCKED     : {output_path}")

    print()
    print("=" * 80)
    print("ALL RISK COPILOT TEST PREDICTIONS LOCKED")
    print("=" * 80)


if __name__ == "__main__":
    main()
