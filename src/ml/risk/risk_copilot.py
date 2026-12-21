from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.ml.risk.ensemble import (
    RiskCopilotEngine,
    save_assessment,
)


def load_patient_history(
    *,
    input_path: Path,
    patient_id: str,
    cycle: int,
) -> pd.DataFrame:

    if not input_path.exists():
        raise FileNotFoundError(
            input_path
        )

    df = pd.read_csv(
        input_path
    )

    required = {
        "USUBJID",
        "CYCLE",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing)}"
        )

    patient = df.loc[
        df["USUBJID"]
        .astype(str)
        == str(patient_id)
    ].copy()

    if patient.empty:
        raise ValueError(
            f"Patient not found: "
            f"{patient_id}"
        )

    patient[
        "CYCLE"
    ] = pd.to_numeric(
        patient["CYCLE"],
        errors="raise",
    ).astype(int)

    history = patient.loc[
        patient["CYCLE"]
        <= int(cycle)
    ].copy()

    if history.empty:
        raise ValueError(
            f"No history available through "
            f"cycle {cycle}."
        )

    if (
        int(
            history["CYCLE"].max()
        )
        != int(cycle)
    ):
        raise ValueError(
            f"Requested cycle {cycle} "
            "does not exist for this patient."
        )

    return (
        history
        .sort_values("CYCLE")
        .reset_index(drop=True)
    )


def run_risk_copilot(
    *,
    input_path: Path,
    patient_id: str,
    cycle: int,
    include_shap: bool = False,
    save: bool = True,
):

    history = load_patient_history(
        input_path=input_path,
        patient_id=patient_id,
        cycle=cycle,
    )

    engine = RiskCopilotEngine()

    result = engine.assess_history(
        patient_history=history,
        patient_id=patient_id,
        include_shap=(
            include_shap
        ),
    )

    if save:

        output_path = save_assessment(
            result
        )

        result[
            "saved_assessment"
        ] = str(
            output_path
        )

    return result


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen v1.3.0 "
            "ADC toxicity Risk Copilot."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help=(
            "Observed longitudinal dataset "
            "containing the patient history."
        ),
    )

    parser.add_argument(
        "--patient-id",
        required=True,
        help="USUBJID.",
    )

    parser.add_argument(
        "--cycle",
        required=True,
        type=int,
        help=(
            "Current prediction cycle. "
            "Only history through this cycle "
            "is provided to the model."
        ),
    )

    parser.add_argument(
        "--shap",
        action="store_true",
        help=(
            "Include patient-level SHAP "
            "explanations."
        ),
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Do not save the assessment "
            "under reports/risk_copilot."
        ),
    )

    return parser.parse_args()


def main():

    args = parse_args()

    result = run_risk_copilot(
        input_path=args.input,
        patient_id=args.patient_id,
        cycle=args.cycle,
        include_shap=args.shap,
        save=not args.no_save,
    )

    print(
        json.dumps(
            result,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()

