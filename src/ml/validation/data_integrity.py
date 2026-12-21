"""Release-level validation of the final ML datasets."""

import hashlib
import json

import pandas as pd

from src.utils.config import (
    ML_DATA,
    DATA_QUALITY_REPORTS,
)

from src.utils.constants import PREDICTION_TARGET_COLUMNS

from src.ml.feature_selection.policy import (
    APPROVED_PREDICTORS,
)


FILES = {
    "TRAIN": "train_final.csv",
    "CALIBRATION": "calibration_final.csv",
    "TEST": "test_final.csv",
}


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def validate_final_data():

    manifest_path = ML_DATA / "split_manifest.csv"

    manifest = pd.read_csv(manifest_path)

    required_manifest = {"USUBJID", "SPLIT"}

    if not required_manifest.issubset(manifest.columns):
        raise ValueError("Invalid split manifest")

    if manifest["USUBJID"].isna().any():
        raise ValueError("Missing manifest identifiers")

    if manifest["USUBJID"].duplicated().any():
        raise ValueError("Duplicate manifest patients")

    if not manifest["SPLIT"].isin(FILES).all():
        raise ValueError("Unknown split assignment")

    manifest_sets = {
        name: set(
            manifest.loc[
                manifest["SPLIT"] == name,
                "USUBJID",
            ]
        )
        for name in FILES
    }

    datasets = {}
    hashes = {}

    for name, filename in FILES.items():

        path = ML_DATA / filename

        df = pd.read_csv(path)

        required = {
            "USUBJID",
            "CYCLE",
            "TARGET_CYCLE",
            *PREDICTION_TARGET_COLUMNS,
            *APPROVED_PREDICTORS,
        }

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}: missing columns: {sorted(missing)}"
            )

        if df.empty:
            raise ValueError(f"{name}: empty dataset")

        if df["USUBJID"].isna().any():
            raise ValueError(f"{name}: missing identifiers")

        if df.duplicated(["USUBJID", "CYCLE"]).any():
            raise ValueError(f"{name}: duplicate observations")

        if df[["CYCLE", "TARGET_CYCLE"]].isna().any().any():
            raise ValueError(f"{name}: missing cycle identifiers")

        if not df["TARGET_CYCLE"].eq(df["CYCLE"] + 1).all():
            raise ValueError(
                f"{name}: target-cycle mismatch"
            )

        actual_patients = set(df["USUBJID"])

        if actual_patients != manifest_sets[name]:
            raise ValueError(
                f"{name}: dataset and split manifest disagree"
            )

        for target in PREDICTION_TARGET_COLUMNS:
            if not df[target].isin([0, 1]).all():
                raise ValueError(
                    f"{name}: invalid target {target}"
                )

        if df[list(APPROVED_PREDICTORS)].isna().all().any():
            raise ValueError(
                f"{name}: a predictor is entirely missing"
            )

        datasets[name] = df
        hashes[name] = file_hash(path)

    expected_schema = datasets["TRAIN"].columns.tolist()

    for name, df in datasets.items():
        if df.columns.tolist() != expected_schema:
            raise ValueError(
                f"{name}: inconsistent final schema"
            )

    names = list(datasets)

    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = (
                set(datasets[left]["USUBJID"])
                & set(datasets[right]["USUBJID"])
            )

            if overlap:
                raise ValueError(
                    f"Patient overlap: {left} and {right}"
                )

    summary = {
        "status": "PASS",
        "source_features": len(APPROVED_PREDICTORS),
        "splits": {},
    }

    for name, df in datasets.items():

        summary["splits"][name] = {
            "rows": len(df),
            "patients": int(df["USUBJID"].nunique()),
            "sha256": hashes[name],
            "targets": {
                target: {
                    "positive_rows": int(df[target].sum()),
                    "positive_patients": int(
                        df.groupby("USUBJID")[target]
                        .max()
                        .sum()
                    ),
                    "prevalence": float(df[target].mean()),
                }
                for target in PREDICTION_TARGET_COLUMNS
            },
        }

    DATA_QUALITY_REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        DATA_QUALITY_REPORTS
        / "final_data_validation.json"
    )

    output.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    schema = pd.DataFrame({
        "POSITION": range(len(expected_schema)),
        "VARIABLE": expected_schema,
        "DTYPE": [
            str(datasets["TRAIN"][col].dtype)
            for col in expected_schema
        ],
        "IS_PREDICTOR": [
            col in APPROVED_PREDICTORS
            for col in expected_schema
        ],
    })

    schema.to_csv(
        DATA_QUALITY_REPORTS / "final_schema.csv",
        index=False,
    )

    print("FINAL DATA VALIDATION PASSED")
    print(f"Approved predictors: {len(APPROVED_PREDICTORS)}")

    for name, details in summary["splits"].items():
        print(
            f"{name}: {details['rows']:,} observations, "
            f"{details['patients']} patients"
        )

    return summary


if __name__ == "__main__":
    validate_final_data()




