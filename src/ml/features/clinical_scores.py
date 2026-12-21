import pandas as pd

from src.utils.constants import (
    ALT_ULN,
    ALP_ULN,
    AST_ULN,
    BILI_ULN,
)


def build_clinical_scores(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = df.copy()

    required = {
        "ALT",
        "AST",
        "ALP",
        "BILI",
        "ALB",
    }

    missing = required - set(
        result.columns
    )

    if missing:
        raise ValueError(
            "Clinical features missing "
            f"columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # Laboratory values relative to reference ULN
    # --------------------------------------------------------

    result["ALT_ULN"] = (
        result["ALT"]
        / ALT_ULN
    )

    result["AST_ULN"] = (
        result["AST"]
        / AST_ULN
    )

    result["ALP_ULN"] = (
        result["ALP"]
        / ALP_ULN
    )

    result["BILI_ULN"] = (
        result["BILI"]
        / BILI_ULN
    )

    # --------------------------------------------------------
    # Clinically interpretable flags
    # --------------------------------------------------------

    result["LOW_ALB"] = (
        result["ALB"] < 3.5
    ).astype("int8")

    result["HIGH_BILI"] = (
        result["BILI"] > BILI_ULN
    ).astype("int8")

    result["ALT_GT3ULN"] = (
        result["ALT_ULN"] >= 3.0
    ).astype("int8")

    result["AST_GT3ULN"] = (
        result["AST_ULN"] >= 3.0
    ).astype("int8")

    return result





