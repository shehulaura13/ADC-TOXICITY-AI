import numpy as np
import pandas as pd

from src.utils.constants import (
    ALT_ULN,
    AST_ULN,
    ALP_ULN,
    BILI_ULN,
)


def build_clinical_scores(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    # ========================================================
    # Laboratory / ULN ratios
    # ========================================================

    df["ALT_ULN"] = df["ALT"] / ALT_ULN

    df["AST_ULN"] = df["AST"] / AST_ULN

    df["ALP_ULN"] = df["ALP"] / ALP_ULN

    df["BILI_ULN"] = df["BILI"] / BILI_ULN

    # ========================================================
    # De Ritis ratio
    # ========================================================

    df["DE_RITIS"] = (
        df["AST"]
        / df["ALT"].replace(0, np.nan)
    )

    # ========================================================
    # Platelet / albumin ratio
    # ========================================================

    df["PLAT_ALB_RATIO"] = (
        df["PLAT"]
        / df["ALB"].replace(0, np.nan)
    )

    # ========================================================
    # ANC / albumin ratio
    # ========================================================

    df["ANC_ALB_RATIO"] = (
        df["ANC"]
        / df["ALB"].replace(0, np.nan)
    )

    # ========================================================
    # ALBI
    # ========================================================

    bilirubin_umol = df["BILI"] * 17.1

    safe_bilirubin = bilirubin_umol.replace(
        0,
        np.nan,
    )

    df["ALBI"] = (
        np.log10(safe_bilirubin) * 0.66
        - 0.085 * df["ALB"]
    )

    # ========================================================
    # APRI
    # ========================================================

    df["APRI"] = (
        (df["AST"] / AST_ULN) * 100
        / df["PLAT"].replace(0, np.nan)
    )

    # ========================================================
    # FIB-4
    # ========================================================

    df["FIB4"] = (
        df["AGE"] * df["AST"]
        /
        (
            df["PLAT"].replace(0, np.nan)
            *
            np.sqrt(
                df["ALT"].replace(0, np.nan)
            )
        )
    )

    # ========================================================
    # Clinical flags
    # ========================================================

    df["LOW_ALB"] = (
        df["ALB"] < 3.5
    ).astype(int)

    df["HIGH_BILI"] = (
        df["BILI"] > BILI_ULN
    ).astype(int)

    df["ALT_GT3ULN"] = (
        df["ALT_ULN"] >= 3
    ).astype(int)

    df["AST_GT3ULN"] = (
        df["AST_ULN"] >= 3
    ).astype(int)

    return df




