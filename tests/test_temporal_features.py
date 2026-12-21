"""Verify that historical toxicity features do not use future data."""

import pandas as pd

from src.ml.features.toxicity import build_toxicity_features


def test_historical_toxicity_features():

    # Three consecutive assessments from one synthetic patient.
    # Severe toxicity occurs at cycle 1.

    df = pd.DataFrame({
        "USUBJID": ["P001"] * 3,
        "CYCLE": [0, 1, 2],
        "ANY_G3": [0, 1, 0],
        "ANC_G3": [0, 0, 0],
        "PLT_G3": [0, 1, 0],
        "LIVER_G3": [0, 0, 0],
        "MAX_CTCAE": [0, 3, 0],
        "N_AE": [0, 1, 0],
    })

    result = build_toxicity_features(df)

    # At baseline there is no prior toxicity.
    assert result.loc[0, "N_ANY_G3"] == 0
    assert result.loc[0, "PREV_ANY_G3"] == 0

    # At cycle 1, the current event must not
    # appear in historical predictors.
    assert result.loc[1, "N_ANY_G3"] == 0
    assert result.loc[1, "PREV_ANY_G3"] == 0

    # By cycle 2, cycle 1 is part of the history.
    assert result.loc[2, "N_ANY_G3"] == 1
    assert result.loc[2, "PREV_ANY_G3"] == 1

    assert result.loc[2, "PREV_MAX_CTCAE"] == 3
    assert result.loc[2, "PREV_N_AE"] == 1


