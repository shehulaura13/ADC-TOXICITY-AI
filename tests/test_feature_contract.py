"""Test approved predictor selection and preprocessing."""

import pandas as pd
import pytest

from src.ml.feature_selection.policy import (
    APPROVED_PREDICTORS,
)

from src.ml.training.preprocessing import (
    prepare_clinical_features,
    fit_transform_train,
    transform_holdout,
)


def make_test_features():

    row = {}

    for column in APPROVED_PREDICTORS:

        if column in {"SEX", "RACE"}:
            row[column] = "UNKNOWN"

        else:
            row[column] = 1.0

    return pd.DataFrame([row, row.copy()])


def test_approved_feature_order():

    df = make_test_features()

    X = prepare_clinical_features(df)

    assert X.columns.tolist() == list(APPROVED_PREDICTORS)


def test_unknown_feature_is_rejected():

    df = make_test_features()
    df["FUTURE_TOXICITY"] = 1

    with pytest.raises(ValueError):
        prepare_clinical_features(df)


@pytest.mark.parametrize(
    "model_type",
    ["xgboost", "logistic"],
)
def test_preprocessing_contract(model_type):

    train = make_test_features()

    preprocessor, transformed, _, _ = fit_transform_train(
        train,
        model_type,
    )

    holdout = transform_holdout(
        preprocessor,
        train.copy(),
    )

    assert transformed.shape == holdout.shape

    assert transformed.shape[0] == len(train)


