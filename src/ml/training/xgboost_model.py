from datetime import datetime
from pathlib import Path
import json

import joblib
import sklearn
import xgboost as xgb
from src.utils.constants import DEFAULT_THRESHOLD



def compute_scale_pos_weight(
    y_train,
):
    """
    Compute class imbalance weight
    for binary XGBoost.
    """

    positives = y_train.sum()

    negatives = len(y_train) - positives

    if positives == 0:

        return 1.0

    return negatives / positives

def build_xgboost_model(
    scale_pos_weight,
):
    """
    Build baseline
    XGBoost classifier.
    """

    model = xgb.XGBClassifier(

        objective="binary:logistic",

        eval_metric="logloss",

        learning_rate=0.05,

        n_estimators=300,

        max_depth=4,

        min_child_weight=5,

        gamma=0,

        subsample=0.8,

        colsample_bytree=0.8,

        reg_alpha=0,

        reg_lambda=1,

        scale_pos_weight=scale_pos_weight,

        random_state=42,

        n_jobs=-1,

    )

    return model

def train_xgboost_model(
        model,
    X_train,
    y_train,
):
    """
    Train baseline
    XGBoost model.
    """

   

    model.fit(
        X_train,
        y_train,
    )

    return model

def predict_xgboost_probabilities(
    model,
    X,
):

    return model.predict_proba(
        X,
    )[:,1]




def predict_xgboost_classes(
    probabilities,
    threshold=DEFAULT_THRESHOLD,
):

    return (

        probabilities >= threshold

    ).astype(int)

def create_xgboost_metadata(
    target,
    feature_names,
    threshold,
    model,
    version,
):

    return {
        "model_name": "XGBoost",

        "version": version,

        "target": target,

        "training_date": datetime.utcnow().isoformat(),

        "n_features": len(feature_names),

        "feature_names": feature_names,

        "threshold": threshold,

        "random_state": 42,

        "booster": model.get_params()["booster"],

        "objective": model.get_params()["objective"],

        "learning_rate": model.get_params()["learning_rate"],

        "max_depth": model.get_params()["max_depth"],

        "subsample": model.get_params()["subsample"],

        "colsample_bytree": model.get_params()["colsample_bytree"],

        "n_estimators": model.get_params()["n_estimators"],

        "xgboost_version": xgb.__version__,

        "training_dataset": "train.csv",

        "training_dataset_version": version,

        "preprocessor": "preprocessor.joblib",

        "calibration": None,

        "conformal": None,

        "best_hyperparameters": None,

        "git_commit": None,
    }

