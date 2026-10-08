from pathlib import Path
import joblib
from datetime import datetime
import json
import sklearn
from sklearn.linear_model import LogisticRegression
from src.utils.constants import DEFAULT_THRESHOLD





def build_logistic_model():

    """
    Build baseline Logistic Regression classifier.

    """

    model = LogisticRegression(

        penalty="l2",

        solver="liblinear",

        class_weight="balanced",

        random_state=42,

        max_iter=1000,

    )

    return model

def train_logistic_model(
        model,
    X_train,
    y_train,
):

    model = build_logistic_model()

    model.fit(
        X_train,
        y_train,
    )

    return model

def predict_probabilities(
    model,
    X,
):

    return model.predict_proba(X)[:,1]

def predict_classes(
    probabilities,
    threshold=DEFAULT_THRESHOLD,
):

    return (

        probabilities >= threshold

    ).astype(int)

    

def create_logistic_metadata(
    target,
    feature_names,
    threshold,
    version,
):

    return {

        "model_name":
            "Logistic Regression",

        "version":
            version,

        "target":
            target,

        "training_date":
            datetime.utcnow().isoformat(),

        "n_features":
            len(feature_names),

        "feature_names":
            feature_names,

        "threshold":
            threshold,

        "random_state":
            42,

        "penalty":
            "l2",

        "solver":
            "liblinear",

        "class_weight":
            "balanced",

        "sklearn_version":
            sklearn.__version__,

        "training_dataset":
            "train.csv",

        "training_dataset_version":
            version,

        "preprocessor":
            "preprocessor.joblib",

        "calibration":
            None,

        "conformal":
            None,

        "best_hyperparameters":
            None,

        "git_commit":
            None,

    }


