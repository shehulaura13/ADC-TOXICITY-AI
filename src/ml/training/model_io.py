from datetime import datetime
import joblib
import sklearn
import json

def save_metadata(
    metadata_path,
    metadata,
):

    with open(
        metadata_path,
        "w",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
        )
def load_metadata(
    metadata_path,
):

    with open(
        metadata_path,
        "r",
    ) as f:

        metadata = json.load(f)

    return metadata



def save_model(
    model,
    preprocessor,
    model_dir,
    metadata,
    calibrator = None
):

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        model_dir /
        "model.joblib",
    )

    joblib.dump(
        preprocessor,
        model_dir /
        "preprocessor.joblib",
    )

    if calibrator is not None:

       joblib.dump(

        calibrator,

        model_dir /

        "calibrator.joblib",

    )


    save_metadata(
        metadata_path=
        model_dir /
        "metadata.json",
        metadata = metadata,
    )
def load_model(
    model_dir,
):

    model = joblib.load(

        model_dir /

        "model.joblib"

    )

    preprocessor = joblib.load(

        model_dir /

        "preprocessor.joblib"

    )

    calibrator_path = (
    model_dir /
    "calibrator.joblib"
)

    if calibrator_path.exists():

        calibrator = joblib.load(
            calibrator_path,
        )

    else:

        calibrator = None

    return (
        model,
        preprocessor,
        calibrator,
    )








