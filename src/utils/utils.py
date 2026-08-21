import joblib

def save_preprocessor(

    preprocessor,

    path,

):

    joblib.dump(

        preprocessor,

        path,

    )
def load_preprocessor(

    path,

):

    return joblib.load(

        path,

    )
