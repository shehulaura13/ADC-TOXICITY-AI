from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
)

from xgboost import XGBClassifier

from src.utils.config import (
    ML_DATA,
    REPORTS_DIR,
)

from src.ml.training.population import (
    get_modeling_population,
)

from src.ml.training.preprocessing import (
    split_features_target,
    prepare_clinical_features,
    get_numeric_features,
    get_categorical_features,
    build_preprocessor,
)

from src.ml.training.xgboost_model import (
    compute_scale_pos_weight,
)

from src.utils.config import MODEL_VERSION


# ============================================================
# CONFIG
# ============================================================

TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

RANDOM_STATE = 42

N_SPLITS_DEFAULT = 5
N_SPLITS_RARE = 3

REPORT_DIR = (
    REPORTS_DIR
    / "ablation"
)

TUNING_REPORTS = (
    REPORTS_DIR
    / "hyperparameter_tuning"
)


# ============================================================
# LOAD BEST PARAMETERS
# ============================================================

def load_best_parameters(
    target: str,
) -> dict:

    path = (
        TUNING_REPORTS
        / target
        / "best_parameters.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Best parameter file not found:\n{path}"
        )

    df = pd.read_csv(path)

    if df.empty:

        raise ValueError(
            f"Empty parameter file:\n{path}"
        )

    row = df.iloc[0].to_dict()

    row.pop(
        "Best_CV_PR_AUC",
        None,
    )

    integer_parameters = {
        "n_estimators",
        "max_depth",
        "min_child_weight",
    }

    float_parameters = {
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "gamma",
        "reg_alpha",
        "reg_lambda",
    }

    params = {}

    for key, value in row.items():

        if pd.isna(value):
            continue

        if key in integer_parameters:

            params[key] = int(value)

        elif key in float_parameters:

            params[key] = float(value)

    return params


# ============================================================
# FEATURE GROUP DEFINITIONS
# ============================================================

def history_columns(
    columns,
):

    patterns = [
        r"^PREV_MAX_CTCAE$",
        r"^PREV_N_AE$",
        r"^PREV_(ANY|ANC|PLT|LIVER)_G3$",
        r"^TIME_SINCE_(ANY|ANC|PLT|LIVER)_G3$",
        r"^CONSEC_(ANY|ANC|PLT|LIVER)_G3$",
        r"^N_(ANY|ANC|PLT|LIVER)_G3$",
        r"^(ANY|ANC|PLT|LIVER)_G3_LAST3$",
        r"^EVER_HAD_(ANY|ANC|PLT|LIVER)_G3$",
    ]

    return [
        col
        for col in columns
        if any(
            re.match(
                pattern,
                col,
            )
            for pattern in patterns
        )
    ]


def exposure_columns(
    columns,
):

    exact = {
        "EXDOSE",
        "EXDOSEKG",
        "CUM_DOSE",
        "PREV_CUM_DOSE",
        "DOSE_INTENSITY",
        "PREV_DOSE",
        "DOSE_CHANGE",
        "DOSE_PCT_CHANGE",
        "DOSE_DELAY",
        "PREV_DELAY",
        "N_DELAYS",
        "FULL_DOSE",
    }

    return [
        col
        for col in columns
        if col in exact
    ]


def longitudinal_columns(
    columns,
):

    lab_prefixes = (
        "ALT",
        "AST",
        "ANC",
        "PLAT",
        "ALB",
        "BILI",
        "ALP",
        "LVEF",
    )

    temporal_suffixes = (
        "_PREV",
        "_CHANGE",
        "_PCT_CHANGE",
        "_MIN_3",
        "_MAX_3",
        "_MEAN_3",
    )

    removed = []

    for col in columns:

        if not col.startswith(
            lab_prefixes
        ):

            continue

        if col.endswith(
            temporal_suffixes
        ):

            removed.append(col)

    return removed


def derived_score_columns(
    columns,
):

    exact = {
        "APRI",
        "FIB4",
        "ALBI",
        "DE_RITIS",
        "PLAT_ALB_RATIO",
        "ANC_ALB_RATIO",
    }

    return [
        col
        for col in columns
        if col in exact
    ]


# ============================================================
# ABLATION DEFINITIONS
# ============================================================

def get_ablation_groups(
    columns,
):

    return {
        "FULL_TUNED": [],

        "NO_TOXICITY_HISTORY":
            history_columns(columns),

        "NO_EXPOSURE":
            exposure_columns(columns),

        "NO_LONGITUDINAL_LAB_TRENDS":
            longitudinal_columns(columns),

        "NO_DERIVED_CLINICAL_SCORES":
            derived_score_columns(columns),
    }


# ============================================================
# MODEL
# ============================================================

def build_model(
    params: dict,
    scale_pos_weight: float,
):

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        **params,
    )


# ============================================================
# CV FOLD COUNT
# ============================================================

def choose_n_splits(
    y,
    groups,
):

    positive_patients = (
        pd.DataFrame({
            "y": y,
            "group": groups,
        })
        .loc[
            lambda d: d["y"] == 1,
            "group",
        ]
        .nunique()
    )

    if positive_patients < 3:

        raise ValueError(
            "Not enough positive patients "
            "for grouped CV."
        )

    if positive_patients < 20:

        return N_SPLITS_RARE

    return N_SPLITS_DEFAULT


# ============================================================
# ONE ABLATION
# ============================================================

def evaluate_ablation(
    target: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    experiment_name: str,
    removed_columns: list[str],
    params: dict,
):

    X = X.copy()

    removed_columns = [
        col
        for col in removed_columns
        if col in X.columns
    ]

    if removed_columns:

        X = X.drop(
            columns=removed_columns
        )

    n_splits = choose_n_splits(
        y,
        groups,
    )

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probability = np.full(
        len(y),
        np.nan,
        dtype=float,
    )

    fold_rows = []

    for fold, (
        train_idx,
        valid_idx,
    ) in enumerate(
        cv.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        X_train = X.iloc[
            train_idx
        ].copy()

        X_valid = X.iloc[
            valid_idx
        ].copy()

        y_train = (
            y.iloc[
                train_idx
            ]
            .astype(int)
            .to_numpy()
        )

        y_valid = (
            y.iloc[
                valid_idx
            ]
            .astype(int)
            .to_numpy()
        )

        # ----------------------------------------------------
        # IMPORTANT:
        # learned preprocessing is fitted inside each fold
        # ----------------------------------------------------

        numeric_features = (
            get_numeric_features(
                X_train
            )
        )

        categorical_features = (
            get_categorical_features(
                X_train
            )
        )

        preprocessor = build_preprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            model_type="xgboost",
        )

        X_train_processed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        X_valid_processed = (
            preprocessor.transform(
                X_valid
            )
        )

        scale_pos_weight = (
            compute_scale_pos_weight(
                y_train
            )
        )

        model = build_model(
            params=params,
            scale_pos_weight=scale_pos_weight,
        )

        model.fit(
            X_train_processed,
            y_train,
        )

        probability = (
            model.predict_proba(
                X_valid_processed
            )[:, 1]
        )

        oof_probability[
            valid_idx
        ] = probability

        pr_auc = (
            average_precision_score(
                y_valid,
                probability,
            )
        )

        roc_auc = (
            roc_auc_score(
                y_valid,
                probability,
            )
            if len(
                np.unique(y_valid)
            ) == 2
            else np.nan
        )

        fold_rows.append({
            "Target": target,
            "Experiment": experiment_name,
            "Fold": fold,
            "N": len(valid_idx),
            "Events": int(y_valid.sum()),
            "PR_AUC": pr_auc,
            "ROC_AUC": roc_auc,
            "Removed_Features": len(
                removed_columns
            ),
        })

        print(
            f"{target} | "
            f"{experiment_name} | "
            f"Fold {fold} | "
            f"PR-AUC={pr_auc:.4f}"
        )

    if np.isnan(
        oof_probability
    ).any():

        raise RuntimeError(
            "OOF predictions contain NaN."
        )

    overall_pr_auc = (
        average_precision_score(
            y,
            oof_probability,
        )
    )

    overall_roc_auc = (
        roc_auc_score(
            y,
            oof_probability,
        )
    )

    return {
        "Target": target,
        "Experiment": experiment_name,
        "N": len(y),
        "Positive": int(y.sum()),
        "Prevalence": float(y.mean()),
        "PR_AUC": overall_pr_auc,
        "ROC_AUC": overall_roc_auc,
        "Removed_Features": len(
            removed_columns
        ),
        "Removed_Feature_List": (
            ";".join(
                removed_columns
            )
        ),
        "CV_Folds": n_splits,
    }, fold_rows


# ============================================================
# ONE TARGET
# ============================================================

def run_target(
    target: str,
    train_df: pd.DataFrame,
):

    print()
    print("=" * 80)
    print(
        f"ABLATION | {target}"
    )
    print("=" * 80)

    model_df = (
        get_modeling_population(
            train_df
        )
    )

    X, y = (
        split_features_target(
            model_df,
            target,
        )
    )

    X = prepare_clinical_features(
        X,
        dataset_name="ABLATION",
    )

    y = (
        y.astype(int)
        .reset_index(drop=True)
    )

    groups = (
        model_df["USUBJID"]
        .reset_index(drop=True)
    )

    X = X.reset_index(
        drop=True
    )

    params = load_best_parameters(
        target
    )

    groups_dict = get_ablation_groups(
        list(X.columns)
    )

    summary_rows = []
    fold_rows = []

    for experiment_name, removed in (
        groups_dict.items()
    ):

        summary, folds = (
            evaluate_ablation(
                target=target,
                X=X,
                y=y,
                groups=groups,
                experiment_name=experiment_name,
                removed_columns=removed,
                params=params,
            )
        )

        summary_rows.append(
            summary
        )

        fold_rows.extend(
            folds
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    full_pr_auc = float(
        summary_df.loc[
            summary_df["Experiment"]
            == "FULL_TUNED",
            "PR_AUC",
        ].iloc[0]
    )

    summary_df[
        "Delta_vs_FULL"
    ] = (
        summary_df["PR_AUC"]
        - full_pr_auc
    )

    summary_df[
        "Relative_PR_AUC_Drop"
    ] = np.where(
        full_pr_auc > 0,
        (
            full_pr_auc
            - summary_df["PR_AUC"]
        )
        / full_pr_auc,
        np.nan,
    )

    output_dir = (
        REPORT_DIR
        / target
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_df.to_csv(
        output_dir
        / "ablation_summary.csv",
        index=False,
    )

    pd.DataFrame(
        fold_rows
    ).to_csv(
        output_dir
        / "ablation_folds.csv",
        index=False,
    )

    print()
    print(
        summary_df[
            [
                "Experiment",
                "PR_AUC",
                "ROC_AUC",
                "Delta_vs_FULL",
                "Relative_PR_AUC_Drop",
                "Removed_Features",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    train_df = pd.read_csv(
        ML_DATA
        / "train_final.csv"
    )

    for target in TARGETS:

        run_target(
            target,
            train_df,
        )

    print()
    print("=" * 80)
    print("ABLATION ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()


