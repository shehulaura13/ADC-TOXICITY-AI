from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


# =============================================================================
# FILE HASHING
# =============================================================================

def sha256_file(path: Path) -> str:
    """
    Calculate SHA-256 for an artifact.

    SHA-256 provides an integrity fingerprint for the exact file
    that was included in the model package.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Cannot hash missing file: {path}"
        )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =============================================================================
# GIT PROVENANCE
# =============================================================================

def get_git_commit(project_root: Path) -> str | None:
    """
    Return the current Git commit SHA.

    Returns None when the project is not inside a Git repository.
    """

    try:

        result = subprocess.run(
            [
                "git",
                "-C",
                str(project_root),
                "rev-parse",
                "HEAD",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return result.stdout.strip()

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):

        return None


def get_git_dirty_state(project_root: Path) -> bool | None:
    """
    Determine whether the Git working tree contains
    uncommitted changes.
    """

    try:

        result = subprocess.run(
            [
                "git",
                "-C",
                str(project_root),
                "status",
                "--porcelain",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return bool(result.stdout.strip())

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):

        return None


# =============================================================================
# SOFTWARE PROVENANCE
# =============================================================================

def get_package_version(package_name: str) -> str | None:
    """
    Return installed package version.

    Returns None when the package is not installed.
    """

    try:
        return version(package_name)

    except PackageNotFoundError:
        return None


def get_environment_provenance() -> dict[str, Any]:
    """
    Capture the software environment used to create the manifest.
    """

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "joblib",
        "scipy",
        "shap",
        "fastapi",
        "pydantic",
        "mlflow",
        "mapie",
    ]

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": {
            package: get_package_version(package)
            for package in packages
        },
    }


# =============================================================================
# ARTIFACT DESCRIPTION
# =============================================================================

def describe_artifact(
    path: Path,
    project_root: Path,
) -> dict[str, Any]:
    """
    Describe one model artifact.

    The manifest stores the relative path and SHA-256 integrity hash.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Required artifact not found: {path}"
        )

    return {
        "path": str(
            path.relative_to(project_root)
        ).replace("\\", "/"),

        "sha256": sha256_file(path),

        "size_bytes": path.stat().st_size,
    }


# =============================================================================
# MODEL METADATA
# =============================================================================

def load_json(path: Path) -> dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# =============================================================================
# BUILD TARGET MANIFEST
# =============================================================================

def build_target_manifest(
    target: str,
    model_dir: Path,
    project_root: Path,
) -> dict[str, Any]:
    """
    Build provenance information for one toxicity endpoint.
    """

    metadata_path = (
        model_dir
        / "metadata.json"
    )

    metadata = load_json(
        metadata_path
    )

    required_artifacts = [
        "model.joblib",
        "preprocessor.joblib",
        "calibrator.joblib",
        "threshold.joblib",
        "processed_feature_names.csv",
        "source_feature_names.csv",
        "metadata.json",
    ]

    artifacts = {}

    for filename in required_artifacts:

        path = (
            model_dir
            / filename
        )

        artifacts[filename] = describe_artifact(
            path=path,
            project_root=project_root,
        )

    return {
        "target": target,

        "model_family": "XGBoost",

        "task": "binary_classification",

        "model_status": (
            "frozen_pre_conformal"
        ),

        "metadata": metadata,

        "artifacts": artifacts,
    }


# =============================================================================
# BUILD COMPLETE MODEL MANIFEST
# =============================================================================

def build_model_manifest(
    project_root: Path,
    model_version: str,
    targets: list[str],
) -> dict[str, Any]:
    """
    Build the canonical model-package manifest.

    This function does not modify the trained models.
    It records their identity and provenance.
    """

    model_root = (
        project_root
        / "models"
        / model_version
    )

    if not model_root.exists():

        raise FileNotFoundError(
            f"Model version directory not found:\n"
            f"{model_root}"
        )

    # -------------------------------------------------------------------------
    # Dataset provenance
    # -------------------------------------------------------------------------

    data_root = (
        project_root
        / "data"
        / "ml"
    )

    datasets = {}

    for filename in [
        "train_final.csv",
        "calibration_final.csv",
        "test_final.csv",
    ]:

        path = data_root / filename

        if path.exists():

            datasets[filename] = (
                describe_artifact(
                    path=path,
                    project_root=project_root,
                )
            )

    # -------------------------------------------------------------------------
    # Target models
    # -------------------------------------------------------------------------

    target_manifests = {}

    for target in targets:

        model_dir = (
            model_root
            / target
            / "xgboost"
        )

        target_manifests[target] = (
            build_target_manifest(
                target=target,
                model_dir=model_dir,
                project_root=project_root,
            )
        )

    # -------------------------------------------------------------------------
    # Git provenance
    # -------------------------------------------------------------------------

    git_commit = get_git_commit(
        project_root
    )

    git_dirty = get_git_dirty_state(
        project_root
    )

    # -------------------------------------------------------------------------
    # Complete manifest
    # -------------------------------------------------------------------------

    manifest = {

        "manifest_schema_version": "1.0",

        "model_package": {
            "name": "ADC Toxicity Risk Model",
            "version": model_version,

            "status": (
                "frozen_pre_conformal"
            ),

            "task": (
                "next_cycle_grade_3_plus_toxicity"
            ),

            "population": (
                "patient_cycle_level"
            ),

            "data_type": (
                "simulated_clinical_trial_data"
            ),

            "intended_use": (
                "research_and_demonstration"
            ),

            "clinical_use": False,
        },

        "endpoints": targets,

        "datasets": datasets,

        "targets": target_manifests,

        "software_environment": (
            get_environment_provenance()
        ),

        "source_provenance": {

            "git_commit": git_commit,

            "git_worktree_dirty": git_dirty,
        },

        "reproducibility": {

            "random_state": 42,

            "preprocessing_fit_scope": (
                "TRAIN_ONLY"
            ),

            "test_set_usage": (
                "LOCKED_FINAL_EVALUATION_ONLY"
            ),

            "threshold_status": (
                "EXISTING_CALIBRATION_BASED"
            ),

            "conformal_status": (
                "NOT_YET_IMPLEMENTED"
            ),
        },

        "uncertainty_and_postprocessing": {

            "probability_calibration": (
                "existing_calibrator"
            ),

            "conformal_prediction": {
                "status": "not_implemented",
                "method": None,
                "coverage_level": None,
                "conformalization_dataset": None,
            },
        },

        "validation": {

            "patient_level_split": True,

            "train_calibration_test_disjoint": True,

            "locked_test_evaluation": True,

            "final_validation_status": (
                "pre_conformal"
            ),
        },

        "simulation_and_data_limitations": {

            "measurement_noise": True,

            "unmeasured_confounding": True,

            "inter_patient_heterogeneity": True,

            "visit_timing_variation": True,

            "missing_assessments": True,

            "dose_deviations": True,

            "concomitant_medications": True,

            "acute_illness": True,

            "lab_timing_differences": True,

            "documentation_noise": True,

            "patient_specific_sensitivity": True,

            "toxicity_burden": True,

            "regeneration_rate_variability": True,

        },

        "generated_at_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
    }

    return manifest


# =============================================================================
# SAVE MANIFEST
# =============================================================================

def save_manifest(
    manifest: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Save manifest as formatted JSON.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            sort_keys=False,
        )

    print(
        f"Model manifest saved -> {output_path}"
    )
