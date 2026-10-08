from pathlib import Path

from src.ml.governance.model_manifest import (
    build_model_manifest,
    save_manifest,
)
from src.utils.config import MODEL_VERSION


# =============================================================================
# PROJECT CONFIGURATION
# =============================================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)



TARGETS = [
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]


# =============================================================================
# MAIN
# =============================================================================

def main():

    manifest = build_model_manifest(
        project_root=PROJECT_ROOT,
        model_version=MODEL_VERSION,
        targets=TARGETS,
    )

    output_path = (
        PROJECT_ROOT
        / "models"
        / MODEL_VERSION
        / "manifest.json"
    )

    save_manifest(
        manifest=manifest,
        output_path=output_path,
    )

    print()
    print("=" * 80)
    print("MODEL MANIFEST GENERATED")
    print("=" * 80)

    print(
        f"Model version : {MODEL_VERSION}"
    )

    print(
        f"Targets       : {len(TARGETS)}"
    )

    print(
        f"Manifest      : {output_path}"
    )


if __name__ == "__main__":
    main()
