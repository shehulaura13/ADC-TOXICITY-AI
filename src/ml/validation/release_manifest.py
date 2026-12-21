"""Verify the frozen model package and inventory the portfolio release."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from src.utils.config import MODEL_VERSION, PROJECT_ROOT, REPORTS_DIR
from src.utils.constants import PREDICTION_TARGET_COLUMNS

FROZEN_MANIFEST = REPORTS_DIR / "release" / "release_manifest.json"
PORTFOLIO_MANIFEST = REPORTS_DIR / "release" / "portfolio_manifest.json"
ARTIFACT_NAMES = {
    "model.joblib", "preprocessor.joblib", "calibrator.joblib",
    "threshold.joblib", "conformal.joblib", "clinical_imputation.json",
    "metadata.json", "source_feature_names.csv", "processed_feature_names.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_manifest(root: Path = PROJECT_ROOT) -> int:
    manifest = json.loads((root / FROZEN_MANIFEST.relative_to(PROJECT_ROOT)).read_text(encoding="utf-8"))
    if manifest["model_version"] != MODEL_VERSION:
        raise ValueError("Frozen manifest model version mismatch")
    expected = {
        f"models/{MODEL_VERSION}/{target}/xgboost/{name}"
        for target in PREDICTION_TARGET_COLUMNS for name in ARTIFACT_NAMES
    }
    entries = manifest["artifacts"]
    paths = [entry["path"].replace("\\", "/") for entry in entries]
    if len(paths) != len(expected) or set(paths) != expected:
        raise ValueError("Frozen artifact inventory mismatch")
    for entry, name in zip(entries, paths):
        path = root / name
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Frozen artifact verification failed: {name}")
    return len(entries)


def git_info() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    if commit.returncode:
        return {"git_commit": None, "git_dirty": None}
    status = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    return {"git_commit": commit.stdout.strip(), "git_dirty": bool(status.stdout.strip())}


def build_portfolio_manifest() -> Path:
    count = verify_frozen_manifest()
    paths = {FROZEN_MANIFEST}
    for directory in ("src", "SIMULATED_DATASET", "tests", "docs", "models", "data", ".github", "reports"):
        paths.update(p for p in (PROJECT_ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p != PORTFOLIO_MANIFEST)
    for name in ("README.md", "CHANGELOG.md", "LICENSE", "requirements.txt", "requirements-dev.txt", "requirements-lock.txt", "Dockerfile", ".gitignore", ".dockerignore", ".gitattributes"):
        path = PROJECT_ROOT / name
        if path.is_file():
            paths.add(path)
    report = {
        "model_version": MODEL_VERSION,
        "purpose": "Synthetic research demonstration inventory",
        "frozen_artifacts_verified": count,
        "source_snapshot": git_info(),
        "docker_image_digest": None,
        "signature": None,
        "files": [{"path": p.relative_to(PROJECT_ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(paths)],
    }
    PORTFOLIO_MANIFEST.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return PORTFOLIO_MANIFEST


def verify_portfolio_manifest() -> int:
    report = json.loads(PORTFOLIO_MANIFEST.read_text(encoding="utf-8"))
    if report["model_version"] != MODEL_VERSION:
        raise ValueError("Portfolio manifest version mismatch")
    seen = set()
    for entry in report["files"]:
        name = entry["path"]
        path = (PROJECT_ROOT / name).resolve()
        if not path.is_relative_to(PROJECT_ROOT) or name in seen:
            raise ValueError(f"Invalid portfolio manifest path: {name}")
        seen.add(name)
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Portfolio file verification failed: {name}")
    return len(seen)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-portfolio", action="store_true", help="Verify the recorded release snapshot")
    modes.add_argument("--build", action="store_true", help="Create a snapshot inventory without replacing frozen evidence")
    args = parser.parse_args()
    if args.build:
        print(build_portfolio_manifest())
    elif args.verify_portfolio:
        print(f"Verified {verify_portfolio_manifest()} portfolio files")
    else:
        print(f"Verified {verify_frozen_manifest()} frozen artifacts")


if __name__ == "__main__":
    main()

