# Verification and release

This portfolio candidate is an educational software release. Historical model evaluation is preserved. `reports/release/release_manifest.json` is the original frozen artifact inventory; verify it before deserializing joblib files, using only trusted project artifacts.

The commands below verify different claims:

1. `python -m src.ml.validation.release_manifest` checks the 36 file paths, hashes and byte sizes against the original manifest.
2. `python -m src.ml.validation.data_integrity` checks final schema, keys, targets and participant partition separation.
3. `python -m pytest -q tests src/ml/fda/test_label_engine.py` checks feature, API and label behavior, including a locked TEST fixture.
4. `python -m src.ml.validation.risk_copilot_validation` replays the frozen TEST probabilities, classifications, thresholds and conformal states.
5. `python -m src.ml.validation.release_manifest --build` inventories release files, recorded Git state and hashes. Use `python -m src.ml.validation.release_manifest --verify-portfolio` to compare the listed snapshot files with their recorded hashes. The build does not regenerate the original model manifest or sign files. The inventory is unsigned and requires a trusted reference to provide tamper evidence.
6. `python -m src.ml.tracking.log_release` logs the original model packages and evaluation evidence to a local MLflow SQLite store. It is retrospective tracking; no registry or production approval is represented.
7. Docker and hosted CI smoke checks are provided in `.github/workflows/ci.yml`. Validate them on the actual Git repository before declaring the release build verified.

`requirements.txt` contains pinned direct runtime dependencies, `requirements-lock.txt` contains resolved runtime and transitive dependency pins for Python 3.12, and `requirements-dev.txt` lists optional testing and tracking dependencies. The environment was reconstructed to replay the frozen artifacts; the original training environment was not supplied. A clean installation and the Windows environment should be checked before the first public tag. Keep artifact and dataset bytes unchanged across OS checkouts (`.gitattributes`).

No signature, trusted artifact registry, clinical release decision, external model validation or regulatory approval is implied by this evidence. The release decision for this portfolio is educational use only, subject to completing the pending Git/Docker checks.

## Verification outcome (18 December 2026)

- Frozen inventory: 36 artifacts matched; a modified copy of a threshold artifact was rejected.
- Final data validation passed and produced the same report as the uploaded historical result.
- 58 tests passed, with two dependency deprecation warnings.
- Full replay: 2,308 patient-visits and 9,232 endpoint comparisons passed, zero failures.
- Local Uvicorn HTTP smoke passed for health, model information, OpenAPI and prediction.
- Local MLflow tracking completed for four endpoints, each with 10 parameters, 30 numeric metrics and nine model files. See `reports/release/mlflow_tracking_evidence.json`.
- Docker build, hosted GitHub CI, clean Windows installation and source Git release are pending. The owner must confirm the repository license before publication.

Evidence: `reports/release/portfolio_validation.json` and `reports/risk_copilot/validation/validation_summary.json`.


