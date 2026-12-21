## Portfolio release candidate (frozen model v1.3.0)

- Typed API visit contract and explicit prediction cutoff; rejection of invalid/unsupported histories.
- Preserve observed clinical missingness and consistent platelet units in label context.
- Deterministic discontinuation signal escalates to required review; no change to ML parameters or treatment execution.
- Check recorded frozen artifact hashes before loading models.
- Add reproducible dependency specification, CI, technical documentation and release evidence.
- Correct retrospective MLflow logging to capture saved hyperparameters and nested evaluation metrics.

Historical model v1.3.0 artifacts are unchanged. No model retraining or new clinical validation is claimed.

