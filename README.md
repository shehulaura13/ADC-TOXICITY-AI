# ADC Toxicity Risk Copilot

AI-assisted machine learning research portfolio by Laura Shehaj, pharmacist (MSc Pharmacy). The project explores next-visit grade ≥3 toxicity prediction for trastuzumab emtansine (T-DM1) using a semi-mechanistic simulated cohort of HER2-positive metastatic breast cancer, inspired by the historical EMILIA phase III trial. The data are entirely synthetic. This is an educational demonstration, with no clinical deployment or regulatory approval.

## Research question

Given the observed history of a patient on T-DM1 through visit t, estimate the risk of severe toxicity at the next eligible observed visit. Delayed visits are included in the visit index. The four binary endpoints are any severe AE, neutropenia, thrombocytopenia and transaminase-related liver toxicity. Predictions are combined with conformal uncertainty, explanatory signals and a simplified deterministic label-rule layer for review.

## Pipeline

```mermaid
flowchart TD
 A[Simulated clinical visits] --> B[SDTM-inspired domains]
 B --> C[ADaM-inspired domains]
 C --> D[Longitudinal ML dataset and temporal targets]
 D --> E[Patient-level TRAIN / CAL / TEST split]
 E --> F[Grouped development CV and feature preprocessing]
 F --> G[Refit XGBoost on TRAIN]
 G --> H[CAL: probability calibration, threshold, conformal]
 H --> I[Locked TEST evaluation]
 I --> J[Frozen model artifacts]
 J --> K[FastAPI and RiskCopilot]
```

## Frozen synthetic results

| Endpoint | TEST positives | AP | ROC AUC | Brier | Recall | Precision | Conformal coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Any grade ≥3 | 85 | 0.958 | 0.997 | 0.0059 | 0.835 | 0.934 | 0.890 |
| Neutropenia | 8 | 0.970 | 1.000* | 0.0012 | 0.625 | 1.000 | 0.906 |
| Thrombocytopenia | 56 | 0.985 | 1.000* | 0.0031 | 0.857 | 1.000 | 0.860 |
| Liver toxicity | 23 | 0.885 | 0.999 | 0.0030 | 0.783 | 0.783 | 0.895 |

* Rounded to three decimals. Source: `reports/final_test/<endpoint>/metrics.json`; TEST comprises 150 synthetic patients and 2,308 eligible visit rows. These metrics describe synthetic generalization only and are likely optimistic because the simulator follows deliberately structured toxicity mechanisms. Neutropenia has eight positive visits in two patients. Nominal 90% conformal coverage is approximate for correlated longitudinal visits.

## Run the frozen demonstration

Requires Python 3.12; use a clean virtual environment. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install pytest==9.2.0 httpx==0.28.1
python -m src.ml.validation.release_manifest
python -m src.ml.validation.data_integrity
python -m pytest -q tests src/ml/fda/test_label_engine.py
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` and use `tests/fixtures/patient_history.json` as the `/predict` example. Submit the complete consecutive history through the desired prediction visit. The service checks the frozen artifact hashes before loading them. Keep this API local for the demonstration.

Optional complete regression replay: `python -m src.ml.validation.risk_copilot_validation`.

Optional tracking: install `mlflow==3.18.2`, run `python -m src.ml.tracking.log_release`, then `mlflow ui --backend-store-uri sqlite:///mlflow.db`. This logs the previously fitted artifacts and metrics, rather than training or registering a new model.

## Documentation

- [Simulator design and limitations](docs/SIMULATOR.md)
- [Data card](docs/DATA_CARD.md)
- [Model card](docs/MODEL_CARD.md)
- [API contract](docs/API_CONTRACT.md) and [field specification](docs/api_input_contract.csv)
- [Architecture](docs/ARCHITECTURE.md)
- [Validation and release](docs/VALIDATION_RELEASE.md)
- [Changelog](CHANGELOG.md)

## Authorship and scope

Laura Shehaj developed this learning portfolio through iterative programming, clinical reasoning, review of the simulation assumptions, and AI-assisted coding and documentation. Exact provenance of all illustrative equations and heuristic coefficients was not retained. The clinical literature references provide context for the simulation design, and no independent reproduction of a published PK/PD model is claimed. No real patient data were used.


