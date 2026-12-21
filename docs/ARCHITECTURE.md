# Architecture

Offline: simulator → SDTM-inspired export → ADaM-inspired analysis → longitudinal master → observed targets → grouped split → train-only imputation and feature engineering → grouped model selection → frozen model → calibration, threshold and uncertainty → locked TEST evaluation.

Online: HTTP JSON → Pydantic validation → normalized DataFrame sorted by visit → frozen clinical preparation and feature order → fitted preprocessor → XGBoost → calibrated probabilities and threshold → conformal set → endpoint assessment → observed clinical context and deterministic rule engine → typed API response. Clinical label rules use measured current values, including explicit missingness. They do not use imputed values as measurements.

Model artifact integrity is checked against the historical manifest before API startup. The API service is local and educational. No authentication, production monitoring, validated out-of-distribution mechanism or deployed clinical infrastructure is provided.


