# API input contract

ADC Toxicity Risk Copilot v1.3.0 — synthetic research demonstration.

## Prediction request

POST /predict accepts one patient_id, history (a list of observed visits from baseline through the current visit), and optional include_shap. The sample payload is in tests/fixtures/patient_history.json.

HistoryVisit has 44 fields (40 required and 4 optional). The machine-readable field contract is api_input_contract.csv, derived from the Pydantic schema. The live OpenAPI schema is the authoritative interface specification. JSON object field order is irrelevant.

The frozen model receives 76 approved predictors after clinical imputation and deterministic feature engineering. It receives 87 processed features after the fitted preprocessor. The API supplies 32 direct predictors, six inputs for historical toxicity features, two ongoing-treatment scope checks, an optional row identifier, and three optional label-context fields. Model input order is controlled by the frozen source feature schema and fitted preprocessor.

- Supply every required field. For a nullable laboratory value or ECOG observation, supply explicit null when unavailable. The frozen training-only imputation procedure handles these columns.
- Each visit contains its own administered dose, treatment flags, AE count (all grades), maximum AE grade and toxicity flags. The entire history stops at the prediction visit. Do not supply cumulative counts or future values for these per-visit fields.
- Supply documented adverse-event grades and counts as integer values. Zero means documented absence; unknown AE history is outside the supported contract. A visit with two recorded events of grades 1 and 3 has N_AE=2 and MAX_CTCAE=3. The consistency check requires both to be zero together or both to be positive. Do not supply future targets, target eligibility, or engineered quantities such as cumulative dose.
- The eight nullable longitudinal labs have a training-fitted imputation path (within-patient forward-fill, then TRAIN median fallback). A missing ECOG category uses the TRAIN mode. HGB and baseline measurements are required as a conservative interface choice; extending their missingness support would require additional validation.
- The numeric binary fields use integers 0 and 1, matching the frozen dataset. Optional clinical context fields use JSON true, false, or null for present, absent, or unknown respectively. The optional include_shap defaults to false.
- Use the units shown in the CSV. Platelets and ANC use 10^9/L. Baseline age and other baseline characteristics are repeated consistently across visits.
- Provide consecutive unique visit indices from baseline (0) through the current visit, including delays. The API sorts them by index. The largest CYCLE in the supplied history is the prediction cutoff. For a prediction at cycle 3, send only cycles 0, 1, 2 and 3. Histories missing baseline or whole intervening visits are unsupported because cumulative dose, lagged labs and toxicity history depend on these observations. Do not renumber or fabricate missing visits.
- If USUBJID is present on a visit, it must match patient_id.
- Administered dose and treatment flags must agree. A delay records zero administered dose. Completed or discontinued histories are outside this model's prediction population.

The API enforces structural, finite-number, nonnegative laboratory, LVEF percentage, and categorical constraints. The age range 18–120 is an adult data-entry bound. These constraints are engineering choices for this educational interface. They allow severe current toxicity and are independent of the simulator's baseline eligibility criteria. Extreme or unfamiliar values may be outside the training distribution; this project has no validated out-of-distribution detection. Category values match the synthetic training schema. The fixed ULN values and dose-history representation are limitations of the frozen model.

## Inference and label context

Pydantic validation precedes inference. FastAPI returns HTTP 422 when a request violates the contract. RiskCopilotEngine receives a normalized dataframe, performs frozen imputation and feature engineering, selects the saved feature order, and applies the fitted preprocessor, models, calibrators, thresholds and conformal artifacts.

The simplified label-rule layer evaluates current observed laboratory data. The clinical context retains nulls for missing current measurements even when the model imputes those values. Platelet conversion is always 10^9/L to counts/mm^3 by multiplying by 1000. CHF and NRH context fields are accepted but the current rule registry has no dedicated rules for them. Confirmed DILI is optional; unknown remains null. A deterministic DISCONTINUE action sets the review status to REVIEW_REQUIRED independently of the ML probabilities; the system does not execute treatment orders.

The API uses typed response structures drawn from existing Risk Copilot and label decision dataclasses. Patient-level SHAP output remains an optional dictionary. Patient identifiers are excluded from the application's prediction logs and internal failures return a generic HTTP 500.

## Compatibility and limitations

This is a stricter API contract. Existing callers that submit full observed CSV rows must project them onto HistoryVisit fields, convert count/flag values such as 0.0 to integers and express missing nullable values as JSON null. No changes to the frozen model artifacts are required.

The project is AI-assisted, uses synthetic semi-mechanistic data, and is for research and demonstration only. The deterministic label rules are incomplete educational approximations. Their outputs do not establish clinical validity.


