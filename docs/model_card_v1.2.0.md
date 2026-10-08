# ADC Toxicity Risk Copilot — Model Card v1.2.0

## 1. Model overview

The ADC Toxicity Risk Copilot is a clinical decision-support prototype
designed to estimate the probability of next-cycle Grade >=3 toxicity
during ADC treatment.

The system contains four endpoint-specific XGBoost classifiers:

- NEXT_ANY_G3
- NEXT_ANC_G3
- NEXT_PLT_G3
- NEXT_LIVER_G3

The system additionally provides:

- probability calibration
- clinically selected thresholds
- conformal prediction uncertainty
- FDA-label-informed human-review logic
- patient-level SHAP explanations
- endpoint-level ensemble orchestration

The system is intended for decision support and human review.
It is not an autonomous treatment decision-maker.

---

## 2. Dataset

The final ML dataset was generated from the simulated ADC clinical
dataset and converted into longitudinal patient-cycle observations.

Patient-level splitting was used.

TRAIN:
- 11,428 source rows
- 700 patients

CALIBRATION:
- 2,523 source rows
- 150 patients

TEST:
- 2,465 source rows
- 150 patients

Patients are disjoint across splits.

Only patient-cycle rows with an observed immediate next cycle are
eligible for model prediction.

---

## 3. Model development

Development used patient-grouped cross-validation.

Baseline models:

- Logistic Regression
- XGBoost

XGBoost hyperparameters were selected using TRAIN-only grouped
cross-validation.

The locked TEST set was not used for hyperparameter selection.

---

## 4. Final locked-test performance

### NEXT_ANY_G3

PR-AUC: 0.9053 
ROC-AUC: 0.9948 
Precision: 0.7143 
Sensitivity: 0.9406 
Specificity: 0.9828 
F1: 0.8120 
MCC: 0.8106 
Brier: 0.0114 

Selected threshold: 0.0500

### NEXT_ANC_G3

PR-AUC: 0.7140 
ROC-AUC: 0.9981 
Precision: 0.5714 
Sensitivity: 0.9231 
Specificity: 0.9961 
F1: 0.7059 
MCC: 0.7245 
Brier: 0.0024 

Selected threshold: 0.0650

### NEXT_PLT_G3

PR-AUC: 0.9268 
ROC-AUC: 0.9975 
Precision: 0.8182 
Sensitivity: 0.8308 
Specificity: 0.9947 
F1: 0.8244 
MCC: 0.8193 
Brier: 0.0073 

Selected threshold: 0.4750

### NEXT_LIVER_G3

PR-AUC: 0.9580 
ROC-AUC: 0.9994 
Precision: 0.8400 
Sensitivity: 0.8750 
Specificity: 0.9983 
F1: 0.8571 
MCC: 0.8558 
Brier: 0.0025 

Selected threshold: 0.2400

---

## 5. Calibration

Calibration was performed independently from final TEST evaluation.

Calibration improved probability calibration for all four endpoints.

Calibration artifacts are versioned together with their endpoint models.

---

## 6. Conformal uncertainty

Target conformal coverage:

90%.

Locked TEST empirical coverage:

- NEXT_ANY_G3: 89.37%
- NEXT_ANC_G3: 90.50%
- NEXT_PLT_G3: 87.73%
- NEXT_LIVER_G3: 87.39%

Conformal uncertainty is used as an additional safety signal rather
than replacing clinical judgment.

The implementation explicitly represents:
- CERTAIN_NEGATIVE
- CERTAIN_POSITIVE
- AMBIGUOUS
- INVALID

INVALID conformal states require conservative handling and human
review.

---

## 7. Explainability

Global feature importance and SHAP analyses were performed.

Patient-level SHAP explanations are available for individual
patient-cycle assessments.

SHAP explanations are intended to describe model behavior and should
not be interpreted as causal effects.

---

## 8. FDA label layer

The FDA label layer applies deterministic clinical rules independently
of ML probabilities.

The label layer includes explicit tests for:
- Grade 3 platelet toxicity
- non-triggering platelet values
- missing platelet information

A missing required clinical value can result in human review rather
than automatic action.

---

## 9. Human oversight

The system is designed as decision support.

Clinical actions are not automatically executed by the ML model.

The Copilot may surface:
- predicted toxicity risk
- uncertainty
- label-based review requirements
- patient-specific explanations

The final clinical decision remains with a qualified human.

---

## 10. Validation

Validation includes:

- patient-level split verification
- locked TEST evaluation
- conformal TEST evaluation
- endpoint-level frozen artifact comparison
- FDA label unit tests
- Risk Copilot end-to-end validation
- API integration tests
- Docker smoke testing

All frozen Risk Copilot endpoint outputs matched their locked
predictions to numerical tolerance.

---

## 11. Limitations

This project uses simulated clinical data.

Limitations include:

- simulated rather than real-world clinical observations
- unmeasured confounding
- patient heterogeneity
- measurement noise
- missing clinical assessments
- dose deviations
- documentation noise
- assumptions in toxicity generation
- limited sample size for rare toxicity endpoints
- possible distribution shift in real clinical populations

No claim of clinical effectiveness is made from the simulated dataset.

Prospective clinical validation would be required before clinical use.

---

## 12. Intended use

Research and engineering demonstration of a clinical decision-support
architecture for ADC toxicity risk prediction.

Not cleared or approved for autonomous clinical decision-making.
