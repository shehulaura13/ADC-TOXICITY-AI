# FDA-Oriented Validation Summary — v1.2.0

## Software lifecycle controls

The v1.2.0 release maintains:

- versioned model artifacts
- versioned preprocessing
- calibration artifacts
- threshold artifacts
- conformal artifacts
- model metadata
- locked test predictions
- validation reports
- patient-level explainability
- integration tests
- deterministic label-rule tests

## Data separation

TRAIN, CALIBRATION, and TEST are patient-disjoint.

No TEST data were used for:
- hyperparameter tuning
- preprocessing fitting
- threshold selection
- calibration fitting

## Change control

The v1.2.0 release freezes the model package and its dependent
post-processing artifacts.

Future model changes should receive a new version and repeat the
appropriate validation activities.

## Human oversight

The system does not autonomously initiate clinical treatment.

Clinical actions remain subject to human review.

## Known safety considerations

Invalid conformal states are explicitly represented and must not be
interpreted as confident predictions.

Missing clinical data may require human review.

The model is not validated for clinical use on real-world patient data.
