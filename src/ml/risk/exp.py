from src.ml.risk.types import (
    ClinicalContext,
    EndpointPrediction,
)

from src.ml.risk.risk_copilot import (
    assess_patient,
    risk_assessment_to_json,
)


predictions = [
    EndpointPrediction(
        endpoint="NEXT_ANY_G3",
        raw_probability=0.82,
        calibrated_probability=0.79,
        threshold=0.135,
        predicted_class=1,
        conformal_set=(1,),
        uncertainty_state="CERTAIN_POSITIVE",
        model_version="v1.1.0",
        conformal_version="v1.1.0",
    ),

    EndpointPrediction(
        endpoint="NEXT_ANC_G3",
        raw_probability=0.18,
        calibrated_probability=0.12,
        threshold=0.465,
        predicted_class=0,
        conformal_set=(0,),
        uncertainty_state="CERTAIN_NEGATIVE",
        model_version="v1.1.0",
        conformal_version="v1.1.0",
    ),

    EndpointPrediction(
        endpoint="NEXT_PLT_G3",
        raw_probability=0.74,
        calibrated_probability=0.71,
        threshold=0.015,
        predicted_class=1,
        conformal_set=(1,),
        uncertainty_state="CERTAIN_POSITIVE",
        model_version="v1.1.0",
        conformal_version="v1.1.0",
    ),

    EndpointPrediction(
        endpoint="NEXT_LIVER_G3",
        raw_probability=0.08,
        calibrated_probability=0.06,
        threshold=0.010,
        predicted_class=1,
        conformal_set=(0, 1),
        uncertainty_state="AMBIGUOUS",
        model_version="v1.1.0",
        conformal_version="v1.1.0",
    ),
]


context = ClinicalContext(
    cycle=6,
    treatment_given=True,
    dose_delay=False,
    cumulative_dose=21.6,
    current_anc=2.1,
    current_platelets=92.0,
    current_alt=85.0,
    current_ast=61.0,
    current_bilirubin=0.8,
    previous_max_ctcae=3,
    previous_n_ae=2,
)


assessment = assess_patient(
    patient_id="SIM-001",
    context=context,
    predictions=predictions,
)


print(
    risk_assessment_to_json(
        assessment
    )
)

