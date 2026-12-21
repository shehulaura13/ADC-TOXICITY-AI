from __future__ import annotations

from fastapi import (
    FastAPI,
    HTTPException,
)

from src.api.schemas import (
    HealthResponse,
    PatientHistoryRequest,
    PredictionResponse,
)

from src.ml.risk.ensemble import (
    RiskCopilotEngine,
)

from src.ml.validation.release_manifest import verify_frozen_manifest

from src.utils.config import (
    MODEL_VERSION,
)

from src.utils.logging_config import (
    configure_logging,
    get_logger,
)


configure_logging()

logger = get_logger(
    __name__
)


app = FastAPI(
    title=(
        "ADC Toxicity Risk Copilot"
    ),
    version=MODEL_VERSION,
    description=(
        "Research demonstration API "
        "for next-cycle Grade ≥3 "
        "toxicity prediction using "
        "synthetic clinical data."
    ),
)


# Verify recorded artifact integrity before deserializing the package.
verify_frozen_manifest()

# Load once at service startup.
risk_engine = (
    RiskCopilotEngine()
)


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health():

    return HealthResponse(
        status="ok",
        model_version=(
            MODEL_VERSION
        ),
    )


@app.get(
    "/model-info",
)
def model_info():

    return {
        "model_version":
            MODEL_VERSION,

        "endpoints": [
            "NEXT_ANY_G3",
            "NEXT_ANC_G3",
            "NEXT_PLT_G3",
            "NEXT_LIVER_G3",
        ],

        "intended_use": (
            "Research and demonstration "
            "only."
        ),

        "clinical_use":
            False,

        "data_source": (
            "Synthetic semi-mechanistic "
            "T-DM1 clinical trial "
            "simulation."
        ),
    }


@app.post(
    "/predict",
    response_model=(
        PredictionResponse
    ),
)
def predict(
    request: PatientHistoryRequest,
):

    try:
        result = risk_engine.assess_history(
            patient_history=request.to_history_frame(),
            patient_id=request.patient_id,
            include_shap=request.include_shap,
        )
        logger.info("Prediction generated cycle=%s", result["cycle"])
        return result

    except Exception as exc:
        logger.error("Prediction failure (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc
