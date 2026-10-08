from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.ml.risk.ensemble import RiskCopilotEngine
from src.utils.config import MODEL_VERSION


ENGINE: RiskCopilotEngine | None = None


class RiskAssessmentRequest(BaseModel):

    model_config = ConfigDict(
        extra="allow"
    )

    USUBJID: str = Field(
        ...,
        min_length=1,
    )

    CYCLE: int = Field(
        ...,
        ge=0,
    )


class HealthResponse(BaseModel):
    status: str
    model_version: str


@asynccontextmanager
async def lifespan(
    app: FastAPI,
):

    global ENGINE

    ENGINE = RiskCopilotEngine()

    yield

    ENGINE = None


app = FastAPI(
    title="ADC Toxicity Risk Copilot",
    version=MODEL_VERSION,
    description=(
        "Clinical decision-support API for "
        "next-cycle Grade ≥3 toxicity risk."
    ),
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health():

    if ENGINE is None:
        raise HTTPException(
            status_code=503,
            detail="Risk Copilot engine is not initialized.",
        )

    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
    }


@app.post("/v1/risk-assessment")
def risk_assessment(
    request: RiskAssessmentRequest,
) -> dict[str, Any]:

    if ENGINE is None:
        raise HTTPException(
            status_code=503,
            detail="Risk Copilot engine unavailable.",
        )

    row = request.model_dump()

    patient_id = row["USUBJID"]

    frame = pd.DataFrame([row])

    try:

        result = ENGINE.assess_row(
            frame,
            patient_id=patient_id,
            include_shap=True,
        )

        return result

    except Exception as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
