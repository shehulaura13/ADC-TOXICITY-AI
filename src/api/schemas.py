from __future__ import annotations

from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ml.fda.types import LabelDecision
from src.ml.risk.risk_policy import EndpointAssessment
from src.ml.risk.types import (
    ClinicalContext,
    EndpointName,
    EndpointPrediction,
    OverallRiskLevel,
    ReviewStatus,
    UncertaintyState,
)

NonNegative = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
Percentage = Annotated[float, Field(strict=True, ge=0, le=100, allow_inf_nan=False)]
Count = Annotated[int, Field(strict=True, ge=0)]
Binary = Annotated[int, Field(strict=True, ge=0, le=1)]
YesNo = Literal["YES", "NO"]


class HistoryVisit(BaseModel):
    """Observed inputs at a visit, in the units used by the frozen model.

    Nullable lab fields must be supplied explicitly, with null for a missing
    observation. Historical toxicity fields require documented values.
    """

    model_config = ConfigDict(extra="forbid")

    USUBJID: Annotated[str, Field(min_length=1)] | None = None
    CYCLE: Count = Field(description="Visit index, including delays. Baseline is 0.")
    AGE: Annotated[int, Field(strict=True, ge=18, le=120)] = Field(description="Baseline age, years.")
    SEX: Literal["F", "M"]
    RACE: Literal["WHITE", "ASIAN", "BLACK", "OTHER"]
    BMI: Positive = Field(description="Baseline BMI, kg/m².")
    ECOG: Literal["ZERO", "ONE", "TWO"] | None = Field(
        description="Recorded baseline ECOG category; null if unavailable."
    )
    PRIOR_LINES: Count
    PRIOR_ANTHRACYCLINE: YesNo
    LIVER_METS: YesNo
    LUNG_METS: YesNo
    BONE_METS: YesNo
    BRAIN_METS: YesNo

    ALTBL: NonNegative = Field(description="Baseline ALT, U/L.")
    ASTBL: NonNegative = Field(description="Baseline AST, U/L.")
    ALBBL: NonNegative = Field(description="Baseline albumin, g/dL.")
    ALPBL: NonNegative = Field(description="Baseline ALP, U/L.")
    BILIBL: NonNegative = Field(description="Baseline total bilirubin, mg/dL.")
    ANCBL: NonNegative = Field(description="Baseline ANC, 10^9/L.")
    PLTBL: NonNegative = Field(description="Baseline platelet count, 10^9/L.")
    LVEFBL: Percentage = Field(description="Baseline LVEF, %.")

    ALB: NonNegative | None = Field(description="Albumin, g/dL.")
    ALP: NonNegative | None = Field(description="ALP, U/L.")
    ALT: NonNegative | None = Field(description="ALT, U/L.")
    ANC: NonNegative | None = Field(description="ANC, 10^9/L.")
    AST: NonNegative | None = Field(description="AST, U/L.")
    BILI: NonNegative | None = Field(description="Total bilirubin, mg/dL.")
    HGB: NonNegative = Field(description="Hemoglobin, g/dL.")
    PLAT: NonNegative | None = Field(description="Platelet count, 10^9/L.")
    LVEF: Percentage | None = Field(description="LVEF, %.")

    EXDOSEKG: NonNegative = Field(description="Administered dose at this visit, mg/kg.")
    TREATMENT_GIVEN: Binary = Field(
        description="1 if treatment was administered at this visit; otherwise 0."
    )
    DOSE_DELAY: Binary = Field(
        description="1 if this visit was a treatment delay; otherwise 0."
    )
    DISCONTINUE: Binary = Field(
        description="1 if treatment was discontinued at this visit; otherwise 0."
    )
    COMPLETED: Binary = Field(
        description="1 if treatment was completed at this visit; otherwise 0."
    )

    ANY_G3: Binary = Field(
        description="1 if any documented grade >=3 AE is recorded at this visit; otherwise 0."
    )
    ANC_G3: Binary = Field(
        description="1 if grade >=3 neutropenia is recorded at this visit; otherwise 0."
    )
    PLT_G3: Binary = Field(
        description="1 if grade >=3 thrombocytopenia is recorded at this visit; otherwise 0."
    )
    LIVER_G3: Binary = Field(
        description="1 if grade >=3 liver toxicity is recorded at this visit; otherwise 0."
    )
    MAX_CTCAE: Annotated[int, Field(strict=True, ge=0, le=5)] = Field(
        description="Highest documented AE grade at this visit; 0 if no AE is recorded."
    )
    N_AE: Count = Field(
        description="Number of documented AE records at this visit, all grades; 0 if none."
    )

    # Optional observed context for the separate label-rule layer.
    SYMPTOMATIC_CHF: bool | None = Field(
        default=None, strict=True, description="Context only; no CHF rule is implemented."
    )
    CONFIRMED_DILI: bool | None = Field(
        default=None, strict=True, description="Documented confirmed DILI; null if unknown."
    )
    CONFIRMED_NRH: bool | None = Field(
        default=None, strict=True, description="Context only; no NRH rule is implemented."
    )

    @model_validator(mode="after")
    def validate_visit(self) -> HistoryVisit:
        if bool(self.EXDOSEKG > 0) != bool(self.TREATMENT_GIVEN):
            raise ValueError("Administered dose and TREATMENT_GIVEN disagree.")
        if self.DOSE_DELAY and self.TREATMENT_GIVEN:
            raise ValueError("A delayed visit cannot include administered treatment.")
        if self.CYCLE == 0 and (self.TREATMENT_GIVEN or self.DOSE_DELAY):
            raise ValueError("Baseline cannot include treatment or delay.")
        if self.CYCLE > 0 and not (self.TREATMENT_GIVEN or self.DOSE_DELAY):
            raise ValueError("An ongoing post-baseline visit must record treatment or delay.")
        if self.DISCONTINUE or self.COMPLETED:
            raise ValueError("Prediction requires an ongoing treatment history.")
        if max(self.ANC_G3, self.PLT_G3, self.LIVER_G3) > self.ANY_G3:
            raise ValueError("Endpoint toxicity requires ANY_G3=1.")
        if bool(self.MAX_CTCAE >= 3) != bool(self.ANY_G3):
            raise ValueError("MAX_CTCAE and ANY_G3 disagree.")
        if (self.N_AE == 0) != (self.MAX_CTCAE == 0):
            raise ValueError("N_AE and MAX_CTCAE disagree.")
        return self


class PatientHistoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")]
    history: list[HistoryVisit] = Field(
        min_length=1,
        description="Complete consecutive observed history from baseline (0) through the prediction visit. The largest CYCLE is scored. To score an earlier visit, submit only history through that visit."
    )
    include_shap: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def validate_history(self) -> PatientHistoryRequest:
        if any(
            visit.USUBJID is not None and visit.USUBJID != self.patient_id
            for visit in self.history
        ):
            raise ValueError("Each USUBJID must match patient_id.")

        cycles = sorted(visit.CYCLE for visit in self.history)
        if cycles != list(range(len(cycles))):
            raise ValueError("Provide unique consecutive visits starting at baseline (CYCLE=0).")

        baseline_fields = (
            "AGE", "SEX", "RACE", "BMI", "PRIOR_LINES", "PRIOR_ANTHRACYCLINE",
            "LIVER_METS", "LUNG_METS", "BONE_METS", "BRAIN_METS",
            "ALTBL", "ASTBL", "ALBBL", "ALPBL", "BILIBL", "ANCBL", "PLTBL", "LVEFBL",
        )
        first = self.history[0]
        for name in baseline_fields:
            if any(getattr(visit, name) != getattr(first, name) for visit in self.history):
                raise ValueError(f"Baseline field {name} must stay constant throughout history.")
        return self

    def to_history_frame(self) -> pd.DataFrame:
        """Normalize numeric nulls and attach the validated patient identifier."""
        history = pd.DataFrame([visit.model_dump() for visit in self.history])
        history["USUBJID"] = self.patient_id
        numeric_labs = ["ALB", "ALP", "ALT", "ANC", "AST", "BILI", "HGB", "PLAT", "LVEF"]
        history[numeric_labs] = history[numeric_labs].astype(float)
        return history.sort_values("CYCLE").reset_index(drop=True)


class HealthResponse(BaseModel):
    status: str
    model_version: str


class PredictionResponse(BaseModel):
    patient_id: str
    cycle: int
    overall_risk_level: OverallRiskLevel
    review_status: ReviewStatus
    model_version: str
    copilot_version: str
    endpoint_predictions: list[EndpointPrediction]
    endpoint_assessments: list[EndpointAssessment]
    uncertainty_summary: dict[EndpointName, UncertaintyState]
    risk_signals: list[str]
    clinical_context: ClinicalContext
    fda_label_decision: LabelDecision
    data_quality_flags: list[str]
    limitations: list[str]
    intended_use: str
    clinical_action_taken: Literal[False]
    patient_shap: dict[str, Any] | None = None


