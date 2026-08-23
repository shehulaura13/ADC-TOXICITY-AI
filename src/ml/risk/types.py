from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


EndpointName = Literal[
    "NEXT_ANY_G3",
    "NEXT_ANC_G3",
    "NEXT_PLT_G3",
    "NEXT_LIVER_G3",
]

UncertaintyState = Literal[
    "CERTAIN_NEGATIVE",
    "CERTAIN_POSITIVE",
    "AMBIGUOUS",
    "INVALID",
]

EndpointRiskStatus = Literal[
    "NEGATIVE",
    "POSITIVE",
    "UNCERTAIN",
    "UNAVAILABLE",
]

OverallRiskLevel = Literal[
    "LOW",
    "MODERATE",
    "HIGH",
    "UNCERTAIN",
    "UNAVAILABLE",
]

ReviewStatus = Literal[
    "ROUTINE_REVIEW",
    "REVIEW_RECOMMENDED",
    "REVIEW_REQUIRED",
    "INSUFFICIENT_INFORMATION",
]


@dataclass(frozen=True)
class EndpointPrediction:
    """
    Governed output from one endpoint model.

    This object contains only model/post-processing outputs.
    It does not contain label-based treatment decisions.
    """

    endpoint: EndpointName

    raw_probability: float

    calibrated_probability: float

    threshold: float

    predicted_class: int

    conformal_set: tuple[int, ...]

    uncertainty_state: UncertaintyState

    model_version: str

    conformal_version: str

    coverage_target: float = 0.90

    def __post_init__(self) -> None:

        if not 0.0 <= self.raw_probability <= 1.0:
            raise ValueError(
                f"{self.endpoint}: raw_probability must be in [0,1]."
            )

        if not 0.0 <= self.calibrated_probability <= 1.0:
            raise ValueError(
                f"{self.endpoint}: calibrated_probability "
                "must be in [0,1]."
            )

        if not 0.0 < self.threshold < 1.0:
            raise ValueError(
                f"{self.endpoint}: threshold must be in (0,1)."
            )

        if self.predicted_class not in {0, 1}:
            raise ValueError(
                f"{self.endpoint}: predicted_class must be 0 or 1."
            )

        if not self.conformal_set:
            raise ValueError(
                f"{self.endpoint}: conformal_set cannot be empty."
            )

        invalid_labels = set(self.conformal_set) - {0, 1}

        if invalid_labels:
            raise ValueError(
                f"{self.endpoint}: invalid conformal labels: "
                f"{invalid_labels}"
            )

        if not 0.0 < self.coverage_target < 1.0:
            raise ValueError(
                f"{self.endpoint}: coverage_target must be in (0,1)."
            )


@dataclass(frozen=True)
class ClinicalContext:
    """
    Context available at the time of risk assessment.

    These fields are descriptive context only.

    They are intentionally NOT used as hidden clinical decision rules.
    The future FDA-label decision engine will consume this context
    separately and will have its own versioned policy.
    """

    cycle: int

    treatment_given: bool | None = None

    dose_delay: bool | None = None

    dose_intensity: float | None = None

    cumulative_dose: float | None = None

    current_anc: float | None = None

    current_platelets: float | None = None

    current_alt: float | None = None

    current_ast: float | None = None

    current_bilirubin: float | None = None

    previous_max_ctcae: float | None = None

    previous_n_ae: int | None = None

    data_quality_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class RiskAssessment:
    """
    Structured Risk Copilot output.

    This is an interpretation/orchestration result, not a treatment order.
    """

    patient_id: str

    cycle: int

    overall_risk_level: OverallRiskLevel

    review_status: ReviewStatus

    endpoint_predictions: tuple[
        EndpointPrediction,
        ...
    ]

    uncertainty_summary: dict[str, str]

    risk_signals: tuple[str, ...]

    data_quality_flags: tuple[str, ...]

    limitations: tuple[str, ...]

    model_version: str

    copilot_version: str

    intended_use: str = (
        "Research and demonstration only; "
        "not for clinical decision making."
    )

    clinical_action_taken: bool = False

