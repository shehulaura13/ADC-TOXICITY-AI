from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


RuleStatus = Literal[
    "TRIGGERED",
    "NOT_TRIGGERED",
    "INSUFFICIENT_DATA",
]


ActionType = Literal[
    "NO_LABEL_ACTION_TRIGGERED",
    "WITHHOLD_UNTIL_RECOVERY",
    "REDUCE_DOSE_AFTER_RECOVERY",
    "DISCONTINUE",
    "REVIEW_REQUIRED",
]


@dataclass(frozen=True)
class LabelContext:
    """
    Patient/cycle data relevant to deterministic label rules.

    These variables are NOT model predictions.

    They represent observed or supplied clinical context.
    """

    cycle: int

    platelet_count: float | None = None

    anc: float | None = None

    ast: float | None = None

    alt: float | None = None

    total_bilirubin: float | None = None

    ast_uln_multiple: float | None = None

    alt_uln_multiple: float | None = None

    bilirubin_uln_multiple: float | None = None

    lvef: float | None = None

    baseline_lvef: float | None = None

    symptomatic_chf: bool | None = None

    confirmed_dili: bool | None = None

    confirmed_nrh: bool | None = None

    indication: str | None = None


@dataclass(frozen=True)
class LabelRuleResult:
    """
    Result of evaluating one deterministic label rule.
    """

    rule_id: str

    rule_version: str

    endpoint: str

    status: RuleStatus

    action: ActionType

    rationale: str

    required_data: tuple[str, ...]

    missing_data: tuple[str, ...]

    source_reference: str


@dataclass(frozen=True)
class LabelDecision:
    """
    Aggregate result of the FDA-label decision layer.

    This is NOT an automatic treatment order.
    """

    label_version: str

    rules_version: str

    indication: str | None

    results: tuple[LabelRuleResult, ...]

    triggered_rules: tuple[str, ...]

    actions_requiring_review: tuple[ActionType, ...]

    human_review_required: bool

    disclaimer: str = (
        "Research and demonstration only. "
        "Not a treatment recommendation or prescribing instruction."
    )

