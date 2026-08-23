from __future__ import annotations

from src.ml.fda.label_rules import (
    RULE_REGISTRY,
)
from src.ml.fda.types import (
    LabelContext,
    LabelDecision,
    LabelRuleResult,
)


LABEL_VERSION = "2026-03-US"

RULES_VERSION = "v1.0.0"


def evaluate_label_rules(
    context: LabelContext,
) -> tuple[LabelRuleResult, ...]:
    """
    Evaluate all applicable deterministic label rules.

    This function performs no ML inference.

    It does not modify:
        - model probabilities
        - conformal prediction sets
        - model classifications
        - SHAP explanations

    Missing information results in INSUFFICIENT_DATA.
    """

    results = []

    for rule in RULE_REGISTRY:

        result = rule(context)

        results.append(result)

    return tuple(results)


def build_label_decision(
    context: LabelContext,
) -> LabelDecision:
    """
    Build the aggregate FDA-label decision object.

    This is a decision-support output only.

    It does not issue a treatment order.
    """

    results = evaluate_label_rules(
        context
    )

    triggered_rules = tuple(
        result.rule_id
        for result in results
        if result.status == "TRIGGERED"
    )

    actions_requiring_review = tuple(
        sorted(
            {
                result.action
                for result in results
                if result.action
                in {
                    "WITHHOLD_UNTIL_RECOVERY",
                    "REDUCE_DOSE_AFTER_RECOVERY",
                    "DISCONTINUE",
                    "REVIEW_REQUIRED",
                }
            }
        )
    )

    insufficient_data_present = any(
        result.status == "INSUFFICIENT_DATA"
        for result in results
    )

    human_review_required = (
        bool(triggered_rules)
        or bool(actions_requiring_review)
        or insufficient_data_present
    )

    return LabelDecision(
        label_version=LABEL_VERSION,
        rules_version=RULES_VERSION,
        indication=context.indication,
        results=results,
        triggered_rules=triggered_rules,
        actions_requiring_review=(
            actions_requiring_review
        ),
        human_review_required=(
            human_review_required
        ),
    )


def label_decision_to_dict(
    decision: LabelDecision,
) -> dict:
    """
    Convert the decision object into a JSON-safe dictionary.

    The representation is intentionally explicit for:
        - API serialization
        - audit trails
        - validation
        - future MLflow logging
    """

    return {
        "label_version": decision.label_version,
        "rules_version": decision.rules_version,
        "indication": decision.indication,
        "human_review_required": (
            decision.human_review_required
        ),
        "triggered_rules": list(
            decision.triggered_rules
        ),
        "actions_requiring_review": list(
            decision.actions_requiring_review
        ),
        "results": [
            {
                "rule_id": result.rule_id,
                "rule_version": result.rule_version,
                "endpoint": result.endpoint,
                "status": result.status,
                "action": result.action,
                "rationale": result.rationale,
                "required_data": list(
                    result.required_data
                ),
                "missing_data": list(
                    result.missing_data
                ),
                "source_reference": (
                    result.source_reference
                ),
            }
            for result in decision.results
        ],
        "disclaimer": decision.disclaimer,
    }

