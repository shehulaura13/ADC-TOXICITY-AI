from __future__ import annotations

from src.ml.fda.types import (
    LabelContext,
    LabelRuleResult,
)


RULES_VERSION = "v1.0.0"

LABEL_REFERENCE = (
    "KADCYLA Prescribing Information; "
    "Dosage and Administration / Dose Modification Guidelines"
)


# =============================================================================
# THROMBOCYTOPENIA
# =============================================================================

def evaluate_thrombocytopenia(
    context: LabelContext,
) -> LabelRuleResult:

    rule_id = "KADCYLA-MBC-THROMBOCYTOPENIA-G3-G4"

    required = (
        "platelet_count",
        "indication",
    )

    missing = []

    if context.platelet_count is None:
        missing.append("platelet_count")

    if context.indication is None:
        missing.append("indication")

    if missing:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="THROMBOCYTOPENIA",
            status="INSUFFICIENT_DATA",
            action="REVIEW_REQUIRED",
            rationale=(
                "Platelet count and indication are required "
                "to evaluate this rule."
            ),
            required_data=required,
            missing_data=tuple(missing),
            source_reference=LABEL_REFERENCE,
        )

    # This first implementation is deliberately restricted
    # to metastatic breast cancer because the label rule is
    # indication-specific.

    if context.indication != "MBC":

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="THROMBOCYTOPENIA",
            status="NOT_TRIGGERED",
            action="REVIEW_REQUIRED",
            rationale=(
                "This rule implementation is restricted to "
                "the MBC indication."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    platelet = context.platelet_count

    if platelet < 50_000:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="THROMBOCYTOPENIA",
            status="TRIGGERED",
            action="WITHHOLD_UNTIL_RECOVERY",
            rationale=(
                "Platelet count is below 50,000/mm³, corresponding "
                "to Grade ≥3 thrombocytopenia under the implemented "
                "label rule. KADCYLA should not be administered "
                "until recovery to Grade ≤1."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    return LabelRuleResult(
        rule_id=rule_id,
        rule_version=RULES_VERSION,
        endpoint="THROMBOCYTOPENIA",
        status="NOT_TRIGGERED",
        action="NO_LABEL_ACTION_TRIGGERED",
        rationale=(
            "The supplied platelet count does not meet the "
            "implemented Grade ≥3 thrombocytopenia threshold."
        ),
        required_data=required,
        missing_data=(),
        source_reference=LABEL_REFERENCE,
    )


# =============================================================================
# HEPATOTOXICITY
# =============================================================================

def evaluate_hepatotoxicity(
    context: LabelContext,
) -> LabelRuleResult:

    rule_id = "KADCYLA-HEPATOTOXICITY-TRANSAMINASE"

    required = (
        "ast_uln_multiple",
        "alt_uln_multiple",
        "indication",
    )

    missing = []

    if context.ast_uln_multiple is None:
        missing.append("ast_uln_multiple")

    if context.alt_uln_multiple is None:
        missing.append("alt_uln_multiple")

    if context.indication is None:
        missing.append("indication")

    if missing:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HEPATOTOXICITY",
            status="INSUFFICIENT_DATA",
            action="REVIEW_REQUIRED",
            rationale=(
                "AST/ALT multiples of ULN and indication "
                "are required to evaluate this rule."
            ),
            required_data=required,
            missing_data=tuple(missing),
            source_reference=LABEL_REFERENCE,
        )

    if context.indication != "MBC":

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HEPATOTOXICITY",
            status="NOT_TRIGGERED",
            action="REVIEW_REQUIRED",
            rationale=(
                "This rule implementation is restricted to "
                "the MBC indication."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    ast = context.ast_uln_multiple
    alt = context.alt_uln_multiple

    maximum_transaminase = max(
        ast,
        alt,
    )

    if maximum_transaminase > 20:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HEPATOTOXICITY",
            status="TRIGGERED",
            action="DISCONTINUE",
            rationale=(
                "AST/ALT exceeds 20 × ULN under the implemented "
                "Grade 4 hepatotoxicity rule."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    if maximum_transaminase > 5:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HEPATOTOXICITY",
            status="TRIGGERED",
            action="WITHHOLD_UNTIL_RECOVERY",
            rationale=(
                "AST/ALT is >5 × ULN and ≤20 × ULN under the "
                "implemented Grade 3 hepatotoxicity rule."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    return LabelRuleResult(
        rule_id=rule_id,
        rule_version=RULES_VERSION,
        endpoint="HEPATOTOXICITY",
        status="NOT_TRIGGERED",
        action="NO_LABEL_ACTION_TRIGGERED",
        rationale=(
            "The supplied AST/ALT values do not meet the "
            "implemented Grade ≥3 transaminase threshold."
        ),
        required_data=required,
        missing_data=(),
        source_reference=LABEL_REFERENCE,
    )


# =============================================================================
# HYPERBILIRUBINEMIA
# =============================================================================

def evaluate_hyperbilirubinemia(
    context: LabelContext,
) -> LabelRuleResult:

    rule_id = "KADCYLA-HYPERBILIRUBINEMIA"

    required = (
        "bilirubin_uln_multiple",
        "indication",
    )

    missing = []

    if context.bilirubin_uln_multiple is None:
        missing.append(
            "bilirubin_uln_multiple"
        )

    if context.indication is None:
        missing.append(
            "indication"
        )

    if missing:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HYPERBILIRUBINEMIA",
            status="INSUFFICIENT_DATA",
            action="REVIEW_REQUIRED",
            rationale=(
                "Bilirubin multiple of ULN and indication "
                "are required."
            ),
            required_data=required,
            missing_data=tuple(missing),
            source_reference=LABEL_REFERENCE,
        )

    if context.indication != "MBC":

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HYPERBILIRUBINEMIA",
            status="NOT_TRIGGERED",
            action="REVIEW_REQUIRED",
            rationale=(
                "This rule implementation is restricted to "
                "the MBC indication."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    bilirubin = (
        context.bilirubin_uln_multiple
    )

    if bilirubin > 10:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HYPERBILIRUBINEMIA",
            status="TRIGGERED",
            action="DISCONTINUE",
            rationale=(
                "Total bilirubin exceeds 10 × ULN under the "
                "implemented Grade 4 hyperbilirubinemia rule."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    if bilirubin > 3:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HYPERBILIRUBINEMIA",
            status="TRIGGERED",
            action="WITHHOLD_UNTIL_RECOVERY",
            rationale=(
                "Total bilirubin is >3 × ULN and ≤10 × ULN "
                "under the implemented Grade 3 rule."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    if bilirubin > 1.5:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="HYPERBILIRUBINEMIA",
            status="TRIGGERED",
            action="WITHHOLD_UNTIL_RECOVERY",
            rationale=(
                "Total bilirubin is >1.5 × ULN and ≤3 × ULN "
                "under the implemented Grade 2 rule."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    return LabelRuleResult(
        rule_id=rule_id,
        rule_version=RULES_VERSION,
        endpoint="HYPERBILIRUBINEMIA",
        status="NOT_TRIGGERED",
        action="NO_LABEL_ACTION_TRIGGERED",
        rationale=(
            "The supplied bilirubin does not meet the "
            "implemented hyperbilirubinemia thresholds."
        ),
        required_data=required,
        missing_data=(),
        source_reference=LABEL_REFERENCE,
    )


# =============================================================================
# DILI
# =============================================================================

def evaluate_dili(
    context: LabelContext,
) -> LabelRuleResult:

    rule_id = "KADCYLA-DILI"

    required = (
        "confirmed_dili",
    )

    if context.confirmed_dili is None:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="DILI",
            status="INSUFFICIENT_DATA",
            action="REVIEW_REQUIRED",
            rationale=(
                "A confirmed DILI assessment is required."
            ),
            required_data=required,
            missing_data=(
                "confirmed_dili",
            ),
            source_reference=LABEL_REFERENCE,
        )

    if context.confirmed_dili:

        return LabelRuleResult(
            rule_id=rule_id,
            rule_version=RULES_VERSION,
            endpoint="DILI",
            status="TRIGGERED",
            action="DISCONTINUE",
            rationale=(
                "The supplied context indicates confirmed "
                "drug-induced liver injury."
            ),
            required_data=required,
            missing_data=(),
            source_reference=LABEL_REFERENCE,
        )

    return LabelRuleResult(
        rule_id=rule_id,
        rule_version=RULES_VERSION,
        endpoint="DILI",
        status="NOT_TRIGGERED",
        action="NO_LABEL_ACTION_TRIGGERED",
        rationale=(
            "No confirmed DILI is recorded in the supplied context."
        ),
        required_data=required,
        missing_data=(),
        source_reference=LABEL_REFERENCE,
    )


# =============================================================================
# RULE REGISTRY
# =============================================================================

RULE_REGISTRY = (
    evaluate_thrombocytopenia,
    evaluate_hepatotoxicity,
    evaluate_hyperbilirubinemia,
    evaluate_dili,
)



