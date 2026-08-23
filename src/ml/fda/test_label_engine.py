from src.ml.fda.decision_engine import (
    build_label_decision,
)


from src.ml.fda.types import (
    LabelContext,
)


def test_platelet_grade_3_triggers_withhold():

    context = LabelContext(
        cycle=6,
        platelet_count=45_000,
        indication="MBC",
    )

    decision = build_label_decision(
        context
    )

    platelet_results = [
        result
        for result in decision.results
        if result.endpoint
        == "THROMBOCYTOPENIA"
    ]

    assert len(platelet_results) == 1

    result = platelet_results[0]

    assert result.status == "TRIGGERED"

    assert (
        result.action
        == "WITHHOLD_UNTIL_RECOVERY"
    )

    assert (
        decision.human_review_required
        is True
    )


def test_platelet_92000_does_not_trigger_grade_3():

    context = LabelContext(
        cycle=6,
        platelet_count=92_000,
        indication="MBC",
    )

    decision = build_label_decision(
        context
    )

    platelet_result = next(
        result
        for result in decision.results
        if result.endpoint
        == "THROMBOCYTOPENIA"
    )

    assert (
        platelet_result.status
        == "NOT_TRIGGERED"
    )


def test_missing_platelet_data_requires_review():

    context = LabelContext(
        cycle=6,
        platelet_count=None,
        indication="MBC",
    )

    decision = build_label_decision(
        context
    )

    platelet_result = next(
        result
        for result in decision.results
        if result.endpoint
        == "THROMBOCYTOPENIA"
    )

    assert (
        platelet_result.status
        == "INSUFFICIENT_DATA"
    )

    assert (
        decision.human_review_required
        is True
    )

