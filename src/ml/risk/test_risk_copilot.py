from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils.config import ML_DATA, MODEL_DIR, MODEL_VERSION
from src.ml.fda.decision_engine import build_label_decision
from src.ml.fda.types import LabelContext
from src.ml.risk.ensemble import RiskCopilotEngine, TARGETS, build_label_context


def load_test_row():
    df = pd.read_csv(ML_DATA / "test_final.csv")
    return df.iloc[[0]].copy()


def test_all_frozen_artifacts_exist():
    for target in TARGETS:
        d = MODEL_DIR / MODEL_VERSION / target / "xgboost"
        for name in (
            "model.joblib", "preprocessor.joblib", "calibrator.joblib",
            "threshold.joblib", "conformal.joblib", "metadata.json",
        ):
            assert (d / name).exists(), f"Missing {target}/{name}"


def test_real_ensemble_inference():
    row = load_test_row()
    engine = RiskCopilotEngine()
    result = engine.assess_row(row, include_shap=False)

    assert result["model_version"] == MODEL_VERSION
    assert set(result["endpoint_predictions"][i]["endpoint"] for i in range(4)) == set(TARGETS)
    assert result["clinical_action_taken"] is False
    assert "fda_label_decision" in result

    for p in result["endpoint_predictions"]:
        assert 0.0 <= p["raw_probability"] <= 1.0
        assert 0.0 <= p["calibrated_probability"] <= 1.0
        assert 0.0 < p["threshold"] < 1.0
        assert p["predicted_class"] in (0, 1)
        assert tuple(p["conformal_set"])
        assert p["model_version"] == MODEL_VERSION
        assert p["conformal_version"] == MODEL_VERSION


def test_target_columns_cannot_change_inference():
    row = load_test_row()
    engine = RiskCopilotEngine()
    a = engine.assess_row(row, include_shap=False)

    changed = row.copy()
    for target in TARGETS:
        changed[target] = 1 - pd.to_numeric(changed[target]).astype(int)
    b = engine.assess_row(changed, include_shap=False)

    for pa, pb in zip(a["endpoint_predictions"], b["endpoint_predictions"]):
        assert np.isclose(pa["raw_probability"], pb["raw_probability"])
        assert np.isclose(pa["calibrated_probability"], pb["calibrated_probability"])
        assert pa["predicted_class"] == pb["predicted_class"]
        assert tuple(pa["conformal_set"]) == tuple(pb["conformal_set"])


def test_threshold_matches_saved_artifact():
    import joblib
    engine = RiskCopilotEngine()
    for target in TARGETS:
        artifact = joblib.load(MODEL_DIR / MODEL_VERSION / target / "xgboost" / "threshold.joblib")
        assert engine.runners[target].threshold == float(artifact["threshold"])


def test_fda_engine_is_wired_and_deterministic():
    context = LabelContext(cycle=6, platelet_count=45_000, indication="MBC")
    decision = build_label_decision(context)
    platelet = next(r for r in decision.results if r.endpoint == "THROMBOCYTOPENIA")
    assert platelet.status == "TRIGGERED"
    assert platelet.action == "WITHHOLD_UNTIL_RECOVERY"
    assert decision.human_review_required is True


def test_label_context_converts_dataset_platelets():
    row = load_test_row()
    # 45 in the simulated dataset is 45 x 10^9/L = 45,000/mm^3.
    row.loc[row.index[0], "PLAT"] = 45.0
    context = build_label_context(row, __import__("src.ml.risk.ensemble", fromlist=["build_clinical_context"]).build_clinical_context(row))
    assert context.platelet_count == 45_000.0


def test_patient_shap_optional_path():
    row = load_test_row()
    engine = RiskCopilotEngine()
    result = engine.assess_row(row, include_shap=True)
    assert "patient_shap" in result
    assert set(result["patient_shap"]) == set(TARGETS)


def test_json_serializable():
    row = load_test_row()
    engine = RiskCopilotEngine()
    result = engine.assess_row(row, include_shap=False)
    json.dumps(result, default=str)


