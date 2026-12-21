import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.main import app, risk_engine
from src.api.schemas import PatientHistoryRequest
from src.utils.config import REPORTS_DIR


client = TestClient(
    app
)


def test_health():

    response = client.get(
        "/health"
    )

    assert (
        response.status_code
        == 200
    )

    body = response.json()

    assert (
        body["status"]
        == "ok"
    )


def test_model_info():

    response = client.get(
        "/model-info"
    )

    assert (
        response.status_code
        == 200
    )

    body = response.json()

    assert (
        body["clinical_use"]
        is False
    )

def test_predict_rejects_empty_history():
    response = client.post(
        "/predict",
        json={
            "patient_id": "SYNTHETIC-001",
            "history": [],
            "include_shap": False,
        },
    )

    assert response.status_code == 422


def test_predict_rejects_missing_patient_id():
    response = client.post(
        "/predict",
        json={
            "history": [
                {
                    "USUBJID": "SYNTHETIC-001",
                    "CYCLE": 0,
                }
            ]
        },
    )

    assert response.status_code == 422

def test_predict_valid_history():
    fixture_path = (
        Path(__file__).parent
        / "fixtures"
        / "patient_history.json"
    )

    payload = json.loads(
        fixture_path.read_text(encoding="utf-8")
    )

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["patient_id"] == payload["patient_id"]
    assert len(result["endpoint_predictions"]) == 4
    assert result["clinical_action_taken"] is False

    expected = {
        "NEXT_ANY_G3",
        "NEXT_ANC_G3",
        "NEXT_PLT_G3",
        "NEXT_LIVER_G3",
    }

    actual = {
        item["endpoint"]
        for item in result["endpoint_predictions"]
    }

    assert actual == expected

    for prediction in result["endpoint_predictions"]:
        assert 0 <= prediction["raw_probability"] <= 1
        assert 0 <= prediction["calibrated_probability"] <= 1
        assert prediction["predicted_class"] in (0, 1)



# Contract regressions intentionally exercise the real API and frozen models.
@pytest.fixture
def patient_payload():
    path = Path(__file__).parent / "fixtures" / "patient_history.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("AGE", "39"),
        ("PLAT", -1),
        ("LVEF", 101),
        ("ECOG", "INVALID"),
        ("TREATMENT_GIVEN", 2),
        ("ANY_G3", None),
        ("NEXT_ANY_G3", 1),
        ("TARGET_CYCLE", 3),
        ("CUM_DOSE", 7.2),
        ("USUBJID", "other-patient"),
        ("DISCONTINUE", 1),
        ("DOSE_DELAY", 1),
        ("EXDOSEKG", 0),
    ],
)
def test_rejects_invalid_visit_fields(patient_payload, field, value):
    patient_payload["history"][-1][field] = value
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 422


@pytest.mark.parametrize("field", ["ALT", "ANY_G3", "MAX_CTCAE"])
def test_rejects_missing_required_fields(patient_payload, field):
    del patient_payload["history"][-1][field]
    assert client.post("/predict", json=patient_payload).status_code == 422


@pytest.mark.parametrize("cycles", [(0, 0, 2), (0, 1, 3), (1, 2, 3)])
def test_rejects_invalid_cycle_history(patient_payload, cycles):
    for row, cycle in zip(patient_payload["history"], cycles):
        row["CYCLE"] = cycle
    assert client.post("/predict", json=patient_payload).status_code == 422


def test_rejects_nonfinite_lab(patient_payload):
    patient_payload["history"][-1]["ALT"] = float("inf")
    with pytest.raises(ValidationError):
        PatientHistoryRequest.model_validate(patient_payload)


def test_missing_labs_stay_missing_in_label_context(patient_payload):
    latest = patient_payload["history"][-1]
    latest["PLAT"] = None
    latest["ALT"] = None
    latest["AST"] = None
    latest["BILI"] = None
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["clinical_context"]["current_platelets"] is None
    assert result["clinical_context"]["current_alt"] is None
    assert result["clinical_context"]["current_bilirubin"] is None
    assert result["data_quality_flags"]
    rules = {rule["endpoint"]: rule for rule in result["fda_label_decision"]["results"]}
    assert rules["THROMBOCYTOPENIA"]["status"] == "INSUFFICIENT_DATA"
    for rule in rules.values():
        assert rule["status"] == "INSUFFICIENT_DATA"
    assert len(result["endpoint_predictions"]) == 4


def test_label_context_does_not_change_model_predictions(patient_payload):
    original = client.post("/predict", json=patient_payload)
    assert original.status_code == 200
    patient_payload["history"][-1]["CONFIRMED_DILI"] = True
    changed = client.post("/predict", json=patient_payload)
    assert changed.status_code == 200
    assert original.json()["endpoint_predictions"] == changed.json()["endpoint_predictions"]
    assert "KADCYLA-DILI" in changed.json()["fda_label_decision"]["triggered_rules"]
    assert changed.json()["review_status"] == "REVIEW_REQUIRED"


def test_prediction_reproduces_locked_probabilities(patient_payload):
    patient_id = patient_payload["patient_id"]
    cycle = patient_payload["history"][-1]["CYCLE"]
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 200
    for prediction in response.json()["endpoint_predictions"]:
        target = prediction["endpoint"]
        locked = pd.read_csv(REPORTS_DIR / "final_test" / target / "predictions.csv")
        row = locked.loc[(locked.USUBJID == patient_id) & (locked.CYCLE == cycle)].iloc[0]
        for field in ("raw_probability", "calibrated_probability", "threshold"):
            assert prediction[field] == pytest.approx(row[field.upper()], abs=1e-7, rel=1e-7)
        assert prediction["predicted_class"] == row.PREDICTED_CLASS
        assert prediction["uncertainty_state"] == row.UNCERTAINTY_STATE


def test_patient_row_order_and_optional_id(patient_payload):
    reference = client.post("/predict", json=patient_payload).json()
    patient_payload["history"].reverse()
    for row in patient_payload["history"]:
        row.pop("USUBJID")
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 200
    assert response.json() == reference


def test_predict_shap_output_is_json_serializable(patient_payload):
    patient_payload["include_shap"] = True
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 200, response.text
    assert len(response.json()["patient_shap"]) == 4


def test_invalid_input_never_calls_engine(patient_payload, monkeypatch):
    def unexpected_call(*args, **kwargs):
        raise AssertionError("Invalid request reached inference")
    monkeypatch.setattr(risk_engine, "assess_history", unexpected_call)
    patient_payload["history"][-1]["PLAT"] = -1
    assert client.post("/predict", json=patient_payload).status_code == 422


def test_error_does_not_expose_patient_id(patient_payload, monkeypatch, caplog):
    def failed_prediction(*args, **kwargs):
        raise RuntimeError(patient_payload["patient_id"])
    monkeypatch.setattr(risk_engine, "assess_history", failed_prediction)
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed."}
    assert patient_payload["patient_id"] not in caplog.text


def test_accepts_severe_current_toxicity(patient_payload):
    latest = patient_payload["history"][-1]
    latest["PLAT"] = 20.0
    latest["ANC"] = 0.2
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 200, response.text
    assert response.json()["clinical_context"]["current_platelets"] == 20.0


def test_rejects_inconsistent_baseline(patient_payload):
    patient_payload["history"][-1]["AGE"] += 1
    assert client.post("/predict", json=patient_payload).status_code == 422


def test_all_missing_imputable_labs(patient_payload):
    for row in patient_payload["history"]:
        for field in ("ALB", "ALP", "ALT", "ANC", "AST", "BILI", "PLAT", "LVEF", "ECOG"):
            row[field] = None
    response = client.post("/predict", json=patient_payload)
    assert response.status_code == 200, response.text
    assert response.json()["clinical_context"]["current_platelets"] is None


def test_large_platelet_value_has_consistent_unit_conversion():
    from src.ml.risk.ensemble import build_clinical_context, build_label_context
    row = pd.DataFrame([{"CYCLE": 0, "PLAT": 1000.0}])
    assert build_label_context(row, build_clinical_context(row)).platelet_count == 1_000_000.0


@pytest.mark.parametrize("count,grade,any_g3,valid", [
    (0, 0, 0, True),
    (2, 3, 1, True),
    (2, 1, 0, True),
    (0, 3, 1, False),
    (2, 0, 0, False),
])
def test_ae_count_grade_consistency(patient_payload, count, grade, any_g3, valid):
    latest = patient_payload["history"][-1]
    latest.update(N_AE=count, MAX_CTCAE=grade, ANY_G3=any_g3)
    if valid:
        PatientHistoryRequest.model_validate(patient_payload)
    else:
        with pytest.raises(ValidationError):
            PatientHistoryRequest.model_validate(patient_payload)


