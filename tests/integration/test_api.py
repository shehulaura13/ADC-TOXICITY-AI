import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():

    with TestClient(app) as client:
        yield client


def test_health(client):

    response = client.get(
        "/health"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert "model_version" in data


def test_risk_assessment_requires_identity(
    client,
):

    response = client.post(
        "/v1/risk-assessment",
        json={
            "CYCLE": 1,
        },
    )

    assert response.status_code == 422


def test_risk_assessment_with_test_row(
    client,
):

    import pandas as pd

    df = pd.read_csv(
        "data/ml/test_final.csv"
    )

    row = (
        df.iloc[1]
        .replace({
            float("nan"): None
        })
        .to_dict()
    )

    # Ensure required fields are represented correctly.
    row["USUBJID"] = str(
        row["USUBJID"]
    )

    row["CYCLE"] = int(
        row["CYCLE"]
    )

    response = client.post(
        "/v1/risk-assessment",
        json=row,
    )

    assert response.status_code == 200

    data = response.json()

    assert (
        data["model_version"]
        == "v1.2.0"
    )

    assert (
        len(data["endpoint_predictions"])
        == 4
    )

    assert (
        "fda_label_decision"
        in data
    )

