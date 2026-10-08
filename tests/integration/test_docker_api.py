import requests


def test_docker_health():

    response = requests.get(
        "http://localhost:8000/health",
        timeout=10,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_version"] == "v1.2.0"

