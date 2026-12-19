import io

import pytest
from fastapi.testclient import TestClient

from main import app
from scripts.make_sample import generate

client = TestClient(app)
SAMPLE = generate().encode()


def post(content: bytes, **form):
    return client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", io.BytesIO(content), "text/csv")},
        data={k: str(v) for k, v in form.items()},
    )


def test_example_request_from_the_exercise():
    response = post(SAMPLE, risk_level=1.0, max_weight=0.15)
    assert response.status_code == 200
    body = response.json()
    assert list(body) == ["optimal_portfolio"]
    weights = body["optimal_portfolio"]
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert max(weights.values()) <= 0.15 + 1e-12


def test_details_flag_adds_metrics():
    response = client.post(
        "/optimize-portfolio?details=true",
        files={"file": ("returns.csv", SAMPLE, "text/csv")},
        data={"risk_level": "0.14", "max_weight": "0.25"},
    )
    assert response.status_code == 200
    details = response.json()["details"]
    assert details["volatility_annualised"] <= 0.14 * (1 + 1e-6)
    assert details["n_assets"] == 8


def test_infeasible_risk_level_reports_the_minimum():
    response = post(SAMPLE, risk_level=0.001, max_weight=0.5)
    assert response.status_code == 422
    assert response.json()["detail"]["min_achievable_risk"] > 0.001


def test_infeasible_max_weight():
    response = post(SAMPLE, risk_level=1.0, max_weight=0.01)
    assert response.status_code == 422
    assert "too small" in response.json()["detail"]["message"]


def test_malformed_csv():
    response = post(b"date,A,B\n2024-01-01,x,y\n", risk_level=0.2, max_weight=0.5)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)


@pytest.mark.parametrize("form", [{"risk_level": 0.2}, {"max_weight": 0.2}, {"risk_level": -1, "max_weight": 0.2}, {"risk_level": 0.2, "max_weight": 2}])
def test_invalid_form_fields(form):
    assert post(SAMPLE, **form).status_code == 422


def test_missing_file():
    assert client.post("/optimize-portfolio", data={"risk_level": "0.2", "max_weight": "0.2"}).status_code == 422


def test_oversized_upload():
    response = post(b"x" * (4 * 1024 * 1024 + 10), risk_level=0.2, max_weight=0.2)
    assert response.status_code == 413


def test_health():
    assert client.get("/health").json() == {"status": "ok"}
