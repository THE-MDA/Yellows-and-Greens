import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main

ROOT = Path(__file__).resolve().parent.parent
ETALON = json.loads((ROOT / "artifacts" / "etalon.json").read_text(encoding="utf-8"))
VALID = ETALON[0]["input"]
META = json.loads((ROOT / "artifacts" / "meta.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def broken_client(monkeypatch, tmp_path):
    """Клиент с подменённой папкой артефактов."""
    def make(prepare):
        target = tmp_path / "artifacts"
        target.mkdir()
        prepare(target)
        monkeypatch.setattr(main, "ARTIFACTS", target)
        return TestClient(main.app)
    return make


# --- успешный путь ---

def test_health_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == META["model_version"]


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["model_version"] == META["model_version"]
    assert body["threshold"] == META["threshold"]
    assert len(body["input_features"]) == 10
    assert "validation" in body["metrics"] and "test" in body["metrics"]


def test_predict_ok(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["predicted_class"] in (0, 1)
    assert body["threshold"] == META["threshold"]
    assert body["model_version"] == META["model_version"]


@pytest.mark.parametrize("index", range(5))
def test_etalon(client, index):
    item = ETALON[index]
    body = client.post("/predict", json=item["input"]).json()
    assert body["predicted_class"] == item["expected_class"]
    assert body["probability"] == pytest.approx(item["probability"], abs=1e-5)


def test_threshold_decides_class(client):
    for item in ETALON:
        body = client.post("/predict", json=item["input"]).json()
        assert (body["probability"] >= body["threshold"]) == bool(body["predicted_class"])


def test_missing_income_goes_to_review(client):
    payload = {**VALID, "MonthlyIncome": None, "NumberOfTime30-59DaysPastDueNotWorse": 0,
               "NumberOfTimes90DaysLate": 0, "NumberOfTime60-89DaysPastDueNotWorse": 0,
               "RevolvingUtilizationOfUnsecuredLines": 0.01, "DebtRatio": 0.1}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["requires_review"] is True
    if body["predicted_class"] == 0:
        assert body["review_reason"] == "доход не указан"


def test_optional_fields_may_be_omitted(client):
    payload = {k: v for k, v in VALID.items() if k not in ("MonthlyIncome", "NumberOfDependents")}
    assert client.post("/predict", json=payload).status_code == 200


# --- ошибки входа: 422 ---

@pytest.mark.parametrize("field", [k for k in VALID if k not in ("MonthlyIncome", "NumberOfDependents")])
def test_missing_required_field_422(client, field):
    payload = {k: v for k, v in VALID.items() if k != field}
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("age", 10),
    ("age", 200),
    ("age", "abc"),
    ("DebtRatio", -1),
    ("RevolvingUtilizationOfUnsecuredLines", -0.5),
    ("MonthlyIncome", -100),
    ("NumberOfOpenCreditLinesAndLoans", -1),
    ("NumberOfTimes90DaysLate", 99),
    ("NumberOfDependents", -2),
])
def test_invalid_value_422(client, field, value):
    assert client.post("/predict", json={**VALID, field: value}).status_code == 422


def test_unknown_field_422(client):
    assert client.post("/predict", json={**VALID, "extra": 1}).status_code == 422


def test_empty_body_422(client):
    assert client.post("/predict", json={}).status_code == 422


def test_not_json_422(client):
    r = client.post("/predict", content="не json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


# --- модель недоступна ---

def test_no_artifacts_returns_503(broken_client):
    with broken_client(lambda d: None) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json=VALID).status_code == 503
        assert c.get("/model-info").status_code == 503


def test_checksum_mismatch_returns_degraded(broken_client):
    def prepare(target):
        shutil.copy(ROOT / "artifacts" / "pipeline.pkl", target / "pipeline.pkl")
        meta = json.loads((ROOT / "artifacts" / "meta.json").read_text(encoding="utf-8"))
        meta["model_sha256"] = "0" * 64
        (target / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with broken_client(prepare) as c:
        body = c.get("/health").json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False
        assert c.post("/predict", json=VALID).status_code == 503