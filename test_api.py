import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from src.app.api import create_app


@pytest.fixture(scope="module")
def client(predictor):
    return TestClient(create_app(predictor))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/model").json()
    assert body["selected_model"] == "Boosting: price + category"


def test_predict(client):
    response = client.post("/predict", json={"price_usd": 40, "category": "Books"})
    assert response.status_code == 200
    assert 0 < response.json()["probability"] < 1


def test_predict_rejects_unknown_category(client):
    response = client.post("/predict", json={"price_usd": 40, "category": "Cars"})
    assert response.status_code == 422


def test_predict_rejects_bad_price(client):
    response = client.post("/predict", json={"price_usd": -5, "category": "Books"})
    assert response.status_code == 422


def test_what_if_returns_one_row_per_change(client):
    response = client.post(
        "/what-if", json={"price_usd": 100, "category": "Toys", "changes_pct": [-10, 0, 10]})
    assert response.status_code == 200
    rows = response.json()["results"]
    assert [r["price_change_pct"] for r in rows] == [-10, 0, 10]
