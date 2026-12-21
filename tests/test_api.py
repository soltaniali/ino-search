import pytest
from fastapi.testclient import TestClient

from search.api import create_app
from search.catalog import Catalog
from search.engine import Engine


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Engine(Catalog.load()))) as client:
        yield client


def test_contract_and_grounded_fields(client):
    body = {
        "query": "comfortable waterproof shoes for walking",
        "limit": 10,
        "filters": {"category": "shoes", "max_price": 5000000},
    }
    response = client.post("/search", json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == body["query"] and data["latency_ms"] >= 0
    assert data["mode"] in ("lexical", "hybrid")
    assert 0 < len(data["results"]) <= 10
    for hit in data["results"]:
        assert {"id", "type", "title", "score", "matched_signals", "score_breakdown"} <= hit.keys()
        assert sum(hit["score_breakdown"].values()) == pytest.approx(hit["score"], abs=1e-3)
        if hit["type"] == "product":
            assert hit["price"] <= 5000000 and hit["category"] == "shoes"
            assert hit.get("snippet")
        else:
            assert hit["product_ids"] and hit["source"]["platform"]
    if data["mode"] == "hybrid":
        assert data["results"][0]["id"] == "p06"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": " "},
        {"query": "?!"},
        {"query": "x" * 257},
        {"query": "walk", "limit": 0},
        {"query": "walk", "limit": True},
        {"query": "walk", "limit": 51},
        {"query": "walk", "filters": {"category": " "}},
        {"query": "walk", "filters": {"price": 1}},
        {"query": "walk", "filters": {"max_price": -1}},
        {"query": "walk", "filters": {"available": "yes"}},
    ],
)
def test_bad_requests_have_structured_errors(client, body):
    response = client.post("/search", json=body)
    assert (
        response.status_code == 422 and response.json()["detail"][0]["loc"][0] == "body"
    )


def test_empty_results_without_relaxation(client):
    for body in [
        {"query": "xyzzyquuxterm"},
        {"query": "shoes", "filters": {"category": "spaceships"}},
        {"query": "shoes", "filters": {"max_price": 0}},
    ]:
        response = client.post("/search", json=body)
        assert response.status_code == 200 and response.json()["results"] == []


def test_no_download_required_for_offline_api(tmp_path):
    with TestClient(create_app(Engine(Catalog.load(), tmp_path))) as offline:
        assert offline.get("/health").json()["mode"] == "lexical"
        assert offline.get("/ready").status_code == 503
        data = offline.post("/search", json={"query": "Ember", "limit": 1}).json()
        assert data["mode"] == "lexical" and len(data["results"]) == 1
        assert data["results"][0]["matched_signals"] == ["lexical"]


def test_persian_contract_and_readiness(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert client.get("/ready").status_code == (
        200 if health.json()["model_loaded"] else 503
    )
    query = "كفش Nike Air Force ۱ سفيد سایز ٤٢"
    result = client.post(
        "/search",
        json={
            "query": query,
            "filters": {"category": "كفش", "max_price": "۲٬۹۰۰٬۰۰۰", "available": True},
        },
    )
    assert result.status_code == 200
    assert result.json()["query"] == query
    assert result.json()["results"][0]["id"] == "p01"
    assert "نایکی" in result.json()["results"][0]["title"]
    for bad in ["۲۳٬۴۵", "-۱", "۲ میلیون", "۱.۵"]:
        assert (
            client.post(
                "/search", json={"query": "کفش", "filters": {"max_price": bad}}
            ).status_code
            == 422
        )
