"""api/recommend.py: /careers, /profile/parse, /recommend (app riêng chỉ có router này, không cần Ollama/Qdrant)."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.recommend import router


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as c:
        yield c


def test_careers_lists_skills_and_sources(client):
    data = client.get("/careers").json()
    ids = {c["id"] for c in data["careers"]}
    assert ids == {"data_analyst", "data_engineer", "data_scientist", "ml_engineer", "bi_analyst"}
    da = next(c for c in data["careers"] if c["id"] == "data_analyst")
    assert da["skills"][0]["weight"] == 1.0 and da["sources"][0]["url"].startswith("https://")


def test_career_detail(client):
    r = client.get("/careers/Data Engineer", params={"cohort": "2026", "limit": 5}).json()
    assert r["id"] == "data_engineer" and len(r["courses"]) == 5
    assert client.get("/careers/phi-cong").status_code == 404
    assert client.get("/careers/DE", params={"cohort": "2019"}).status_code == 422


def test_profile_parse(client):
    r = client.post("/profile/parse", json={"text": "Mình khóa 2023 đang học kỳ 5, rớt Hệ cơ sở dữ liệu, Máy học 8.5"})
    body = r.json()
    assert body["extracted"]["failed"] == ["2101436"] and body["analysis"]["credits_owed"] == 4
    assert body["analysis"]["gpa4"] is not None


def test_recommend_from_structured_profile_and_text(client):
    r = client.post("/recommend", json={"profile": {"cohort": "2026", "career_goal": "Data Scientist"},
                                        "text": "mình sắp vào học kỳ 4"})
    body = r.json()
    assert r.status_code == 200 and body["career"]["id"] == "data_scientist"
    assert [s["semester"] for s in body["roadmap"]][0] == 4 and body["validation"]["valid"]
    assert "| Học kỳ |" in body["markdown"]


def test_recommend_rejects_bad_profile(client):
    assert client.post("/recommend", json={"profile": {"cohort": "2019"}}).status_code == 422
    assert client.post("/recommend", json={"profile": {"career_goal": "Phi công"}}).status_code == 422
