
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "0.2.0"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_query_rejects_short_question():
    response = client.post(
        "/query",
        json={
            "question": "hi",
            "method": "hybrid",
            "top_k": 5,
        },
    )

    assert response.status_code == 422


def test_query_rejects_invalid_method():
    response = client.post(
        "/query",
        json={
            "question": "How do I use FastAPI?",
            "method": "invalid",
            "top_k": 5,
        },
    )

    assert response.status_code == 422


def test_answer_rejects_invalid_top_k():
    response = client.post(
        "/answer",
        json={
            "question": "How do I use FastAPI?",
            "method": "hybrid",
            "top_k": 11,
        },
    )

    assert response.status_code == 422
