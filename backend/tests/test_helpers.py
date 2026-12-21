
import pytest

from app.services.answer_generation_service import is_abstention
from app.services.retrieval_service import tokenize


@pytest.mark.parametrize(
    "answer",
    [
        "I can't answer your question about India.",
        "I do not have enough information to answer.",
        "The documentation evidence does not provide information "
        "on the capital of India.",
        "The provided passages do not cover geographical information.",
    ],
)
def test_detects_abstention(answer):
    assert is_abstention(answer) is True


def test_supported_answer_is_not_abstention():
    answer = (
        "Use the @app.get('/') decorator to define "
        "a GET endpoint in FastAPI."
    )

    assert is_abstention(answer) is False


def test_tokenize_preserves_technical_identifiers():
    tokens = tokenize(
        "docker run container_name port 3000"
    )

    assert "docker" in tokens
    assert "run" in tokens
    assert "container_name" in tokens
    assert "3000" in tokens
