import pytest


@pytest.fixture(autouse=True)
def offline_model(monkeypatch):
    """Tests always use the offline model, even if a real key is set."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
