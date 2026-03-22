import os
import pytest


def test_config_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LANGSEARCH_API_KEY", "test-key")
    monkeypatch.delenv("SESSION_TTL_SECONDS", raising=False)
    monkeypatch.delenv("AGENT_MAX_ITERATIONS", raising=False)
    monkeypatch.delenv("EXTRACT_MAX_CHARS", raising=False)
    import importlib
    import backend.config as cfg
    importlib.reload(cfg)
    assert cfg.SESSION_TTL_SECONDS == 1800
    assert cfg.AGENT_MAX_ITERATIONS == 15
    assert cfg.EXTRACT_MAX_CHARS == 8000


def test_config_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import importlib
    import unittest.mock as mock
    import backend.config as cfg
    with mock.patch("dotenv.load_dotenv", return_value=None):
        with pytest.raises(KeyError):
            importlib.reload(cfg)
