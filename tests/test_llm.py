"""Tests for src.llm environment overrides and cache-key stability."""

from __future__ import annotations

import yaml

from src.llm import CONFIG_PATH, LLMClient, OllamaProvider


def test_ollama_url_defaults_to_config_and_preserves_cache_key(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOPILOT_OLLAMA_URL", raising=False)
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    expected_url = str(cfg.get("llm", {}).get("base_url", "http://localhost:11434")).rstrip("/")

    client_default = LLMClient(
        _cache_dir=tmp_path / "cache1",
        _log_db_path=tmp_path / "log1.db",
    )
    assert isinstance(client_default._provider, OllamaProvider)
    assert client_default._provider.base_url == expected_url

    messages = [{"role": "user", "content": "hello"}]
    key_default = client_default._cache_key(messages, 0.2, 100, 0)

    monkeypatch.setenv("AUTOPILOT_OLLAMA_URL", "http://host.docker.internal:11434/")
    client_override = LLMClient(
        _cache_dir=tmp_path / "cache2",
        _log_db_path=tmp_path / "log2.db",
    )
    assert isinstance(client_override._provider, OllamaProvider)
    assert client_override._provider.base_url == "http://host.docker.internal:11434"
    key_override = client_override._cache_key(messages, 0.2, 100, 0)

    assert key_override == key_default
