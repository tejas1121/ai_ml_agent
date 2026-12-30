"""Tests for src.llm environment overrides and cache-key stability."""

from __future__ import annotations

import yaml

from src.llm import CONFIG_PATH, LLMClient, OllamaProvider, ProviderResponse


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
    assert client_default.model == str(cfg.get("llm", {}).get("model", "qwen2.5-coder:7b"))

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


def test_cache_does_not_share_responses_between_models(tmp_path):
    class CountingProvider:
        def __init__(self, response):
            self.response = response
            self.calls = 0

        def chat(self, messages, temperature, max_tokens, seed, **kwargs):
            self.calls += 1
            return self.response

    cache_dir = tmp_path / "shared-cache"
    provider_7b = CountingProvider(ProviderResponse("answer from 7b", 1, 1))
    provider_14b = CountingProvider(ProviderResponse("answer from 14b", 1, 1))
    common = {
        "_cache_dir": cache_dir,
        "_log_db_path": tmp_path / "calls.db",
    }
    client_7b = LLMClient(
        model="qwen2.5-coder:7b",
        _provider=provider_7b,
        **common,
    )
    client_14b = LLMClient(
        model="qwen2.5-coder:14b",
        _provider=provider_14b,
        **common,
    )
    messages = [{"role": "user", "content": "same request"}]

    result_7b = client_7b.chat(messages)
    result_14b = client_14b.chat(messages)

    assert result_7b.text == "answer from 7b"
    assert result_14b.text == "answer from 14b"
    assert not result_14b.cached
    assert provider_7b.calls == provider_14b.calls == 1


def test_model_and_timeout_override_configured_ollama(tmp_path):
    client = LLMClient(
        model="qwen2.5-coder:14b",
        timeout=1800,
        _cache_dir=tmp_path / "cache",
        _log_db_path=tmp_path / "calls.db",
    )

    assert isinstance(client._provider, OllamaProvider)
    assert client.model == client._provider.model == "qwen2.5-coder:14b"
    assert client.timeout == client._provider.timeout == 1800
