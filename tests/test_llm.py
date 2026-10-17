import urllib.error

import pytest

from arena import config, llm


@pytest.mark.parametrize("name,family", [
    ("qwen3.5:9b", "qwen"), ("gemma4:12b", "gemma"), ("qwen3.5:9b-q4_K_M", "qwen"),
    ("hf.co/bartowski/Llama-3.1-8B-Instruct-GGUF:Q4_K_M", "llama"), ("llama3.1:8b", "llama")])
def test_model_family(name, family):
    assert llm.model_family(name) == family


def test_the_spec_generators_and_judges_pass():
    llm.check_families(config.GENERATORS, config.JUDGES)


@pytest.mark.parametrize("generators,judges", [
    (("nemotron-3-nano:4b", "qwen3.5:9b"), ("gemma4:12b", "qwen3:14b")),  # a judge from the second generator's family
    (("qwen3.5:9b",), ("gemma4:12b", "llama3.3:70b", "gemma3:27b")),  # two judges from one family
])
def test_a_judge_must_not_share_a_family_with_any_generator_or_other_judge(generators, judges):
    """Spec §4 and spec amendments §0: against self-preference and against one family voting twice."""
    with pytest.raises(llm.LLMError, match="same family"):
        llm.check_families(generators, judges)


def test_llama31_8b_generator_is_refused():
    """Spec §4: MIRAGE filtered its queries with Llama-3.1-8B, so it cannot be a generator."""
    with pytest.raises(llm.LLMError, match="Llama-3.1-8B"):
        llm.check_families(("qwen3.5:9b", "llama3.1:8b"), ("gemma4:12b",))


def test_retries_back_off_exponentially(monkeypatch):
    waits = []
    client = llm.OllamaLLM("m", retries=4, wait_s=5, max_wait_s=12, log=lambda *a: None, sleep=waits.append)

    def boom(*a, **k):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(client, "_post", boom)
    with pytest.raises(llm.LLMError, match="failed 4 times"):
        client.chat("s", "u", options={})
    assert waits == [5, 10, 12]  # no pointless wait after the last attempt


def test_retry_recovers_after_a_crash(monkeypatch):
    calls = []

    def flaky(path, body, method="POST"):
        calls.append(path)
        if len(calls) == 1:
            raise ConnectionError("server crashed")
        return {"message": {"content": " ok "}, "model": "m"}
    client = llm.OllamaLLM("m", log=lambda *a: None, sleep=lambda s: None)
    monkeypatch.setattr(client, "_post", flaky)
    assert client.chat("s", "u", options={})["text"] == "ok" and len(calls) == 2
