"""The request check of the six models before the HPC run (spec amendments §2.2, §9 step 2; issue 08)."""
import json
import urllib.error

import pytest

from arena import config, datasets, model_check, relabel
from arena.llm import OllamaLLM

from .conftest import make_dataset

SIX = {"GENERATORS": ("nemotron-3-nano:4b", "qwen3.5:9b", "granite4.1:30b"),
       "JUDGES": ("gemma4:12b", "llama3.3:70b", "mistral-small3.2:24b")}


class FakeOllama:
    """Ollama's HTTP API at the _post seam; `reply(model, body)` gives the message or raises."""

    def __init__(self, reply=lambda model, body: {"content": '{"correct": true}'}):
        self.reply, self.bodies = reply, []

    def post(self, llm, path, body, method="POST"):
        if path == "/api/tags":
            return {"models": [{"name": m, "digest": f"sha256:{m}"} for m in (*config.GENERATORS, *config.JUDGES)]}
        self.bodies.append(body)
        return {"message": self.reply(body["model"], body), "model": body["model"]}


@pytest.fixture
def ds(tmp_data, monkeypatch):
    for name, models in SIX.items():
        monkeypatch.setattr(config, name, models)
    data = make_dataset(12)
    datasets.save(data, [q["qid"] for q in data.queries], n=12)
    relabel.run("repliqa")
    return datasets.load("repliqa")


def run(monkeypatch, ds, fake):
    monkeypatch.setattr(OllamaLLM, "_post", lambda self, path, body, method="POST": fake.post(self, path, body, method))
    return {r["model"]: r for r in model_check.run(ds, log=lambda *a: None)}


def test_every_model_gets_twenty_requests_and_the_generators_the_identical_one(monkeypatch, ds):
    fake = FakeOllama()
    report = run(monkeypatch, ds, fake)
    assert set(report) == {*SIX["GENERATORS"], *SIX["JUDGES"]}
    assert all(r["requests"] == 20 and r["accepted"] and not r["reasoning"] for r in report.values())
    assert report["granite4.1:30b"]["digest"] == "sha256:granite4.1:30b"
    by_model = {}
    for b in fake.bodies:
        by_model.setdefault(b["model"], []).append(json.dumps({k: v for k, v in b.items() if k != "model"}))
    gens = [by_model[g] for g in SIX["GENERATORS"]]
    assert gens[0] == gens[1] == gens[2]
    assert all(b["think"] is False and b["options"] == config.GEN_OPTIONS
               for b in fake.bodies if b["model"] in SIX["GENERATORS"])


def test_reasoning_text_and_a_refused_request_are_reported(monkeypatch, ds):
    def reply(model, body):
        if model == "qwen3.5:9b":
            return {"content": "Paris", "thinking": "The user asks about ..."}
        if model == "nemotron-3-nano:4b":
            return {"content": "<think>let me see</think>Paris"}
        if model == "granite4.1:30b":
            raise urllib.error.HTTPError("url", 400, '"granite4.1:30b" does not support thinking', {}, None)
        return {"content": '{"correct": true}'}

    report = run(monkeypatch, ds, FakeOllama(reply))
    assert report["qwen3.5:9b"]["reasoning"] and report["nemotron-3-nano:4b"]["reasoning"]
    assert not report["granite4.1:30b"]["accepted"] and "400" in report["granite4.1:30b"]["error"]
    assert model_check.passed(report.values()) is False
    assert report["gemma4:12b"]["accepted"] and not report["gemma4:12b"]["reasoning"]
