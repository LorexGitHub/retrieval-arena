"""`check-models`: before the HPC run, the six models get the run's own request over 20 trials
(spec amendments §2.2, §9 step 2; issue 08). Ollama is faked at its HTTP API."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from arena import cli, config, datasets

from .conftest import make_dataset

GENERATORS, JUDGES = config.GENERATORS, config.JUDGES  # the spec's six, before tmp_data swaps in fakes


def answer(body):
    model = body["model"]
    content = '{"correct": true}' if model in JUDGES else "red fox statue"
    return 200, {"model": model, "message": {"role": "assistant", "content": content}, "done": True}


class FakeOllama(ThreadingHTTPServer):
    """GET /api/tags lists `pulled` with a digest each; POST /api/chat records the body and returns
    `reply(body)` as (HTTP status, JSON)."""

    def __init__(self, reply=answer, pulled=(*GENERATORS, *JUDGES)):
        super().__init__(("127.0.0.1", 0), Handler)
        self.reply, self.pulled, self.bodies = reply, pulled, []
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def sent_to(self, model):
        return [b for b in self.bodies if b["model"] == model]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send({"models": [{"name": m, "model": m, "digest": f"sha256:{m}"} for m in self.server.pulled]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        self.send(*reversed(self.server.reply(body)))

    def send(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def check(tmp_data, monkeypatch):
    """Runs `check-models` against a FakeOllama and returns (exit code, report by model, server)."""
    monkeypatch.setattr(config, "GENERATORS", GENERATORS)
    monkeypatch.setattr(config, "JUDGES", JUDGES)
    data = make_dataset(12)
    datasets.save(data, [q["qid"] for q in data.queries], n=12)
    servers = []

    def run(**fake):
        server = FakeOllama(**fake)
        servers.append(server)
        monkeypatch.setattr(config, "OLLAMA_URL", server.url)
        code = cli.main(["check-models", "--dataset", "repliqa"])
        report = json.loads((config.dataset_dir("repliqa") / "model_check.json").read_text())
        return code, {r["model"]: r for r in report}, server

    yield run
    for s in servers:
        s.shutdown()
        s.server_close()


def test_every_model_gets_the_runs_request_over_twenty_trials(check):
    code, report, server = check()
    assert code == 0
    assert list(report) == [*GENERATORS, *JUDGES]
    for model, row in report.items():
        assert row["accepted"] and row["reasoning"] == 0 and row["error"] is None
        assert row["digest"] == f"sha256:{model}"
        assert row["requests"] == (20 if model in GENERATORS else 60)  # every judge grades every answer
    manifest = json.loads((config.dataset_dir("repliqa") / "manifest.json").read_text())
    assert manifest["generators"]["digests"] == {g: f"sha256:{g}" for g in GENERATORS}
    assert manifest["judges"]["digests"] == {j: f"sha256:{j}" for j in JUDGES}

    def without_model(model):
        return [{k: v for k, v in b.items() if k != "model"} for b in server.sent_to(model)]
    first = without_model(GENERATORS[0])
    assert all(without_model(g) == first for g in GENERATORS[1:])
    assert sum("Context:" in b["messages"][1]["content"] for b in first) == 10  # 10 queries, Oracle and No-Context
    for b in server.bodies:
        assert b["think"] is False
        assert b["options"] == (config.GEN_OPTIONS if b["model"] in GENERATORS else config.JUDGE_OPTIONS)


def test_reasoning_text_a_refused_request_and_a_missing_model_fail_the_check(check):
    def reply(body):
        model = body["model"]
        if model == "qwen3.5:9b":
            return 200, {"model": model, "message": {"content": "Paris", "thinking": "The user asks"}}
        if model == "nemotron-3-nano:4b":  # thinking cut off by the output limit, so no closing tag
            return 200, {"model": model, "message": {"content": "<think>Okay, the user asks about"}}
        if model == "granite4.1:30b":
            return 400, {"error": '"granite4.1:30b" does not support thinking'}
        if model == "mistral-small3.2:24b":
            return 404, {"error": 'model "mistral-small3.2:24b" not found, try pulling it first'}
        return answer(body)

    code, report, _ = check(reply=reply, pulled=[m for m in (*GENERATORS, *JUDGES) if m != "mistral-small3.2:24b"])
    assert code == 1
    assert report["qwen3.5:9b"]["reasoning"] == 20 and report["qwen3.5:9b"]["reasoning_sample"] == "The user asks"
    assert report["nemotron-3-nano:4b"]["reasoning"] == 20
    granite = report["granite4.1:30b"]
    assert not granite["accepted"] and granite["requests"] == 1  # refused at once, not retried
    assert "does not support thinking" in granite["error"]
    mistral = report["mistral-small3.2:24b"]
    assert not mistral["accepted"] and mistral["digest"] is None and "ollama pull" in mistral["error"]
    assert report["gemma4:12b"]["accepted"] and report["gemma4:12b"]["requests"] == 40  # the answers that came back


@pytest.mark.parametrize("message,reasoning", [
    ({"content": "Paris"}, ""),
    ({"content": "Paris", "thinking": " The user asks "}, "The user asks"),
    ({"content": "<think>\nThe user asks\n</think>\nParis"}, "The user asks"),
    ({"content": "<think>The user asks about"}, "The user asks about"),
    ({"content": "<think>\n\n</think>\n\nParis"}, ""),  # an empty block is no reasoning
])
def test_reasoning_text(message, reasoning):
    from arena.llm import reasoning_text
    assert reasoning_text(message) == reasoning
