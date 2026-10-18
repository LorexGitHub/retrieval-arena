"""LLM transport: Ollama's native /api/chat, plus a fake for tests."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol

from . import config


class LLMError(RuntimeError):
    pass


def model_family(name: str) -> str:
    """Model family from an Ollama tag: leading letters of the model name, lower-cased
    ("qwen3.5:9b" -> "qwen", "hf.co/org/Llama-3.1-8B-GGUF:Q4" -> "llama")."""
    base = name.split(":", 1)[0].rsplit("/", 1)[-1]
    m = re.match(r"[A-Za-z]+", base)
    return m.group(0).lower() if m else base.lower()


def _is_llama31_8b(name: str) -> bool:
    n = name.lower().replace("-", "").replace("_", "")
    return model_family(name) == "llama" and "3.1" in n and "8b" in n


def check_families(generators: tuple[str, ...], judges: tuple[str, ...]) -> None:
    """Spec §4 and spec amendments §0: no generator is Llama-3.1-8B (MIRAGE filtered with it), and
    every judge comes from a family apart from every generator (self-preference) and every other judge."""
    for g in generators:
        if _is_llama31_8b(g):
            raise LLMError(f"generator {g!r} is Llama-3.1-8B, which MIRAGE used to filter its queries (spec §4)")
    for i, j in enumerate(judges):
        for other in (*generators, *judges[:i]):
            if model_family(other) == model_family(j):
                raise LLMError(f"judge {j!r} and {other!r} are from the same family ({model_family(j)}); "
                               f"every judge needs a family of its own (spec amendments §0)")


def reasoning_text(message: dict) -> str:
    """Reasoning a model returned although thinking is off: Ollama's `thinking` field, or a <think>
    block in the answer, closed or cut off by the output limit."""
    block = re.search(r"<think>(.*?)(?:</think>|$)", message.get("content", ""), re.DOTALL)
    return ((message.get("thinking") or "") + (block.group(1) if block else "")).strip()


class LLM(Protocol):
    model: str

    def chat(self, system: str, user: str, *, options: dict, schema: dict | None = None) -> dict: ...


class OllamaLLM:
    """Retries with exponential back-off (wait_s, 2*wait_s, ... capped at max_wait_s): the pilot saw
    the server crash 4 times in ~770 calls and come back after a restart."""

    def __init__(self, model: str, url: str | None = None, retries: int = 8, wait_s: float = 10.0,
                 max_wait_s: float = 300.0, timeout_s: float = 600.0, log: Callable = print,
                 sleep: Callable[[float], None] = time.sleep):
        self.model, self.url, self.retries, self.timeout_s, self.log = model, url or config.OLLAMA_URL, retries, timeout_s, log
        self.wait_s, self.max_wait_s, self.sleep = wait_s, max_wait_s, sleep

    def _post(self, path: str, body: dict | None, method: str = "POST") -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read())

    def chat(self, system: str, user: str, *, options: dict, schema: dict | None = None) -> dict:
        body = {"model": self.model, "stream": False, "think": False, "keep_alive": "30m", "options": options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema is not None:
            body["format"] = schema
        last: Exception | None = None
        for attempt in range(self.retries):
            t0 = time.time()
            try:
                d = self._post("/api/chat", body)
                return {"text": d["message"]["content"].strip(), "wall_s": round(time.time() - t0, 3),
                        "prompt_tokens": d.get("prompt_eval_count"), "output_tokens": d.get("eval_count"),
                        "model": d.get("model", self.model), "reasoning": reasoning_text(d["message"])}
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise LLMError(f"model {self.model!r} not found in Ollama: run `ollama pull {self.model}`") from e
                if e.code < 500 and e.code not in (408, 429):  # refused: asking again gets the same answer
                    raise LLMError(f"Ollama refused the request to {self.model!r}: HTTP {e.code} "
                                   f"{e.read().decode(errors='replace')}") from e
                last = e
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                last = e
            if attempt + 1 == self.retries:
                break
            wait = min(self.wait_s * 2 ** attempt, self.max_wait_s)
            self.log(f"  ollama error ({last}); retry {attempt + 1}/{self.retries - 1} in {wait:.0f}s")
            self.sleep(wait)
        raise LLMError(f"Ollama failed {self.retries} times: {last}")

    def digest(self) -> str | None:
        try:
            tags = self._post("/api/tags", None, method="GET")
        except Exception:
            return None
        for m in tags.get("models", []):
            if m.get("name") == self.model or m.get("model") == self.model:
                return m.get("digest")
        return None

    def ping(self) -> None:
        try:
            self._post("/api/tags", None, method="GET")
        except Exception as e:
            raise LLMError(f"Ollama not reachable at {self.url} ({e}). Start the Ollama app first.") from e


class FakeLLM:
    """Deterministic stand-in. `responder(system, user) -> str`."""

    def __init__(self, responder: Callable[[str, str], str], model: str = "fake"):
        self.responder, self.model = responder, model
        self.calls: list[tuple[str, str]] = []

    def chat(self, system: str, user: str, *, options: dict, schema: dict | None = None) -> dict:
        self.calls.append((system, user))
        return {"text": self.responder(system, user), "wall_s": 0.0, "prompt_tokens": len(user.split()),
                "output_tokens": 1, "model": self.model, "reasoning": ""}

    def digest(self) -> str:
        return "fake"

    def ping(self) -> None:
        pass
