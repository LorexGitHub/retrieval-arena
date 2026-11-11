import numpy as np
import pytest
import sentence_transformers

from arena import config, retrieve


def test_encoder_loads_the_pinned_revision(monkeypatch):
    calls = []

    class FakeST:
        def __init__(self, hf_id, **kw):
            calls.append((hf_id, kw))
            self.max_seq_length = 512

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    mpnet = config.roster(["mpnet"])[0]
    retrieve.SentenceTransformerEncoder(mpnet)
    assert calls == [(mpnet.hf_id, {"device": "cpu", "revision": mpnet.revision, "trust_remote_code": False})]


def test_nomic_fetches_its_remote_code_at_the_pinned_commit(monkeypatch):
    """sentence-transformers drops code_revision from model_kwargs, so nomic's remote code came from
    main of nomic-ai/nomic-bert-2048. Main equals the pin today, so only the requested revision shows it."""
    import transformers.dynamic_module_utils as dmu
    from huggingface_hub import try_to_load_from_cache
    nomic = config.roster(["nomic"])[0]
    if not isinstance(try_to_load_from_cache(nomic.hf_id, "model.safetensors", revision=nomic.revision), str):
        pytest.skip("nomic weights at the pinned revision are not in the local Hugging Face cache")
    fetched = []
    fetch = dmu.get_cached_module_file
    monkeypatch.setattr(dmu, "get_cached_module_file",
                        lambda repo, file, **kw: fetched.append((repo, kw.get("revision"))) or fetch(repo, file, **kw))
    retrieve.SentenceTransformerEncoder(nomic)
    assert fetched and set(fetched) == {("nomic-ai/nomic-bert-2048", nomic.code_revision)}


def test_a_16_bit_model_loads_in_its_dtype_and_keys_its_cache_on_it(monkeypatch):
    calls = []

    class FakeST:
        def __init__(self, hf_id, **kw):
            calls.append(kw)
            self.max_seq_length = 512

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    qwen = config.roster(["qwen3-4b"])[0]
    retrieve.SentenceTransformerEncoder(qwen)
    assert calls[0]["model_kwargs"] == {"dtype": "bfloat16"}
    assert "|dtype=bfloat16|" in qwen.fingerprint(512)
    assert "dtype" not in config.roster(["mpnet"])[0].fingerprint(384)


class _Encoder:
    def __init__(self, vecs, max_seq_length=256):
        self.vecs, self.max_seq_length = vecs, max_seq_length

    def encode(self, texts, *, is_query):
        return self.vecs[:len(texts)]


def test_the_load_check_reports_length_dimension_and_speed():
    vecs = np.eye(8, 384, dtype=np.float32)
    out = retrieve.load_and_encode(config.roster(["minilm-l6"])[0], lambda spec: _Encoder(vecs))
    assert out["ok"] and out["max_seq_length"] == 256 and out["dimension"] == 384
    assert out["seconds_per_chunk"] >= 0 and out["error"] is None


@pytest.mark.parametrize("vecs, error", [
    (lambda np: np.zeros((8, 4), np.float32), "vectors are not unit length"),
    (lambda np: np.full((8, 4), np.nan, np.float32), "vectors are not unit length"),
    (lambda np: np.eye(7, 4, dtype=np.float32), "7 vectors for 8 chunks"),
])
def test_the_load_check_fails_on_unusable_vectors(vecs, error):
    out = retrieve.load_and_encode(config.roster(["minilm-l6"])[0], lambda spec: _Encoder(vecs(np)))
    assert not out["ok"] and out["error"] == error


def test_the_load_check_reports_a_model_that_does_not_load():
    def broken(spec):
        raise OSError("no such revision")
    out = retrieve.load_and_encode(config.roster(["minilm-l6"])[0], broken)
    assert not out["ok"] and out["error"] == "OSError: no such revision"


def _unit(rng, shape):
    v = rng.standard_normal(shape).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("copy_id, ok", [("y/copy", False), ("x/a", True)])
def test_the_load_check_stops_on_one_model_under_two_names(monkeypatch, capsys, copy_id, ok):
    """The guard compares models with different Hugging Face ids (first-hpc-run-problems.md, problem 5)."""
    from arena import cli
    rng = np.random.default_rng(0)
    same, other = _unit(rng, (200, 16)), _unit(rng, (200, 16))
    specs = [config.EmbeddingSpec(k, h, revision="fake", family="fake", n_parameters=1)
             for k, h in (("a", "x/a"), ("copy", copy_id), ("b", "z/b"))]
    vecs = {"a": same, "copy": same, "b": other}
    real = retrieve.load_and_encode
    monkeypatch.setattr(retrieve, "load_and_encode",
                        lambda spec, **kw: real(spec, lambda s: _Encoder(vecs[s.key]), **kw))
    assert cli._check_embeddings(specs, probes=[f"chunk {i}" for i in range(200)]) is ok
    out = capsys.readouterr().out
    assert ("DUPLICATE" in out and "copy" in out.split("DUPLICATE")[1]) is not ok

def test_vectors_are_normalised_in_float32_whatever_the_model_dtype(monkeypatch):
    """A bfloat16 model's own normalisation leaves norms off by about 0.4 %; the encoder renormalises."""
    rough = (np.random.default_rng(0).standard_normal((3, 64)) * 3).astype(np.float16)

    class FakeST:
        def __init__(self, hf_id, **kw):
            self.max_seq_length = 512

        def encode(self, texts, normalize_embeddings, **kw):
            assert not normalize_embeddings
            return rough[:len(texts)]

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    vecs = retrieve.SentenceTransformerEncoder(config.roster(["qwen3-4b"])[0]).encode(["a", "b", "c"], is_query=False)
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-6)
