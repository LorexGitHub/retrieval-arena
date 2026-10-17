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
