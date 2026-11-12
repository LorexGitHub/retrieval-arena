import json

from arena import config, manifest, prompts


def test_manifest_records_everything_spec_10_asks_for(tmp_data):
    runs = config.dataset_dir("repliqa") / "runs"
    runs.mkdir(parents=True)
    (runs / "bge-small.meta.json").write_text(json.dumps({"condition": "bge-small", "hf_id": "BAAI/bge-small-en-v1.5"}))
    m = manifest.build("repliqa", digest=lambda model: f"sha256:{model}")
    assert m["packages"].keys() >= {"sentence-transformers", "bm25s", "torch", "transformers"}
    assert m["retrieval_runs"]["bge-small"]["hf_id"] == "BAAI/bge-small-en-v1.5"
    assert m["generators"] == {"options": config.GEN_OPTIONS, "digests": {g: f"sha256:{g}" for g in config.GENERATORS}}
    assert m["judges"] == {"options": config.JUDGE_OPTIONS, "tie_break": config.JUDGES[0],
                           "digests": {j: f"sha256:{j}" for j in config.JUDGES}}
    assert m["prompts"]["hashes"] == prompts.PROMPT_HASHES
    assert m["seeds"] == {"query_sample": 0, "query_sample_second_draw": 1, "generator": 42, "judge": 42,
                          "annotation": config.ANNOTATION_SEED,
                          "analysis_bootstrap": 0}
    assert m["k"] == 5 and m["cutoffs"] == [1, 3, 5, 10] and m["bm25"] == config.BM25
    assert m["n_queries"] == 1400 and m["n_exploration"] == 150
    assert m["chunk_words"] == 250 and m["secondary_every"] == 5


def test_manifest_is_written_as_json(tmp_data):
    path = manifest.write("repliqa", digest=lambda model: None)
    assert json.loads(path.read_text())["k"] == 5


def test_manifest_pins_every_dataset_and_model_revision(tmp_data):
    m = manifest.build("repliqa", digest=lambda model: None)
    assert m["datasets"] == {name: {"hf_id": d.hf_id, "split": d.split, "revision": d.revision}
                             for name, d in config.DATASETS.items()}
    specs = config.roster() + list(config.FALLBACKS.values())  # roster, sensitivity conditions, fallbacks
    assert set(m["embedding_roster"]) == {s.key for s in specs}
    for s in specs:
        assert len(s.revision) == 40 and m["embedding_roster"][s.key]["revision"] == s.revision
        assert f"@{s.revision}" in m["embedding_roster"][s.key]["fingerprint"]
        assert {k: m["embedding_roster"][s.key][k] for k in ("block", "family", "n_parameters", "dtype")} == \
            {"block": s.block, "family": s.family, "n_parameters": s.n_parameters, "dtype": s.dtype}
    nomic = config.roster(["nomic"])[0]
    assert len(nomic.code_revision) == 40 and m["embedding_roster"]["nomic"]["code_revision"] == nomic.code_revision
    assert m["similarity_model"] == {"hf_id": config.SIMILARITY_MODEL, "revision": config.SIMILARITY_REVISION}


def test_a_rewrite_without_ollama_keeps_the_recorded_digests(tmp_data):
    manifest.write("repliqa", digest=lambda model: f"sha256:{model}")  # check-models, Ollama up
    m = json.loads(manifest.write("repliqa", digest=lambda model: None).read_text())  # score, Ollama down
    assert m["generators"]["digests"] == {g: f"sha256:{g}" for g in config.GENERATORS}
    assert m["judges"]["digests"] == {j: f"sha256:{j}" for j in config.JUDGES}
    m = json.loads(manifest.write("repliqa", digest=lambda model: "sha256:new").read_text())  # a model re-pulled
    assert set(m["generators"]["digests"].values()) == {"sha256:new"}
