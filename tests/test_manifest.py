import json

from arena import config, manifest, prompts


def test_manifest_records_everything_spec_10_asks_for(tmp_data):
    runs = config.dataset_dir("repliqa") / "runs"
    runs.mkdir(parents=True)
    (runs / "bge-small.meta.json").write_text(json.dumps({"condition": "bge-small", "hf_id": "BAAI/bge-small-en-v1.5"}))
    m = manifest.build("repliqa", digest=lambda model: f"sha256:{model}")
    assert m["packages"].keys() >= {"sentence-transformers", "bm25s", "torch", "transformers"}
    assert m["retrieval_runs"]["bge-small"]["hf_id"] == "BAAI/bge-small-en-v1.5"
    assert m["generator"] == {"model": config.GENERATOR_MODEL, "digest": f"sha256:{config.GENERATOR_MODEL}",
                              "options": config.GEN_OPTIONS}
    assert m["judge"]["digest"] == f"sha256:{config.JUDGE_MODEL}"
    assert m["prompts"]["hashes"] == prompts.PROMPT_HASHES
    assert m["seeds"] == {"query_sample": 0, "generator": 42, "judge": 42, "annotation": config.ANNOTATION_SEED,
                          "analysis_bootstrap": 0}
    assert m["k"] == 5 and m["cutoffs"] == [5, 10] and m["bm25"] == config.BM25
    assert m["n_queries"] == 700 and m["chunk_words"] == 250 and m["secondary_every"] == 5


def test_manifest_is_written_as_json(tmp_data):
    path = manifest.write("repliqa", digest=lambda model: None)
    assert json.loads(path.read_text())["k"] == 5
