"""End-to-end on a synthetic dataset with fake encoders and a fake LLM."""
import json
import re

import pandas as pd
import pytest

from arena import annotate, config, datasets, generate, judge, retrieve, score, stats
from arena.config import EmbeddingSpec
from arena.io import read_jsonl
from arena.llm import FakeLLM

from .conftest import HashEncoder, make_dataset

FAKE_SPEC = {"revision": "fake", "family": "fake", "n_parameters": 1}  # a spec for a fake encoder


def fake_generator(system, user):
    """Answers with the first statue phrase it sees in the context; no context → guess."""
    m = re.search(r"its (\w+ \w+ statue)", user)
    return m.group(1) if m else "a bronze horse statue"


def fake_judge(system, user):
    if "Reference answer" in user:
        ref = re.search(r"- (.+)", user).group(1).lower()
        cand = user.rsplit("Candidate answer:", 1)[1].strip().lower()
        return json.dumps({"correct": ref in cand})
    return json.dumps({"faithful": "yes", "relevant": True})


@pytest.fixture
def run_all(tmp_data):
    ds = make_dataset(40)
    datasets.save(ds, [q["qid"] for q in ds.queries], n=40)
    ds = datasets.load("repliqa")
    retrieve.run_bm25(ds, log=lambda *a: None)
    for key, noise in (("good", 0.0), ("bad", 0.25)):
        retrieve.run_embedding(ds, EmbeddingSpec(key, f"fake/{key}", **FAKE_SPEC), HashEncoder(noise=noise, seed=3),
                               log=lambda *a: None)
    gen = FakeLLM(fake_generator, "fake-gen")
    jud = FakeLLM(fake_judge, "fake-judge")
    generate.run(ds, gen, log=lambda *a: None)
    judge.run(ds, jud, log=lambda *a: None)
    score.run_similarity(ds, encoder=lambda t: HashEncoder().encode(t, is_query=False), log=lambda *a: None)
    score.write_trials(ds, log=lambda *a: None)
    return ds, gen, jud


def test_trial_table_shape_and_anchors(run_all):
    ds, gen, jud = run_all
    df = pd.read_parquet(config.dataset_dir("repliqa") / "trials.parquet")
    assert set(df.condition) == {"oracle", "no_context", "bm25", "good", "bad"}
    assert len(df) == 40 * 5 and not df.duplicated(["query_id", "condition"]).any()
    assert (df.block == 0).all()
    anchors = df[df.kind == "anchor"]
    assert anchors["hit@5"].isna().all(), "anchors must not carry retrieval metrics"
    assert (df.loc[df.condition == "oracle", "judge_correct"] == 1).all()
    assert (df.loc[df.condition == "no_context", "judge_correct"] == 0).all()
    assert df.loc[df.condition == "good", "hit@5"].mean() == 1.0
    assert df.judge_status.eq("ok").all()
    # secondary only on trials with context, and never on No-Context
    assert df.loc[df.condition == "no_context", "faithfulness"].isna().all()
    assert df.faithfulness.notna().sum() > 0


def test_resume_does_no_duplicate_work(run_all):
    ds, gen, jud = run_all
    n_gen, n_jud = len(gen.calls), len(jud.calls)
    assert generate.run(ds, gen, log=lambda *a: None) == 0
    assert judge.run(ds, jud, log=lambda *a: None) == 0
    assert len(gen.calls) == n_gen and len(jud.calls) == n_jud


def test_generator_sees_k_chunks_in_rank_order(run_all):
    ds, gen, _ = run_all
    g = [r for r in read_jsonl(config.dataset_dir("repliqa") / "generations.jsonl") if r["condition"] == "bm25"][0]
    run = retrieve.load_runs("repliqa")["bm25"][g["qid"]]
    assert g["context_ids"] == run["ids"][:config.K]


def test_corpus_embedding_is_cached(run_all, tmp_data):
    ds, _, _ = run_all
    files = list((config.CACHE_DIR / "repliqa").glob("*.npy"))
    assert len(files) == 2


def test_vectors_cached_at_one_length_are_not_reused_at_another(tmp_data, monkeypatch):
    """Board step 2: the cache key carries the max length the loaded model really uses."""
    ds = make_dataset(10)
    spec = EmbeddingSpec("minilm-l12", "fake/minilm-l12", **FAKE_SPEC)
    first = retrieve.run_embedding(ds, spec, HashEncoder(max_seq_length=128), log=lambda *a: None)
    monkeypatch.setattr(config, "DATA_DIR", tmp_data / "other-run")  # same cache dir
    second = retrieve.run_embedding(ds, spec, HashEncoder(max_seq_length=512), log=lambda *a: None)
    meta1, meta2 = (json.loads(p.with_suffix(".meta.json").read_text()) for p in (first, second))
    assert "len=128" in meta1["spec"] and "len=512" in meta2["spec"]
    assert meta2["from_cache"] is False
    assert len(list((config.CACHE_DIR / "repliqa").glob("*.npy"))) == 2


def test_minilm_l12_512_is_retrieved_by_default_under_its_own_kind(tmp_data):
    """Board step 3: MiniLM-L12 forced to 512 tokens runs as an extra retriever condition, tagged
    so the analysis can keep it apart."""
    spec = config.roster(["minilm-l12-512"])[0]
    assert spec in config.roster()
    assert spec.hf_id == config.roster(["minilm-l12"])[0].hf_id and spec.max_len == 512
    out = retrieve.run_embedding(make_dataset(10), spec, HashEncoder(), log=lambda *a: None)
    assert json.loads(out.with_suffix(".meta.json").read_text())["kind"] == "sensitivity"
    assert config.condition_kind("minilm-l12-512") == "sensitivity"
    assert config.condition_kind("minilm-l12") == "embedding"


def test_stats_run_on_trials(run_all):
    df = pd.read_parquet(config.dataset_dir("repliqa") / "trials.parquet")
    h = stats.headroom(df, n_boot=200)
    assert h["headroom"] == pytest.approx(1.0) and h["share"]["good"] >= h["share"]["bad"]
    assert len(stats.vs_best(df, n_perm=500, n_boot=200)) == 1 and len(stats.pair_matrix(df, n_boot=200)) == 1
    assert stats.risk_difference(df, query_set="all", cluster="document", n_boot=200)["n_conditions"] == 3
    pv = stats.predictive_validity(df, "hit@5", n_boot=200)
    assert pv["n_conditions"] == 3
    sat = stats.saturation(df, n_boot=100)
    assert sat.iloc[0]["level"] == 1


def test_annotation_roundtrip(run_all):
    ds, _, jud = run_all
    d = config.dataset_dir("repliqa")
    path = annotate.make(ds)
    sheet = pd.read_csv(path)
    assert {"condition", "judge_correct"}.isdisjoint(sheet.columns), "annotation sheet must be blind"
    key = pd.read_csv(d / "annotation_key.csv")
    sheet["human_correct"] = key.judge_correct.values  # perfect agreement
    sheet.to_csv(path, index=False)
    res = annotate.agreement(ds, n_boot=200)
    assert res["val"]["percent_agreement"] == 1.0
    annotate.retest(ds, jud)
    assert annotate.agreement(ds, n_boot=50)["test_retest_identical"] == 1.0


def test_mixed_prompt_hashes_are_refused(run_all):
    d = config.dataset_dir("repliqa")
    rows = list(read_jsonl(d / "judgments.jsonl"))
    rows[0]["prompt_hash"] = "different"
    from arena.io import write_jsonl
    write_jsonl(d / "judgments.jsonl", rows)
    with pytest.raises(ValueError, match="different prompts"):
        score.build_trials(run_all[0])


def test_throughput_is_kept_when_corpus_vectors_come_from_cache(tmp_data, monkeypatch):
    """The smoke run and the main run share the vector cache; the cost tie-breaker (spec §2)
    still needs chunks/s for a model whose vectors were cached by the earlier run."""
    ds = make_dataset(10)
    spec = EmbeddingSpec("good", "fake/good", **FAKE_SPEC)
    first = retrieve.run_embedding(ds, spec, HashEncoder(), log=lambda *a: None)
    meta1 = json.loads(first.with_suffix(".meta.json").read_text())
    monkeypatch.setattr(config, "DATA_DIR", tmp_data / "other-run")  # same cache dir
    second = retrieve.run_embedding(ds, spec, HashEncoder(), log=lambda *a: None)
    meta2 = json.loads(second.with_suffix(".meta.json").read_text())
    assert meta1["chunks_per_second"] > 0
    assert meta2["chunks_per_second"] == meta1["chunks_per_second"]
    assert meta2["embed_seconds"] == meta1["embed_seconds"] and meta2["from_cache"] is True


@pytest.mark.parametrize("native,max_len,expected", [
    (128, None, 128), (256, None, 256), (8192, None, 512), (None, None, 512), (128, 512, 512)])
def test_encoder_reads_at_native_length_capped_at_512_unless_the_spec_sets_one(monkeypatch, native, max_len,
                                                                               expected):
    """Board steps 2 and 3: each model at its own maximum, capped at 512; minilm-l12-512 forces 512."""
    import sentence_transformers

    class Stub:
        def __init__(self, *args, **kwargs):
            self.max_seq_length = native

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Stub)
    enc = retrieve.SentenceTransformerEncoder(EmbeddingSpec("m", "fake/m", max_len=max_len, **FAKE_SPEC))
    assert enc.max_seq_length == expected


def test_a_static_embedding_model_has_no_length_to_cap(monkeypatch):
    """A StaticEmbedding reads every token: its max_seq_length is inf and has no setter."""
    import math

    import sentence_transformers

    class Static:
        def __init__(self, *args, **kwargs):
            pass

        @property
        def max_seq_length(self):
            return math.inf

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Static)
    spec = EmbeddingSpec("static", "fake/static", **FAKE_SPEC)
    enc = retrieve.SentenceTransformerEncoder(spec)
    assert enc.max_seq_length is None
    assert "|len=native|" in spec.fingerprint(enc.max_seq_length)


def test_test_retest_is_reported_on_the_validation_set(run_all):
    """Spec §7: the judge re-scores the validation set; its identical-verdict rate is reported."""
    ds, _, jud = run_all
    d = config.dataset_dir("repliqa")
    annotate.make(ds)
    annotate.retest(ds, jud)
    key = pd.read_csv(d / "annotation_key.csv")
    dev = set(zip(key[key.set == "dev"].query_id, key[key.set == "dev"].condition))
    rows = list(read_jsonl(d / "retest.jsonl"))
    for r in rows:  # the judge flips every development verdict on the re-run
        if (r["qid"], r["condition"]) in dev:
            r["correct"] = 1 - r["correct"]
    from arena.io import write_jsonl
    write_jsonl(d / "retest.jsonl", rows)
    res = annotate.agreement(ds, n_boot=20)
    assert res["test_retest_identical_val"] == 1.0
    assert res["test_retest_n_val"] == 120
    assert res["test_retest_identical"] == pytest.approx(120 / 150)


def test_agreement_uses_the_current_judge_verdicts_after_a_rejudge(run_all):
    """Spec §7: after a prompt revision the judge re-judges; kappa must compare the human labels
    with the NEW verdicts, not with the ones frozen into annotation_key.csv by `annotate --make`."""
    ds, _, _ = run_all
    d = config.dataset_dir("repliqa")
    path = annotate.make(ds)
    key = pd.read_csv(d / "annotation_key.csv")
    sheet = pd.read_csv(path)
    sheet["human_correct"] = key.judge_correct.values  # agrees with the first judge
    sheet.to_csv(path, index=False)
    from arena.io import write_jsonl
    rows = list(read_jsonl(d / "judgments.jsonl"))
    for r in rows:  # revised judge disagrees everywhere
        r["correct"] = 1 - r["correct"]
    write_jsonl(d / "judgments.jsonl", rows)
    assert annotate.agreement(ds, n_boot=20)["val"]["percent_agreement"] == 0.0


def test_rejudge_retries_parse_errors_only(run_all):
    """Board step 5: a verdict is invalid only after one retry, so a second judge run asks again
    for every parse_error verdict and leaves the ok ones alone."""
    ds, _, _ = run_all
    d = config.dataset_dir("repliqa")
    for p in (d / "judgments.jsonl", d / "secondary.jsonl"):
        p.unlink()
    first_run = True

    def flaky_judge(system, user):
        if first_run and "Zorblat0 " in user:
            return "I cannot tell."
        return fake_judge(system, user)

    jud = FakeLLM(flaky_judge, "fake-judge")
    judge.run(ds, jud, secondary=False, log=lambda *a: None)
    first = score.build_trials(ds)
    bad = first[first.judge_status == "parse_error"]
    assert len(bad) == 5 and set(bad.query_id) == {"q000"}

    first_run = False
    n_calls = len(jud.calls)
    assert judge.run(ds, jud, secondary=False, log=lambda *a: None) == 5
    assert all("Zorblat0 " in u for _, u in jud.calls[n_calls:]), "ok verdicts must not be asked again"
    second = score.build_trials(ds)
    assert second.judge_status.eq("ok").all()
    assert judge.run(ds, jud, secondary=False, log=lambda *a: None) == 0


def test_retrieval_is_redone_for_a_sample_that_grew(tmp_data):
    """A run file made for a smaller sample (the 700 before spec amendments §7.1, an old smoke run)
    is not done: generation would find no ranking for the added queries."""
    ds = make_dataset(40)
    small = datasets.Dataset(ds.name, ds.chunks, ds.queries[:20])
    for d in (small, ds):
        retrieve.run_bm25(d, log=lambda *a: None)
        retrieve.run_embedding(d, EmbeddingSpec("good", "fake/good", **FAKE_SPEC), HashEncoder(),
                               log=lambda *a: None)
    runs = retrieve.load_runs("repliqa")
    assert len(runs["bm25"]) == len(runs["good"]) == 40
