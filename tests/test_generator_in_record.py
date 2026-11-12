"""The generator is part of every record (spec amendments §0)."""
import pandas as pd
import pytest

from arena import annotate, cli, config, datasets, generate, judge, retrieve, score, stats
from arena.io import read_jsonl, write_jsonl
from arena.llm import FakeLLM

from .conftest import HashEncoder, make_dataset
from .test_pipeline import fake_generator, fake_judge

QUIET = {"log": lambda *a: None}
N = 50  # queries, enough for a val set from one generator; bm25 + two anchors give 3 conditions


def wrong_generator(system, user):
    return "a bronze horse statue"  # never the reference answer


@pytest.fixture
def ds(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "GENERATORS", ("gen-a", "gen-b"))
    monkeypatch.setattr(config, "JUDGES", ("judge-x", "judge-y"))
    data = make_dataset(N)
    datasets.save(data, [q["qid"] for q in data.queries], n=N)
    loaded = datasets.load("repliqa")
    retrieve.run_bm25(loaded, **QUIET)
    return loaded


def gen_a():
    return FakeLLM(fake_generator, "gen-a")


def gen_b():
    return FakeLLM(wrong_generator, "gen-b")


def trials_path():
    return config.dataset_dir("repliqa") / "trials.parquet"


def judge_all(ds, **kw):
    """Every configured judge grades every answer: a trial has a panel verdict only then."""
    for j in config.JUDGES:
        judge.run(ds, FakeLLM(fake_judge, j), **QUIET, **kw)


def test_two_generators_give_two_tagged_trials_per_query_and_condition(ds):
    for g in (gen_a(), gen_b()):
        generate.run(ds, g, **QUIET)
    judge_all(ds)
    score.run_similarity(ds, encoder=lambda t: HashEncoder().encode(t, is_query=False), **QUIET)
    score.write_trials(ds, **QUIET)
    df = pd.read_parquet(trials_path())
    assert len(df) == N * 3 * 2
    assert (df.groupby(["query_id", "condition"]).generator.agg(frozenset) == {"gen-a", "gen-b"}).all()
    assert not df.duplicated(["query_id", "condition", "generator"]).any()
    oracle = df[df.condition == "oracle"].groupby("generator")
    assert oracle.judge_correct.mean().to_dict() == {"gen-a": 1.0, "gen-b": 0.0}
    assert oracle.answer.first().to_dict()["gen-b"] == "a bronze horse statue"
    assert df.semantic_similarity.notna().all()
    assert df.faithfulness.notna().sum() > 0


def test_a_resumed_run_skips_exactly_the_triples_already_done(ds):
    a, b = gen_a(), gen_b()
    assert generate.run(ds, a, limit=4, **QUIET) == 4 * 3
    assert generate.run(ds, a, **QUIET) == (N - 4) * 3
    assert generate.run(ds, a, **QUIET) == 0
    assert generate.run(ds, b, **QUIET) == N * 3, "another generator's rows do not count as done"
    assert len(a.calls) == N * 3


def test_each_judge_gives_its_own_verdict_on_every_generation(ds):
    for g in (gen_a(), gen_b()):
        generate.run(ds, g, **QUIET)
    x, y = FakeLLM(fake_judge, "judge-x"), FakeLLM(fake_judge, "judge-y")
    assert judge.run(ds, x, secondary=False, **QUIET) == N * 3 * 2
    assert judge.run(ds, y, secondary=False, **QUIET) == N * 3 * 2, "another judge's verdicts do not count as done"
    assert judge.run(ds, x, secondary=False, **QUIET) == 0
    rows = list(read_jsonl(config.dataset_dir("repliqa") / "judgments.jsonl"))
    assert {(r["generator"], r["judge"]) for r in rows} == {(g, j) for g in ("gen-a", "gen-b")
                                                            for j in ("judge-x", "judge-y")}


def test_the_trials_table_takes_its_verdict_from_the_tie_break_judge(ds):
    generate.run(ds, gen_a(), **QUIET)
    judge.run(ds, FakeLLM(fake_judge, "judge-x"), secondary=False, **QUIET)
    judge.run(ds, FakeLLM(lambda s, u: '{"correct": false}', "judge-y"), secondary=False, **QUIET)
    df = score.build_trials(ds)
    assert df.loc[df.condition == "oracle", "judge_correct"].eq(1).all()


def test_rows_without_a_generator_read_as_qwen(ds):
    """Every row written before spec amendments §0 came from qwen3.5:9b and does not name it."""
    generate.run(ds, FakeLLM(fake_generator, "qwen3.5:9b"), **QUIET)
    judge_all(ds)
    score.run_similarity(ds, encoder=lambda t: HashEncoder().encode(t, is_query=False), **QUIET)
    d = config.dataset_dir("repliqa")
    for stage in ("generations", "judgments", "secondary", "similarity"):
        path = d / f"{stage}.jsonl"
        write_jsonl(path, [{k: v for k, v in r.items() if k != "generator"} for r in read_jsonl(path)])
    df = score.build_trials(ds)
    assert set(df.generator) == {"qwen3.5:9b"}
    assert df.judge_correct.notna().all() and df.semantic_similarity.notna().all()
    assert df.faithfulness.notna().sum() > 0
    assert generate.run(ds, FakeLLM(fake_generator, "qwen3.5:9b"), **QUIET) == 0
    assert all(judge.run(ds, FakeLLM(fake_judge, j), **QUIET) == 0 for j in config.JUDGES)
    assert score.run_similarity(ds, encoder=lambda t: HashEncoder().encode(t, is_query=False), **QUIET) == 0


ANALYSES = {
    "condition_table": lambda df: stats.condition_table(df, ["judge_correct"], n_boot=10),
    "headroom": lambda df: stats.headroom(df, n_boot=10),
    "headroom_by_block": lambda df: stats.headroom_by_block(df, n_boot=10),
    "pairwise": lambda df: stats.pairwise(df, n_perm=10, n_boot=10),
    "vs_best": lambda df: stats.vs_best(df, n_perm=10, n_boot=10),
    "pair_matrix": lambda df: stats.pair_matrix(df, n_boot=10),
    "sensitivity": lambda df: stats.sensitivity(df, n_boot=10),
    "predictive_validity": lambda df: stats.predictive_validity(df, "hit@5", n_boot=10),
    "risk_difference": lambda df: stats.risk_difference(df, query_set="all", n_boot=10),
    "metric_comparison": lambda df: stats.metric_comparison(df, query_set="all", n_boot=10),
    "bridge": lambda df: stats.bridge(df, query_set="all", n_boot=10),
    "replication": lambda df: stats.replication(df, n_boot=10),
    "pre_registered": lambda df: stats.pre_registered(df, n_boot=10, n_perm=10),
    "saturation": lambda df: stats.saturation(df, n_boot=10),
    "stopping_rule": lambda df: stats.stopping_rule(df, n_boot=10),
    "size_ladders": lambda df: stats.size_ladders(df, n_perm=10, n_boot=10),
    "size_scatter": lambda df: stats.size_scatter(df),
    "ranking_agreement": lambda df: stats.ranking_agreement(df, n_boot=10),
}


@pytest.mark.parametrize("analysis", ANALYSES.values(), ids=ANALYSES.keys())
def test_every_analysis_refuses_a_query_and_condition_twice_within_one_generator(ds, analysis):
    """An analysis covers one generator; keeping one of two rows silently would hide the mix-up."""
    generate.run(ds, gen_a(), **QUIET)
    judge.run(ds, FakeLLM(fake_judge, "judge-x"), secondary=False, **QUIET)
    df = score.build_trials(ds)
    with pytest.raises(ValueError, match="occur twice"):
        analysis(pd.concat([df, df.iloc[:1]]))


def test_every_analysis_function_is_covered():
    public = {name for name, f in vars(stats).items()
              if callable(f) and getattr(f, "__module__", None) == stats.__name__ and not name.startswith("_")}
    helpers = {"wide", "complete", "retriever_conditions", "embedding_conditions", "boot_indices", "ci", "holm",
               "icc1", "disattenuate", "minimum_detectable_difference", "claims_table", "in_blocks"}
    assert public - helpers == set(ANALYSES)


def test_cli_runs_every_generator_and_judge_unless_one_is_named(ds, monkeypatch):
    made = []

    def fake_llm(model):
        made.append(model)
        return FakeLLM(fake_judge if model.startswith("judge") else fake_generator, model)

    monkeypatch.setattr(cli, "_llm", fake_llm)
    cli.main(["generate", "--dataset", "repliqa", "--generator", "gen-b"])
    assert {r["generator"] for r in read_jsonl(config.dataset_dir("repliqa") / "generations.jsonl")} == {"gen-b"}
    cli.main(["generate", "--dataset", "repliqa"])
    cli.main(["judge", "--dataset", "repliqa", "--judge", "judge-y", "--no-secondary"])
    cli.main(["judge", "--dataset", "repliqa", "--no-secondary"])
    assert made == ["gen-b", "gen-a", "gen-b", "judge-y", "judge-x", "judge-y"]
    with pytest.raises(SystemExit):
        cli.main(["generate", "--dataset", "repliqa", "--generator", "not-configured"])


def test_judge_validation_keeps_the_generators_apart(ds):
    for g in (gen_a(), gen_b()):
        generate.run(ds, g, **QUIET)
    jud = FakeLLM(fake_judge, "judge-x")
    judge_all(ds, secondary=False)
    score.write_trials(ds, **QUIET)
    path = annotate.make(ds)
    key = pd.read_csv(config.dataset_dir("repliqa") / "annotation_key.csv")
    assert set(key.generator) == {"gen-a", "gen-b"}
    sheet = pd.read_csv(path)
    sheet["human_correct"] = key.judge_correct.values
    sheet.to_csv(path, index=False)
    assert annotate.agreement(ds, n_boot=20)["val"]["percent_agreement"] == 1.0
    annotate.retest(ds, jud)
    assert annotate.agreement(ds, n_boot=20)["test_retest_identical"] == 1.0


def test_an_annotation_key_and_retest_without_a_generator_read_as_qwen(ds):
    """The pilot's key and retest were made before spec amendments §0."""
    generate.run(ds, FakeLLM(fake_generator, "qwen3.5:9b"), **QUIET)
    jud = FakeLLM(fake_judge, "judge-x")
    judge_all(ds, secondary=False)
    score.write_trials(ds, **QUIET)
    path = annotate.make(ds)
    d = config.dataset_dir("repliqa")
    key = pd.read_csv(d / "annotation_key.csv")
    key.drop(columns="generator").to_csv(d / "annotation_key.csv", index=False)
    sheet = pd.read_csv(path)
    sheet["human_correct"] = key.judge_correct.values
    sheet.to_csv(path, index=False)
    assert annotate.agreement(ds, n_boot=20)["val"]["percent_agreement"] == 1.0
    assert annotate.retest(ds, jud) == len(key)
    retest = d / "retest.jsonl"
    write_jsonl(retest, [{k: v for k, v in r.items() if k != "generator"} for r in read_jsonl(retest)])
    assert annotate.agreement(ds, n_boot=20)["test_retest_identical"] == 1.0
    assert annotate.retest(ds, jud) == 0
