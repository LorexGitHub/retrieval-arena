"""The generator is part of every record (spec amendments §0, issue 06)."""
import pandas as pd
import pytest

from arena import annotate, config, datasets, generate, judge, relabel, retrieve, score, stats
from arena.io import read_jsonl, write_jsonl
from arena.llm import FakeLLM

from .conftest import make_dataset
from .test_pipeline import fake_generator, fake_judge

QUIET = {"log": lambda *a: None}


@pytest.fixture
def ds(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "GENERATORS", ("gen-a", "gen-b"))
    monkeypatch.setattr(config, "JUDGES", ("judge-x",))
    data = make_dataset(10)
    datasets.save(data, [q["qid"] for q in data.queries], n=10)
    relabel.run("repliqa")
    loaded = datasets.load("repliqa")
    retrieve.run_bm25(loaded, **QUIET)
    return loaded


def gen_a():
    return FakeLLM(fake_generator, "gen-a")


def gen_b():
    return FakeLLM(lambda system, user: "a bronze horse statue", "gen-b")  # never right


def test_two_generators_give_two_trials_per_query_and_condition(ds):
    for g in (gen_a(), gen_b()):
        generate.run(ds, g, **QUIET)
    judge.run(ds, FakeLLM(fake_judge, "judge-x"), **QUIET)
    score.write_trials(ds, **QUIET)
    df = pd.read_parquet(config.dataset_dir("repliqa") / "trials.parquet")
    assert len(df) == 10 * 3 * 2
    assert (df.groupby(["query_id", "condition"]).generator.apply(set) == {"gen-a", "gen-b"}).all()
    oracle = df[df.condition == "oracle"].groupby("generator").judge_correct.mean()
    assert oracle.to_dict() == {"gen-a": 1.0, "gen-b": 0.0}


def test_a_resumed_run_skips_exactly_the_triples_already_done(ds):
    a = gen_a()
    assert generate.run(ds, a, **QUIET) == 30
    assert generate.run(ds, a, **QUIET) == 0
    assert generate.run(ds, gen_b(), **QUIET) == 30
    jud = FakeLLM(fake_judge, "judge-x")
    assert judge.run(ds, jud, secondary=False, **QUIET) == 60
    assert judge.run(ds, jud, secondary=False, **QUIET) == 0


def test_rows_without_a_generator_read_as_the_generator_that_wrote_them(ds):
    """Before spec amendments §0 every row came from qwen3.5:9b; verdict rows did not name it."""
    generate.run(ds, FakeLLM(fake_generator, "qwen3.5:9b"), **QUIET)
    judge.run(ds, FakeLLM(fake_judge, "judge-x"), secondary=False, **QUIET)
    path = config.dataset_dir("repliqa") / "judgments.jsonl"
    write_jsonl(path, [{k: v for k, v in r.items() if k != "generator"} for r in read_jsonl(path)])
    df = score.build_trials(ds)
    assert set(df.generator) == {"qwen3.5:9b"} and df.judge_correct.notna().all()
    assert judge.run(ds, FakeLLM(fake_judge, "judge-x"), secondary=False, **QUIET) == 0


@pytest.mark.parametrize("analysis", [
    lambda df: stats.condition_table(df, ["judge_correct"], n_boot=10),
    lambda df: stats.headroom(df, n_boot=10),
    lambda df: stats.pairwise(df, n_perm=10, n_boot=10),
    lambda df: stats.sensitivity(df, n_boot=10),
    lambda df: stats.predictive_validity(df, "hit@5", n_boot=10),
    lambda df: stats.compare_metrics(df, ["hit@5", "mrr@5"], n_boot=10),
    lambda df: stats.saturation(df, n_boot=10),
])
def test_every_analysis_refuses_a_query_and_condition_twice_within_one_generator(ds, analysis):
    """Spec amendments §0: an analysis covers one generator; a doubled pair must not be dropped silently."""
    generate.run(ds, gen_a(), **QUIET)
    judge.run(ds, FakeLLM(fake_judge, "judge-x"), secondary=False, **QUIET)
    df = score.build_trials(ds)
    doubled = pd.concat([df, df.assign(generator="gen-a")])
    with pytest.raises(ValueError, match="twice"):
        analysis(doubled)


def test_judge_validation_keeps_the_generators_apart(ds):
    for g in (gen_a(), gen_b()):
        generate.run(ds, g, **QUIET)
    jud = FakeLLM(fake_judge, "judge-x")
    judge.run(ds, jud, secondary=False, **QUIET)
    score.write_trials(ds, **QUIET)
    path = annotate.make(ds)
    key = pd.read_csv(config.dataset_dir("repliqa") / "annotation_key.csv")
    sheet = pd.read_csv(path)
    sheet["human_correct"] = key.judge_correct.values  # the human agrees with the judge on every item
    sheet.to_csv(path, index=False)
    assert set(key.generator) == {"gen-a", "gen-b"}
    assert annotate.agreement(ds, n_boot=20)["val"]["percent_agreement"] == 1.0
    annotate.retest(ds, jud)
    assert annotate.agreement(ds, n_boot=20)["test_retest_identical"] == 1.0
