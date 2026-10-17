"""`--set exploration | confirmation` restricts generate, judge and similarity to one query set
(spec amendments §7.1)."""
import pandas as pd
import pytest

from arena import cli, config, datasets, relabel, retrieve, score
from arena.io import read_jsonl
from arena.llm import FakeLLM

from .conftest import HashEncoder, make_dataset
from .test_pipeline import fake_generator, fake_judge

EXPLORATION = {f"q{i:03d}" for i in range(0, 40, 2)}


@pytest.fixture
def two_sets(tmp_data, monkeypatch):
    datasets.save(make_dataset(40), sorted(EXPLORATION), n=40)  # the 20 odd qids are drawn: confirmation
    relabel.run("repliqa")
    retrieve.run_bm25(datasets.load("repliqa"), log=lambda *a: None)
    gen, jud = FakeLLM(fake_generator, "fake-gen"), FakeLLM(fake_judge, "fake-judge")
    monkeypatch.setattr(cli, "_llm", lambda model: gen if model == config.GENERATOR_MODEL else jud)
    return gen, jud


def qids(stage: str) -> set[str]:
    return {r["qid"] for r in read_jsonl(config.dataset_dir("repliqa") / f"{stage}.jsonl")}


def test_generate_answers_only_the_selected_set(two_sets):
    cli.main(["generate", "--dataset", "repliqa", "--set", "exploration"])
    assert qids("generations") == EXPLORATION


def test_judge_gives_verdicts_only_on_the_selected_set(two_sets):
    cli.main(["generate", "--dataset", "repliqa"])
    cli.main(["judge", "--dataset", "repliqa", "--set", "exploration"])
    assert qids("judgments") == EXPLORATION
    cli.main(["judge", "--dataset", "repliqa", "--set", "confirmation"])
    assert qids("judgments") == qids("generations") and len(qids("generations")) == 40


def test_similarity_scores_only_the_selected_set(two_sets):
    cli.main(["generate", "--dataset", "repliqa"])
    encoder = lambda texts: HashEncoder().encode(texts, is_query=False)  # noqa: E731
    score.run_similarity(datasets.load("repliqa", "confirmation"), encoder=encoder, log=lambda *a: None)
    assert qids("similarity") == {f"q{i:03d}" for i in range(1, 40, 2)}
    score.run_similarity(datasets.load("repliqa", "exploration"), encoder=encoder, log=lambda *a: None)
    rows = list(read_jsonl(config.dataset_dir("repliqa") / "similarity.jsonl"))
    assert len(rows) == 40 * 3 and all(r["semantic_similarity"] is not None for r in rows)


def test_the_trial_table_carries_the_flag(two_sets):
    """score always writes every trial; the analysis selects a set by this column."""
    cli.main(["generate", "--dataset", "repliqa"])
    cli.main(["judge", "--dataset", "repliqa", "--no-secondary"])
    score.write_trials(datasets.load("repliqa"), log=lambda *a: None)
    df = pd.read_parquet(config.dataset_dir("repliqa") / "trials.parquet")
    assert len(df) == 40 * 3 and set(df.loc[df.exploration, "query_id"]) == EXPLORATION
