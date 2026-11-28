"""The label sample of 150 trials and the rater sheets (spec amendments §3.2, §3.3)."""
import re
from pathlib import Path

import pandas as pd
import pytest

from arena import annotate, cli, config
from arena.io import read_jsonl, write_jsonl

GENS = ("gen-a", "gen-b", "gen-c")
BLOCK_0 = [*config.ANCHORS, config.BM25_KEY, *(s.key for s in config.ROSTER)]
BLIND = {"condition", "generator", "dataset", "judge_correct", "verdict", "correct", "query_id", "qid", "kind"}
QUERIES = {"repliqa": 150, "mirage": 60}  # exploration queries per dataset; RepLiQA as in the run


def write_dataset(name, n_exploration, n_confirmation=10):
    d = config.dataset_dir(name)
    queries = [{"qid": f"{name}-q{i:03d}", "query": f"{name} question {i}?", "answers": [f"answer {i}", f"alt {i}"],
                "gold": [f"{name}-d{i}#0"], "exploration": i < n_exploration}
               for i in range(n_exploration + n_confirmation)]
    write_jsonl(d / "queries.jsonl", queries)
    write_jsonl(d / "corpus.jsonl", [{"id": f"{name}-d0#0", "text": "a chunk"}])
    conditions = [*BLOCK_0, "minilm-l12-512"]  # the sensitivity condition is not in block 0
    write_jsonl(d / "generations.jsonl", [
        {"qid": q["qid"], "condition": c, "generator": g, "answer": f"{g} says {c} for {q['qid']}"}
        for g in GENS for c in conditions for q in queries])


@pytest.fixture
def labels(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "GENERATORS", GENS)
    for name, n in QUERIES.items():
        write_dataset(name, n)
    annotate.make_sample()
    d = config.labels_dir()
    return pd.read_csv(d / "annotation.csv"), pd.read_csv(d / "annotation_key.csv")


def test_the_sample_follows_the_strata(labels):
    sheet, key = labels
    assert len(sheet) == len(key) == 150 and list(sheet.item) == list(range(1, 151))
    assert key.groupby("generator").size().to_dict() == dict.fromkeys(GENS, 50)
    for _, k in key.groupby("generator"):
        assert k.groupby("dataset").size().to_dict() == {"repliqa": 35, "mirage": 15}
        assert k.groupby("set").size().to_dict() == {"dev": 10, "val": 40}
        assert k[k.set == "dev"].groupby("dataset").size().to_dict() == {"repliqa": 7, "mirage": 3}


def test_no_context_gets_about_four_times_the_share_of_any_other_condition(labels):
    """Weight 4 since 2026-11-12 (first-HPC-run problem 1): 36 of 150 trials are No-Context."""
    _, key = labels
    assert set(key.condition) == set(BLOCK_0)
    per_condition = key.condition.value_counts()
    others = per_condition.drop("no_context")
    assert others.max() - others.min() <= 1, "the other conditions are spread as evenly as the counts allow"
    assert 3.6 <= per_condition["no_context"] / others.mean() <= 4.6


def test_trials_come_from_the_exploration_queries_and_spread_over_them(labels):
    _, key = labels
    assert key.query_id.str.extract(r"-q(\d+)$")[0].astype(int).lt(key.dataset.map(QUERIES)).all()
    assert not key.duplicated(["dataset", "query_id"]).any(), "every query is labelled at most once"


def test_the_sheet_is_blind_and_the_key_finds_each_answer(labels):
    sheet, key = labels
    assert list(sheet.columns) == ["item", "set", "question", "reference", "answer", "human_correct"]
    assert sheet.human_correct.isna().all()
    m = sheet.merge(key, on=["item", "set"])
    assert (m.answer == m.generator + " says " + m.condition + " for " + m.query_id).all()
    assert (m.reference == m.query_id.str.extract(r"-q0*(\d+)$")[0].map(lambda i: f"answer {i} | alt {i}")).all()
    assert (sheet.set.iloc[:30] == "dev").all(), "raters label the dev items first (§3.3)"


def test_drawing_refuses_to_overwrite_a_sample(labels):
    before = (config.labels_dir() / "annotation.csv").read_bytes()
    with pytest.raises(FileExistsError):
        annotate.make_sample()
    assert (config.labels_dir() / "annotation.csv").read_bytes() == before


def test_the_draw_is_reproducible(labels):
    _, key = labels
    for p in config.labels_dir().iterdir():
        p.unlink()
    annotate.make_sample()
    pd.testing.assert_frame_equal(pd.read_csv(config.labels_dir() / "annotation_key.csv"), key)


def test_rater_sheets_share_items_in_their_own_order(labels):
    sheet, _ = labels
    a = pd.read_csv(annotate.make_rater("anna"))
    b = pd.read_csv(annotate.make_rater("ben"))
    for r in (a, b):
        assert list(r.columns) == list(sheet.columns) and BLIND.isdisjoint(r.columns)
        assert r.human_correct.isna().all()
        pd.testing.assert_frame_equal(r.sort_values("item").reset_index(drop=True), sheet)
        assert (r.set.iloc[:30] == "dev").all()
    assert list(a.item) != list(sheet.item) and list(a.item) != list(b.item)


def test_a_rater_sheet_is_never_overwritten(labels):
    path = annotate.make_rater("anna")
    with pytest.raises(FileExistsError):
        annotate.make_rater("anna")
    for bad in ("../anna", "key"):  # annotation_key.csv is the key
        with pytest.raises(ValueError):
            annotate.make_rater(bad)
    assert path.exists()


def test_the_cli_draws_the_sample_and_writes_rater_sheets(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "GENERATORS", GENS)
    for name, n in QUERIES.items():
        write_dataset(name, n)
    cli.main(["annotate", "--make"])
    cli.main(["annotate", "--make-rater", "anna"])
    assert {p.name for p in config.labels_dir().iterdir()} == {"annotation.csv", "annotation_key.csv",
                                                                "annotation_anna.csv"}


def test_a_dataset_without_enough_exploration_trials_stops_the_draw(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "GENERATORS", GENS)
    write_dataset("repliqa", 60)
    write_dataset("mirage", 40)
    d = config.dataset_dir("mirage")
    (d / "generations.jsonl").write_text("")  # mirage not generated yet
    with pytest.raises(ValueError, match="mirage"):
        annotate.make_sample()
    assert not (config.labels_dir() / "annotation.csv").exists()


RULE = Path(__file__).resolve().parent.parent / "docs" / "labelling-rule.md"


def test_the_labelling_rule_fits_one_page_and_quotes_no_labelled_trial():
    text = RULE.read_text(encoding="utf-8")
    assert len(text.split()) <= 650
    trial_run = Path(__file__).resolve().parent.parent / "data" / "trial-run" / "repliqa" / "annotation.csv"
    if not trial_run.exists():
        pytest.skip("the trial run's labels are not present")
    norm = lambda s: re.sub(r"\W+", " ", str(s)).strip().lower()  # noqa: E731
    page = norm(text)
    labelled = pd.read_csv(trial_run)
    quoted = [s for col in ("question", "reference", "answer") for s in labelled[col]
              if len(norm(s)) >= 12 and norm(s) in page]
    assert not quoted


def test_a_generator_that_has_not_answered_every_exploration_trial_stops_the_draw(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "GENERATORS", GENS)
    for name, n in QUERIES.items():
        write_dataset(name, n)
    path = config.dataset_dir("mirage") / "generations.jsonl"
    rows = [r for r in read_jsonl(path) if not (r["generator"] == "gen-b" and r["qid"] == "mirage-q007")]
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="gen-b"):
        annotate.make_sample()
    assert not (config.labels_dir() / "annotation.csv").exists()
