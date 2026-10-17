"""Judge panel with majority vote (spec amendments §1.1, issue 07)."""
import numpy as np
import pytest

from arena import config, datasets, generate, judge, relabel, retrieve, score, stats
from arena.io import read_jsonl, write_jsonl
from arena.llm import FakeLLM

from .conftest import make_dataset
from .test_pipeline import fake_generator, fake_judge

# (tie-break judge t, judge a, judge b) -> panel verdict; "x" = invalid verdict. Read off the spec table:
# 3 valid -> majority; 2 valid that agree -> theirs; 2 that disagree -> t's if t is one of them; 0-1 valid -> none
PANEL_TABLE = {
    "000": 0, "001": 0, "010": 0, "011": 1, "100": 0, "101": 1, "110": 1, "111": 1,
    "00x": 0, "11x": 1, "01x": 0, "10x": 1,
    "0x0": 0, "1x1": 1, "0x1": 0, "1x0": 1,
    "x00": 0, "x11": 1, "x01": None, "x10": None,
    "0xx": None, "1xx": None, "x0x": None, "x1x": None, "xx0": None, "xx1": None, "xxx": None,
}


@pytest.mark.parametrize("votes,expected", PANEL_TABLE.items())
def test_panel_rule(votes, expected):
    v = {name: None if c == "x" else int(c) for name, c in zip(("t", "a", "b"), votes)}
    assert judge.panel_verdict(v, tie_break="t") == expected


def test_the_table_covers_every_combination():
    assert len(PANEL_TABLE) == 27


def test_a_single_judge_decides_alone():
    assert judge.panel_verdict({"t": 1}, tie_break="t") == 1
    assert judge.panel_verdict({"t": None}, tie_break="t") is None


def test_fleiss_kappa_matches_a_worked_example():
    # per trial, judges voting 1: 3, 0, 2, 1 of 3 -> P_i = 1, 1, 1/3, 1/3; P = 2/3; p_1 = p_0 = 0.5, P_e = 0.5
    ratings = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 0], [1, 0, 0]])
    assert stats.fleiss_kappa(ratings) == pytest.approx(1 / 3)


@pytest.fixture
def three_judges(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "JUDGES", ("judge-t", "judge-a", "judge-b"))
    data = make_dataset(10)
    datasets.save(data, [q["qid"] for q in data.queries], n=10)
    relabel.run("repliqa")
    ds = datasets.load("repliqa")
    retrieve.run_bm25(ds, log=lambda *a: None)
    generate.run(ds, FakeLLM(fake_generator, "fake-gen"), log=lambda *a: None)
    judge.run(ds, FakeLLM(fake_judge, "judge-t"), log=lambda *a: None)
    judge.run(ds, FakeLLM(fake_judge, "judge-a"), secondary=False, log=lambda *a: None)
    judge.run(ds, FakeLLM(lambda s, u: "hard to say", "judge-b"), secondary=False, log=lambda *a: None)
    return ds


def test_three_judges_give_a_panel_verdict_and_one_column_each(three_judges):
    df = score.build_trials(three_judges)
    assert {"verdict_judge_t", "verdict_judge_a", "verdict_judge_b"} <= set(df.columns)
    assert df.verdict_judge_b.isna().all()  # unreadable: invalid, the other two agree
    assert (df.judge_status == "ok").all() and (df.judge_correct == df.verdict_judge_t).all()
    assert stats.judge_agreement(df)["n_trials"] == 0  # Fleiss needs every judge's verdict


def test_trials_without_a_panel_verdict_are_marked(three_judges, monkeypatch):
    monkeypatch.setattr(config, "JUDGES", ("judge-b", "judge-a", "judge-t"))  # tie-break is unreadable
    path = config.dataset_dir("repliqa") / "judgments.jsonl"
    rows = list(read_jsonl(path))
    write_jsonl(path, [{**r, "correct": 1 - r["correct"]} if r["judge"] == "judge-a" else r for r in rows])
    df = score.build_trials(three_judges)
    assert (df.judge_status == "no_panel_verdict").all() and df.judge_correct.isna().all()


def test_a_trial_that_a_judge_has_not_graded_yet_is_missing(three_judges):
    path = config.dataset_dir("repliqa") / "judgments.jsonl"
    write_jsonl(path, [r for r in read_jsonl(path) if r["judge"] != "judge-a"])
    df = score.build_trials(three_judges)
    assert (df.judge_status == "missing").all() and df.judge_correct.isna().all()


def test_a_run_reports_fleiss_kappa_among_the_judges(three_judges):
    path = config.dataset_dir("repliqa") / "judgments.jsonl"
    t_rows = {(r["qid"], r["condition"]): r for r in read_jsonl(path) if r["judge"] == "judge-t"}
    contrary = [{**r, "judge": "judge-b", "correct": 1 - r["correct"], "status": "ok"} for r in t_rows.values()]
    write_jsonl(path, [*read_jsonl(path), *contrary])  # judge-b now always contradicts the other two
    agreement = stats.judge_agreement(score.build_trials(three_judges))
    assert agreement["n_trials"] == 30 and agreement["fleiss_kappa"] < 0  # every trial splits 2 to 1
