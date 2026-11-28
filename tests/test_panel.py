"""A panel of judges decides each verdict by majority vote (spec amendments §1.1, §1.4)."""
import json

import numpy as np
import pandas as pd
import pytest

from arena import annotate, cli, config, datasets, generate, judge, retrieve, score
from arena.llm import FakeLLM

from .conftest import make_dataset
from .test_pipeline import fake_generator, fake_judge

QUIET = {"log": lambda *a: None}
N = 50  # queries: 150 trials, enough for the 30 dev and 120 val items of the label sample

# Votes of the tie-break judge t and judges a and b -> panel verdict; "x" is a verdict still unreadable
# after the retry. Read off the table of spec amendments §1.1.
PANEL_RULE = {
    # 3 valid: the majority
    "000": 0, "001": 0, "010": 0, "011": 1, "100": 0, "101": 1, "110": 1, "111": 1,
    # 2 valid that agree: their verdict; 2 that disagree: t's if t is one of them, otherwise none
    "00x": 0, "11x": 1, "01x": 0, "10x": 1,
    "0x0": 0, "1x1": 1, "0x1": 0, "1x0": 1,
    "x00": 0, "x11": 1, "x01": None, "x10": None,
    # 0 or 1 valid: none
    "0xx": None, "1xx": None, "x0x": None, "x1x": None, "xx0": None, "xx1": None, "xxx": None,
}


def test_the_rule_table_covers_every_combination_of_0_1_and_invalid():
    assert len(PANEL_RULE) == 3 ** 3


@pytest.mark.parametrize("votes,expected", PANEL_RULE.items())
def test_panel_rule(votes, expected):
    v = {name: None if c == "x" else int(c) for name, c in zip("tab", votes)}
    assert judge.panel_verdict(v, tie_break="t") == expected


@pytest.mark.parametrize("vote", [0, 1, None])
def test_a_panel_of_one_judge_decides_alone(vote):
    """Spec amendments §1.3: gemma4:12b alone is the fallback outcome and the trial run's judge."""
    assert judge.panel_verdict({"t": vote}, tie_break="t") == vote


def test_verdict_columns_are_named_after_the_judge():
    assert judge.verdict_column("gemma4:12b") == "verdict_gemma4_12b"
    assert judge.verdict_column("mistral-small3.2:24b") == "verdict_mistral_small3_2_24b"


def test_alpha_matches_a_worked_example():
    # judges voting 1 per trial: 3, 3, 2, 0, 1 of 3. The split trials add 1 to each off-diagonal
    # coincidence, so D_o = 4; n_1 = 9, n_0 = 6, n = 15: alpha = 1 - 14 * 4 / (225 - 81 - 36) = 13/27
    ratings = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 0], [0, 0, 0], [1, 0, 0]])
    assert annotate.krippendorff_alpha(ratings) == pytest.approx(13 / 27)


def test_alpha_matches_krippendorffs_examples():
    """Krippendorff (2011), Computing Krippendorff's Alpha-Reliability: example A (binary, two
    observers), example C (nominal, four observers, 12 units, 7 missing values)."""
    a = np.array([[0, 1, 0, 0, 0, 0, 0, 0, 1, 0], [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]]).T
    assert round(annotate.krippendorff_alpha(a), 3) == 0.095
    n = np.nan
    c = np.array([[1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
                  [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n], [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]]).T
    assert round(annotate.krippendorff_alpha(c), 3) == 0.743


def test_alpha_on_a_two_by_two_table_is_close_to_cohens_kappa():
    """70 agree on 0, 14 and 2 disagree, 34 agree on 1: alpha 0.708 where Cohen's kappa gives 0.710."""
    a = np.repeat([0, 0, 1, 1], [70, 14, 2, 34])
    b = np.repeat([0, 1, 0, 1], [70, 14, 2, 34])
    assert round(annotate.krippendorff_alpha(np.c_[a, b]), 3) == 0.708
    ci = annotate.alpha_ci(pd.Series(a), pd.Series(b), pd.Series(range(120)), n_boot=200, seed=0)
    assert ci["alpha"] == 0.708 and ci["alpha_95ci"][0] < 0.708 < ci["alpha_95ci"][1]


def unreadable(system, user):
    return "hard to say"


def contrary(system, user):
    """Always calls the opposite of fake_judge on correctness."""
    v = json.loads(fake_judge(system, user))
    return json.dumps({"correct": not v["correct"]} if "correct" in v else v)


@pytest.fixture
def ds(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "JUDGES", ("judge-t", "judge-a", "judge-b"))
    data = make_dataset(N)
    datasets.save(data, [q["qid"] for q in data.queries], n=N)
    loaded = datasets.load("repliqa")
    retrieve.run_bm25(loaded, **QUIET)
    generate.run(loaded, FakeLLM(fake_generator, "fake-gen"), **QUIET)
    return loaded


def run_judges(ds, monkeypatch, responders: dict) -> pd.DataFrame:
    """One run of the judge stage, every configured judge in turn, then the trials table."""
    monkeypatch.setattr(cli, "_llm", lambda model: FakeLLM(responders[model], model))
    cli.main(["judge", "--dataset", "repliqa"])
    score.write_trials(ds, **QUIET)
    return pd.read_parquet(config.dataset_dir("repliqa") / "trials.parquet")


def test_three_judges_give_a_panel_verdict_and_a_column_each_when_one_is_unreadable(ds, monkeypatch):
    judges = {"judge-t": fake_judge, "judge-a": fake_judge, "judge-b": unreadable}
    first = run_judges(ds, monkeypatch, judges)
    assert first.judge_status.eq("parse_error").all(), "judge-b's verdicts are not invalid before the retry"
    assert first.judge_correct.isna().all()

    df = run_judges(ds, monkeypatch, judges)  # the retry; judge-b stays unreadable
    assert {"verdict_judge_t", "verdict_judge_a", "verdict_judge_b"} <= set(df.columns)
    assert df.verdict_judge_b.isna().all()
    assert df.judge_status.eq("ok").all()
    assert df.groupby("condition").judge_correct.mean().to_dict() == {"bm25": 1.0, "no_context": 0.0, "oracle": 1.0}


def test_a_trial_without_a_panel_verdict_is_marked(ds, monkeypatch):
    """The tie-break judge stays unreadable after the retry and the other two disagree."""
    judges = {"judge-t": unreadable, "judge-a": fake_judge, "judge-b": contrary}
    run_judges(ds, monkeypatch, judges)
    df = run_judges(ds, monkeypatch, judges)
    assert (df.verdict_judge_a == 1 - df.verdict_judge_b).all()
    assert df.judge_status.eq("no_panel_verdict").all() and df.judge_correct.isna().all()


def test_a_trial_has_no_panel_verdict_while_the_judges_so_far_leave_it_open(ds, monkeypatch):
    responders = {"judge-t": fake_judge, "judge-a": contrary}
    monkeypatch.setattr(cli, "_llm", lambda model: FakeLLM(responders[model], model))
    for j in responders:
        cli.main(["judge", "--dataset", "repliqa", "--judge", j])
    df = score.build_trials(ds)
    assert df.judge_status.eq("missing").all() and df.judge_correct.isna().all()


def test_a_run_reports_alpha_among_the_judges(ds, monkeypatch):
    # judge-b contradicts the other two on every trial, so each of the T = 150 splits 2 to 1 and adds 1 to
    # each off-diagonal coincidence. Per query oracle and bm25 get two 1-votes, no_context one:
    # n_1 = 5T/3, n_0 = 4T/3, n = 3T, alpha = 1 - (3T - 1) 2T / (40 T^2 / 9) = 1 - 18 * 449 / 6000 = -0.347
    run_judges(ds, monkeypatch, {"judge-t": fake_judge, "judge-a": fake_judge, "judge-b": contrary})
    logged = []
    score.write_trials(ds, log=logged.append)
    assert "alpha': -0.347" in logged[-1] and "n_trials': 150" in logged[-1]
    annotate.make(ds)
    assert annotate.agreement(ds, n_boot=20)["among_judges"] == {"alpha": -0.347, "n_trials": 150}


def test_agreement_reports_alpha_per_judge_and_retests_the_tie_break_judge(ds, monkeypatch):
    """Spec amendments §1.4. The tie-break judge is outvoted on every trial, so its retest must be
    compared with its own votes, not with the panel verdicts."""
    run_judges(ds, monkeypatch, {"judge-t": contrary, "judge-a": fake_judge, "judge-b": fake_judge})
    d = config.dataset_dir("repliqa")
    path = annotate.make(ds)
    sheet = pd.read_csv(path)
    sheet["human_correct"] = pd.read_csv(d / "annotation_key.csv").judge_correct.values  # agrees with the panel
    sheet.to_csv(path, index=False)
    annotate.retest(ds, FakeLLM(contrary, "judge-t"))
    res = annotate.agreement(ds, n_boot=20)
    by_judge = res["val"]["alpha_by_judge"]
    assert res["val"]["alpha"] == 1.0
    assert by_judge["judge-a"] == by_judge["judge-b"] == {"n": 120, "alpha": 1.0, "alpha_95ci": [1.0, 1.0]}
    assert by_judge["judge-t"]["alpha"] < 0
    assert res["test_retest_identical"] == 1.0


TRIAL_RUN = config.ROOT / "data" / "trial-run"


@pytest.mark.skipif(not (TRIAL_RUN / "repliqa" / "annotation.csv").exists(), reason="trial-run data not on this machine")
def test_the_trial_run_judge_alone_still_gives_its_validation_alpha(monkeypatch):
    """Spec amendments §1.4: with JUDGES = ("gemma4:12b",), val alpha 0.873 [0.773, 0.949] (ticket 21;
    Cohen's kappa gave 0.873 [0.772, 0.949])."""
    monkeypatch.setattr(config, "DATA_DIR", TRIAL_RUN)
    monkeypatch.setattr(config, "JUDGES", ("gemma4:12b",))
    res = annotate.agreement(datasets.load("repliqa"))
    assert (res["val"]["alpha"], res["val"]["alpha_95ci"]) == (0.873, [0.773, 0.949])
    assert res["raters"] == ["author"] and res["outcome"] == "pass"
    assert res["val"]["alpha_author_alone"]["alpha"] == 0.873
    assert res["test_retest_identical_val"] == 1.0
    assert res["among_judges"] == {"alpha": None, "n_trials": 1050}
