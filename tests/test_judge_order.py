"""On confirmation queries the last judge of config.JUDGES is asked only where the others' votes leave
the panel verdict open; on exploration queries every judge votes (spec amendments §1.1, 2026-11-06)."""
import json

import pytest

from arena import cli, config, datasets, generate, judge, retrieve
from arena.io import read_jsonl, trial_key
from arena.llm import FakeLLM

from .conftest import make_dataset
from .test_pipeline import fake_generator

QUIET = {"log": lambda *a: None}
EXPLORATION = {f"q{i:03d}" for i in range(0, 40, 2)}
SPLIT = {"Zorblat1?", "Zorblat2?", "Zorblat3?"}  # queries on which the second judge disagrees
GEMMA, MISTRAL, LLAMA = "gemma4:12b", "mistral-small3.2:24b", "llama3.3:70b"
PANEL = config.JUDGES  # read before tmp_data replaces it


def voter(model, no_on=frozenset()):
    def respond(system, user):
        return json.dumps({"correct": not any(f"is {s[:-1]} known" in user for s in no_on)})
    return FakeLLM(respond, model)


@pytest.fixture
def panel_of_three(tmp_data, monkeypatch):
    monkeypatch.setattr(config, "JUDGES", PANEL)
    datasets.save(make_dataset(40), sorted(EXPLORATION), n=40)
    ds = datasets.load("repliqa")
    retrieve.run_bm25(ds, **QUIET)
    generate.run(ds, FakeLLM(fake_generator, "fake-gen"), **QUIET)
    return ds


def asked(model):
    return {trial_key(r) for r in read_jsonl(config.dataset_dir("repliqa") / "judgments.jsonl") if r["judge"] == model}


def test_the_last_judge_votes_on_every_exploration_trial_and_on_split_confirmation_trials(panel_of_three):
    ds = panel_of_three
    judge.run(ds, voter(GEMMA), secondary=False, **QUIET)
    judge.run(ds, voter(MISTRAL, SPLIT), secondary=False, **QUIET)
    judge.run(ds, voter(LLAMA), secondary=False, **QUIET)
    trials = asked(GEMMA)
    split = {t for t in trials if f"Zorblat{int(t[0][1:])}?" in SPLIT}
    want = {t for t in trials if t[0] in EXPLORATION} | split
    assert split and {t[0] for t in split} == {"q001", "q003", "q002"}
    assert asked(LLAMA) == want


def test_the_panel_verdict_equals_the_full_panels(panel_of_three):
    ds = panel_of_three
    judge.run(ds, voter(GEMMA), secondary=False, **QUIET)
    judge.run(ds, voter(MISTRAL, SPLIT), secondary=False, **QUIET)
    judge.run(ds, voter(LLAMA, SPLIT), secondary=False, **QUIET)
    path = config.dataset_dir("repliqa") / "judgments.jsonl"
    trials = asked(GEMMA)
    rows = list(read_jsonl(path))
    reduced = judge.panels(rows, trials)
    full = {t: judge.panel_verdict({j: 1 if j == GEMMA or f"Zorblat{int(t[0][1:])}?" not in SPLIT else 0
                                    for j in config.JUDGES}, GEMMA) for t in trials}
    assert all(p.status == "ok" for p in reduced.values())
    assert {t: p.correct for t, p in reduced.items()} == full


def test_a_trial_waits_for_the_last_judge_while_the_others_disagree(panel_of_three):
    ds = panel_of_three
    judge.run(ds, voter(GEMMA), secondary=False, **QUIET)
    judge.run(ds, voter(MISTRAL, SPLIT), secondary=False, **QUIET)
    p = judge.panels(read_jsonl(config.dataset_dir("repliqa") / "judgments.jsonl"), asked(GEMMA))
    status = {t: v.status for t, v in p.items()}
    assert {t[0] for t, s in status.items() if s == "missing"} == {"q001", "q002", "q003"}


def test_the_cli_asks_the_last_judge_last(panel_of_three, monkeypatch):
    order = []
    monkeypatch.setattr(cli, "_llm", lambda model: order.append(model) or voter(model))
    cli.main(["judge", "--dataset", "repliqa", "--no-secondary"])
    assert order == [GEMMA, MISTRAL, LLAMA]
