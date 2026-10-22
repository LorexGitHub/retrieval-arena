"""judge_validation.json keeps numpy booleans and numbers as JSON booleans and numbers."""
import json

import numpy as np

from arena import annotate, cli, config


def test_agreement_writes_numpy_flags_as_json_booleans(tmp_data, monkeypatch):
    report = {"val": {"caveat": np.bool_(False), "kappa": np.float64(0.5), "n": np.int64(3)}, "outcome": "pass"}
    monkeypatch.setattr(annotate, "agreement", lambda ds=None, revised=False: report)
    assert cli.main(["agreement"]) == 0
    written = json.loads((config.labels_dir() / "judge_validation.json").read_text())
    assert written["val"] == {"caveat": False, "kappa": 0.5, "n": 3}


def test_stopping_rule_records_s0_s1_and_the_decision_per_generator(tmp_data):
    from .test_stopping_and_size import _trials
    _trials({"g0": False, "g1": True}, n_q=60).to_parquet(config.dataset_dir("repliqa") / "trials.parquet")
    assert cli.main(["stopping-rule", "--n-boot", "200"]) == 0
    written = json.loads((config.dataset_dir("repliqa") / "stopping_rule.json").read_text())
    assert written["decision"] == "run block 2" and written["dataset"] == "repliqa"
    assert [g["generator"] for g in written["generators"]] == ["g0", "g1"]
    assert {"S0", "S0_ci95", "S1", "S1_ci95", "delta", "S1_half_width"} <= written["generators"][0].keys()
