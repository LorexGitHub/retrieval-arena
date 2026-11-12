"""judge_validation.json keeps numpy booleans and numbers as JSON booleans and numbers."""
import json

import numpy as np

from arena import annotate, cli, config


def test_agreement_writes_numpy_flags_as_json_booleans(tmp_data, monkeypatch):
    report = {"val": {"caveat": np.bool_(False), "alpha": np.float64(0.5), "n": np.int64(3)}, "outcome": "pass"}
    monkeypatch.setattr(annotate, "agreement", lambda ds=None, revised=False: report)
    assert cli.main(["agreement"]) == 0
    written = json.loads((config.labels_dir() / "judge_validation.json").read_text())
    assert written["val"] == {"caveat": False, "alpha": 0.5, "n": 3}


def test_stability_check_records_s0_s1_s2_and_no_decision_per_generator(tmp_data):
    from .test_stopping_and_size import _trials
    _trials({"g0": False, "g1": True}, n_q=60).to_parquet(config.dataset_dir("repliqa") / "trials.parquet")
    assert cli.main(["stopping-rule", "--n-boot", "200"]) == 0
    written = json.loads((config.dataset_dir("repliqa") / "stopping_rule.json").read_text())
    assert "decision" not in written and written["dataset"] == "repliqa"
    assert written["stable"] == {"after block 1": False, "after block 2": False}
    assert [g["generator"] for g in written["generators"]] == ["g0", "g1"]
    assert {"S0", "S1", "S2", "S2_ci95", "delta_1", "delta_2", "stable_1", "stable_2"} <= written["generators"][0].keys()
