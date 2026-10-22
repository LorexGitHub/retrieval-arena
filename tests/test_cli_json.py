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
