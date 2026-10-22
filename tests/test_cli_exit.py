"""A batch scheduler sees a failed stage only through the exit code."""
from arena import cli, datasets, retrieve

from .conftest import make_dataset


def test_retrieve_tries_every_model_and_exits_nonzero_if_one_failed(tmp_data, monkeypatch):
    tried = []

    def run_embedding(ds, spec, log=print):
        tried.append(spec.key)
        if spec.key == "minilm-l6":
            raise OSError("no network")

    monkeypatch.setattr(datasets, "load", lambda name, query_set=None: make_dataset(4))
    monkeypatch.setattr(retrieve, "run_embedding", run_embedding)
    assert cli.main(["retrieve", "--dataset", "repliqa", "--skip-bm25", "--models", "minilm-l6,bge-small"]) == 1
    assert tried == ["minilm-l6", "bge-small"]
    assert cli.main(["retrieve", "--dataset", "repliqa", "--skip-bm25", "--models", "bge-small"]) == 0


def test_status_counts_each_trial_and_ok_verdict_once(tmp_data, capsys):
    from arena import config
    from arena.io import write_jsonl
    d = config.dataset_dir("repliqa")
    write_jsonl(d / "queries.jsonl", [{"qid": "q1"}])
    gen = {"qid": "q1", "condition": "oracle", "generator": "fake-gen"}
    write_jsonl(d / "generations.jsonl", [gen, gen])  # a trial written twice
    write_jsonl(d / "judgments.jsonl", [{**gen, "judge": "fake-judge", "status": "parse_error"},
                                        {**gen, "judge": "fake-judge", "status": "ok"},  # the retry
                                        {**gen, "condition": "no_context", "judge": "fake-judge", "status": "parse_error"}])
    assert cli.main(["status", "--dataset", "repliqa"]) == 0
    out = capsys.readouterr().out
    assert "generations 1/2" in out and "judgments 1/1" in out
