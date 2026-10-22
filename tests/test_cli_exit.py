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
