"""The practice run's stand-in models and data directory are an explicit opt-in (`--practice`) that
cannot reach a real run."""
import pytest

from arena import cli, config, practice

REAL = {"GENERATORS": config.GENERATORS, "JUDGES": config.JUDGES,
        "roster": [s.key for s in config.roster()]}


@pytest.fixture
def restore(tmp_path, monkeypatch):
    for name in practice.PATCHED:
        monkeypatch.setattr(config, name, getattr(config, name))
    monkeypatch.setattr(practice, "PRACTICE_DIR", tmp_path / "practice")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    return tmp_path


def test_without_the_flag_the_real_models_and_directory_stay(restore):
    assert cli.main(["status", "--dataset", "repliqa"]) == 0
    assert config.GENERATORS == REAL["GENERATORS"] and config.JUDGES == REAL["JUDGES"]
    assert [s.key for s in config.roster()] == REAL["roster"]
    assert config.DATA_DIR == restore / "data"
    assert not (restore / "practice").exists()


def test_the_flag_swaps_in_the_stand_ins_under_their_own_directory(restore, monkeypatch):
    monkeypatch.setenv("ARENA_DATA_DIR", str(restore / "data"))
    assert cli.main(["--practice", "status", "--dataset", "repliqa"]) == 0
    assert config.DATA_DIR == restore / "practice" and config.CACHE_DIR == restore / "practice" / "cache"
    assert config.GENERATORS == practice.GENERATORS and config.JUDGES == practice.JUDGES
    assert not set(config.GENERATORS + config.JUDGES) & set(REAL["GENERATORS"] + REAL["JUDGES"])
    assert [s.key for s in config.roster()] == [*practice.BLOCK_0, *practice.SENSITIVITY, *practice.BLOCK_1]
    assert (restore / "practice" / practice.MARKER).exists()


def test_block_2_joins_the_roster_only_after_its_draw(restore):
    practice.activate()
    assert practice.BLOCK_2.key not in {s.key for s in config.roster()}
    practice.draw_block_2()
    practice.activate()
    assert config.roster()[-1] == practice.BLOCK_2 and config.block_of(practice.BLOCK_2.key) == 2


def test_a_real_command_refuses_a_practice_directory(restore, monkeypatch):
    practice.activate()
    monkeypatch.setattr(config, "GENERATORS", REAL["GENERATORS"])  # a real run pointed at the practice data
    assert cli.main(["status", "--dataset", "repliqa"]) == 1
