"""The draw of block 1 (spec amendments §4.1), on a synthetic pool."""
import csv
import importlib.util
import sys

import pytest

from arena import config

_spec = importlib.util.spec_from_file_location("draw_block", config.ROOT / "docs/research/roster-block/draw.py")
draw = sys.modules["draw_block"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(draw)

SIZES = {"s": 30e6, "m": 300e6, "l": 3e9}  # one per size band


def _pool(per_cell: int = 3) -> list:
    """`per_cell` models in each of the 9 cells, named <size><tercile>-<i>, all independent."""
    out = []
    for size, n in SIZES.items():
        for t in range(3):
            for i in range(per_cell):
                out.append(draw.Candidate(f"org/{size}{t}-{i}", int(n), 0.3 + 0.1 * t + 0.001 * i))
    return out


def _draw(pool, unusable=None):
    return draw.draw(pool, roster=(), unusable=unusable or {}, seed=0)


def _picked(rows):
    return [r for r in rows if r.chosen]


def test_one_model_per_cell_and_a_reason_for_every_model():
    rows = _draw(_pool())
    picked = _picked(rows)
    assert len(picked) == 9 and len({r.cell for r in picked}) == 9
    assert len(rows) == 27 and all(r.reason for r in rows)
    for r in picked:
        size, tercile = r.candidate.name[4], int(r.candidate.name[5])
        assert r.cell == f"T{tercile + 1} {draw.size_band(SIZES[size])}"


def test_the_draw_is_the_same_every_time_and_moves_with_the_seed():
    names = lambda rows: [r.candidate.name for r in _picked(rows)]  # noqa: E731
    assert names(_draw(_pool())) == names(_draw(_pool()))
    assert names(_draw(_pool())) != names(draw.draw(_pool(), roster=(), unusable={}, seed=1))


def test_a_model_that_cannot_run_is_replaced_by_the_next_draw_in_its_cell():
    first = {r.cell: r.candidate.name for r in _picked(_draw(_pool()))}
    broken = first["T1 < 100M"]
    rows = _draw(_pool(), unusable={broken: "no sentence-transformers config"})
    second = {r.cell: r.candidate.name for r in _picked(rows)}
    assert second["T1 < 100M"] != broken and second["T1 < 100M"].startswith("org/s0-")
    assert {c: n for c, n in second.items() if c != "T1 < 100M"} == {c: n for c, n in first.items() if c != "T1 < 100M"}
    assert next(r for r in rows if r.candidate.name == broken).reason == "skipped: no sentence-transformers config"


def test_at_most_one_model_per_base():
    pool = _pool(per_cell=1)
    siblings = [draw.Candidate(c.name, c.n_parameters, c.ndcg10, adapted_from="org/base") for c in pool]
    rows = _draw(siblings)
    assert len(_picked(rows)) == 1
    winner = _picked(rows)[0].candidate.name
    assert all(r.reason == f"skipped: same base org/base as {winner}" for r in rows if not r.chosen)


def test_the_base_is_followed_through_a_chain_of_adaptations():
    pool = [draw.Candidate("org/a", 30_000_000, 0.4, adapted_from="org/b"),
            draw.Candidate("org/b", 30_000_000, 0.4, adapted_from="org/root")]
    assert {draw.base_of(c, {p.name: p for p in pool}) for c in pool} == {"org/root"}


def test_models_from_the_roster_or_its_series_never_enter_the_pool():
    pool = _pool(per_cell=2) + [draw.Candidate("intfloat/e5-base-v2", 109_000_000, 0.5),
                                draw.Candidate("acme/qwen-tune", 600_000_000, 0.6,
                                                 adapted_from="Qwen/Qwen3-Embedding-0.6B")]
    rows = draw.draw(pool, roster=("Qwen/Qwen3-Embedding-0.6B",), unusable={}, seed=0)
    reasons = {r.candidate.name: r.reason for r in rows}
    assert reasons["intfloat/e5-base-v2"] == "excluded: series e5 of the roster"
    assert reasons["acme/qwen-tune"] == "excluded: adapted from roster model Qwen/Qwen3-Embedding-0.6B"
    assert all(r.cell == "" for r in rows if r.reason.startswith("excluded"))


def test_terciles_split_the_pool_after_exclusions():
    rows = _draw(_pool())
    by_tercile = {}
    for r in rows:
        by_tercile.setdefault(r.cell[:2], []).append(r.candidate.ndcg10)
    assert sorted(by_tercile) == ["T1", "T2", "T3"]
    assert max(by_tercile["T1"]) < min(by_tercile["T2"]) and max(by_tercile["T2"]) < min(by_tercile["T3"])


@pytest.mark.parametrize("n, band", [(99_999_999, "< 100M"), (100_000_000, "100M-1B"), (1_000_000_000, "100M-1B"),
                                     (1_000_000_001, "> 1B")])
def test_size_bands(n, band):
    assert draw.size_band(n) == band


def test_a_model_too_large_for_the_hpc_gpu_is_replaced():
    rows = draw.draw(_pool(), roster=(), unusable={}, seed=0, gpu_gb=5)
    big = [r for r in rows if r.cell.endswith("> 1B")]
    assert not any(r.chosen for r in big)
    assert {r.reason for r in big} == {"skipped: 16-bit weights exceed the 5 GB HPC GPU"}


def test_a_model_adapted_from_another_stage_of_a_roster_series_never_enters_the_pool():
    pool = _pool() + [draw.Candidate("acme/arctic", 33_000_000, 0.5, adapted_from="intfloat/e5-small-unsupervised")]
    rows = draw.draw(pool, roster=(), unusable={}, seed=0)
    assert next(r for r in rows if r.candidate.name == "acme/arctic").reason == \
        "excluded: adapted from intfloat/e5-small-unsupervised, series e5 of the roster"


def test_the_roster_holds_block_0_the_sensitivity_condition_and_blocks_1_and_2():
    specs = config.roster()
    assert [s.block for s in specs] == [0] * 10 + [0] + [1] * 11 + [2] * 8
    assert [s.key for s in specs[11:13]] == ["qwen3-4b", "qwen3-8b"]
    assert len({s.key for s in specs}) == 30 and all(s.family and s.n_parameters > 0 for s in specs)
    assert all(s.dtype == "bfloat16" for s in specs if s.n_parameters > 1e9)


def test_block_1_matches_the_draw_table():
    with (config.ROOT / "docs/research/roster-block/roster-block.tsv").open(encoding="utf-8") as f:
        chosen = [r for r in csv.DictReader(f, delimiter="\t") if r["reason"] == "chosen"]
    assert [(r["key"], r["hf_id"], int(r["n_parameters"])) for r in chosen] == \
        [(s.key, s.hf_id, s.n_parameters) for s in config.BLOCK_1_DRAWN]


def test_conditions_carry_their_block():
    assert config.block_of("qwen3-8b") == 1 and config.block_of("labse") == 1
    assert {config.block_of(c) for c in ("bge-small", "minilm-l12-512", "bm25", "oracle", "no_context")} == {0}


def test_the_draw_never_counts_its_own_picks_as_roster():
    """Rerunning the draw after block 1 is in config.py must give the same table."""
    assert set(draw.roster_ids()).isdisjoint(s.hf_id for s in config.BLOCK_1_DRAWN)
    assert {"Qwen/Qwen3-Embedding-8B", "thenlper/gte-base", "BAAI/bge-small-en-v1.5"} <= set(draw.roster_ids())


def test_block_2_fills_every_cell_once_more_and_leaves_block_1_as_it_was():
    one = draw.draw(_pool(), roster=(), unusable={}, seed=0)
    two = draw.draw(_pool(), roster=(), unusable={}, seed=0, blocks=2)
    first = {r.candidate.name for r in one if r.block == 1}
    assert first == {r.candidate.name for r in two if r.block == 1}
    second = [r for r in two if r.block == 2]
    assert sorted(r.cell for r in second) == sorted(r.cell for r in one if r.block == 1)
    assert first.isdisjoint(r.candidate.name for r in second)
    assert {r.reason for r in second} == {"chosen for block 2"}


def test_block_2_never_takes_a_base_block_1_has():
    pool = _pool() + [draw.Candidate(f"org/twin-{r.candidate.name[4:]}", r.candidate.n_parameters,
                                     r.candidate.ndcg10, adapted_from=r.candidate.name)
                      for r in draw.draw(_pool(), roster=(), unusable={}, seed=0) if r.block == 1]
    rows = draw.draw(pool, roster=(), unusable={}, seed=0, blocks=2)
    chosen = [r.candidate for r in rows if r.block]
    by_name = {c.name: c for c in pool}
    bases = [draw.base_of(c, by_name) for c in chosen]
    assert len(bases) == len(set(bases)) == 18


def test_block_2_matches_the_draw_table():
    with (config.ROOT / "docs/research/roster-block/roster-block.tsv").open(encoding="utf-8") as f:
        chosen = [r for r in csv.DictReader(f, delimiter="\t") if r["block"] == "2"]
    assert [(r["key"], r["hf_id"], int(r["n_parameters"])) for r in chosen] == \
        [(s.key, s.hf_id, s.n_parameters) for s in config.BLOCK_2]
    # 8, not 9: the cell T3 < 100M has no model left after block 1
    assert {s.block for s in config.BLOCK_2} == {2} and len(config.BLOCK_2) == 8


def test_block_2_runs_with_every_other_block():
    """Since 2026-11-06 block 2 always runs (ticket 22), so the default roster ends with it."""
    keys = [s.key for s in config.BLOCK_2]
    assert [s.key for s in config.roster()][-len(keys):] == keys
    assert [s.key for s in config.roster(keys)] == keys
    assert {config.block_of(k) for k in keys} == {2}
    assert set(draw.roster_ids()).isdisjoint(s.hf_id for s in config.BLOCK_2)
