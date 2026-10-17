"""Stages `similarity` and `score`: assemble the trial table (spec §10).

trials.parquet: one row per trial (query × condition) with retrieval metrics (retriever
conditions only; anchors carry none), answer metrics, judge verdicts and secondary scores.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, metrics, stats
from .config import condition_kind
from .datasets import Dataset
from .io import Appender, read_jsonl, trial_key
from .judge import panel_verdict, verdict_column
from .retrieve import load_runs


def run_similarity(ds: Dataset, encoder=None, log=print) -> int:
    """Semantic similarity of answer vs best reference, with a model outside the roster."""
    d = config.dataset_dir(ds.name)
    out = d / "similarity.jsonl"
    done = {trial_key(r) for r in read_jsonl(out)}
    keep = {q["qid"] for q in ds.queries}
    gens = [g for g in read_jsonl(d / "generations.jsonl") if g["qid"] in keep and trial_key(g) not in done]
    if not gens:
        return 0
    if encoder is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.SIMILARITY_MODEL, device="cpu", revision=config.SIMILARITY_REVISION)
        encoder = lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,  # noqa: E731
                                             show_progress_bar=False)
    ref_vecs = {}
    for q in ds.queries:
        ref_vecs[q["qid"]] = encoder(q["answers"])
    log(f"similarity {ds.name}: {len(gens)} answers")
    with Appender(out) as w:
        for s in range(0, len(gens), 256):
            batch = gens[s:s + 256]
            av = encoder([g["answer"] or " " for g in batch])
            for g, v in zip(batch, av):
                w.write({"qid": g["qid"], "condition": g["condition"], "generator": trial_key(g)[2],
                         "semantic_similarity": float(np.max(ref_vecs[g["qid"]] @ v))})
    return len(gens)


def _latest(rows) -> dict:
    out = {}
    for r in rows:
        out[trial_key(r)] = r  # later lines win (re-judged trials)
    return out


def build_trials(ds: Dataset) -> pd.DataFrame:
    d = config.dataset_dir(ds.name)
    runs = load_runs(ds.name)
    gens = _latest(read_jsonl(d / "generations.jsonl"))
    judges, tie_break = config.JUDGES, config.JUDGES[0]
    verdicts = {j: _latest(r for r in read_jsonl(d / "judgments.jsonl") if r["judge"] == j) for j in judges}
    sec = _latest(r for r in read_jsonl(d / "secondary.jsonl") if r["judge"] == tie_break)
    sim = _latest(read_jsonl(d / "similarity.jsonl"))
    all_verdicts = [r for v in verdicts.values() for r in v.values()]
    for name, stage in (("generator", list(gens.values())), ("judge", all_verdicts)):
        hashes = {r.get("prompt_hash") for r in stage}
        if len(hashes) > 1:
            raise ValueError(f"{name} outputs were made with different prompts {hashes}; re-run them consistently")

    qmap = {q["qid"]: q for q in ds.queries}
    rows: list[dict] = []
    for (qid, cond, gen), g in gens.items():
        q = qmap.get(qid)
        if q is None:
            continue
        gold = q["gold"]
        row = {"dataset": ds.name, "query_id": qid, "condition": cond, "kind": condition_kind(cond),
               "n_gold": len(gold), "answer": g["answer"], "generator": gen,
               "gen_wall_s": g.get("wall_s"), "prompt_tokens": g.get("prompt_tokens"), "exploration": q["exploration"]}
        if cond in runs and qid in runs[cond]:
            ranked = runs[cond][qid]["ids"]
            fr = metrics.first_gold_rank(ranked, gold)
            row["first_gold_rank"] = fr if fr is not None else np.nan  # NaN = not in stored top-N
            for k in config.CUTOFFS:
                row.update(metrics.retrieval_metrics(ranked, gold, k))
            row["top10_ids"] = json.dumps(ranked[:10])
            row["top10_scores"] = json.dumps(runs[cond][qid]["scores"][:10])
        row.update(metrics.answer_metrics(g["answer"], q["answers"]))
        rows_j = {j: verdicts[j].get((qid, cond, gen)) for j in judges}
        votes = {j: r["correct"] if r and r.get("status") == "ok" else None for j, r in rows_j.items()}
        row |= {verdict_column(j): v for j, v in votes.items()}
        if None in rows_j.values():  # a judge has not graded it yet
            row["judge_correct"], row["judge_status"] = None, "missing"
        else:
            panel = panel_verdict(votes, tie_break)
            row["judge_correct"], row["judge_status"] = panel, "ok" if panel is not None else "no_panel_verdict"
        s = sec.get((qid, cond, gen))
        row["faithfulness"] = s.get("faithfulness") if s else None
        row["relevancy"] = s.get("relevancy") if s else None
        sm = sim.get((qid, cond, gen))
        row["semantic_similarity"] = sm.get("semantic_similarity") if sm else None
        if "source" in q:
            row["source"] = q["source"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in ("judge_correct", *map(verdict_column, judges), "faithfulness", "relevancy", "semantic_similarity"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values(["query_id", "condition", "generator"]).reset_index(drop=True)
    return df


def add_containment_relevance(df: pd.DataFrame, ds: Dataset) -> pd.DataFrame:
    """Sensitivity label (spec §8): a retrieved chunk also counts as relevant if it contains a
    reference answer. Adds hit@k_contain / first_contain_rank columns."""
    chunk_text = {c["id"]: metrics.normalize(c["text"]) for c in ds.chunks}
    qmap = {q["qid"]: q for q in ds.queries}
    hits: dict[int, list[float]] = {k: [] for k in config.CUTOFFS}
    first = []
    for _, r in df.iterrows():
        if not isinstance(r.get("top10_ids"), str):
            for k in config.CUTOFFS:
                hits[k].append(np.nan)
            first.append(np.nan)
            continue
        q = qmap[r["query_id"]]
        refs = [f" {metrics.normalize(a)} " for a in q["answers"] if metrics.normalize(a)]
        ids = json.loads(r["top10_ids"])
        rel = [c in q["gold"] or any(ref in f" {chunk_text[c]} " for ref in refs) for c in ids]
        fr = next((i + 1 for i, x in enumerate(rel) if x), None)
        first.append(fr if fr else np.nan)
        for k in config.CUTOFFS:
            hits[k].append(float(any(rel[:k])))
    out = df.copy()
    out["first_relevant_rank_contain"] = first
    for k in config.CUTOFFS:
        out[f"hit@{k}_contain"] = hits[k]
    return out


def write_trials(ds: Dataset, log=print) -> str:
    df = build_trials(ds)
    if ds.name == "mirage" and not df.empty:
        df = add_containment_relevance(df, ds)
    path = config.dataset_dir(ds.name) / "trials.parquet"
    df.to_parquet(path, index=False)
    df.drop(columns=[c for c in ("top10_ids", "top10_scores") if c in df]).to_csv(path.with_suffix(".csv"), index=False)
    by = df.groupby("condition").agg(trials=("query_id", "size"), judged=("judge_correct", "count")) if not df.empty else df
    agreement = stats.judge_agreement(df) if not df.empty else None
    log(f"wrote {path} ({len(df)} trials)\n{by}\njudge agreement: {agreement}")
    return str(path)
