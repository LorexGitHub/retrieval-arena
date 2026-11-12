"""Re-judge labelled sheets with the test run's judge prompt and the current one, to check a prompt
revision against the author's labels before the main run judges anything (first-HPC-run problem 1).

    python hpc/rejudge.py run OUT.jsonl SHEET [SHEET ...]       every judge of config.JUDGES, both prompts;
                                                                resumes from OUT.jsonl (GPU, Ollama serving)
    python hpc/rejudge.py summary OUT.jsonl SHEET [SHEET ...]   agreement with human_correct per sheet,
                                                                prompt and judge, and of the panel

A SHEET is a labelled rater-kit CSV (item, question, reference, answer, human_correct), references
separated by " | ". Sheets are told apart by file name.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arena import config, prompts  # noqa: E402
from arena.annotate import krippendorff_alpha  # noqa: E402
from arena.io import Appender, read_jsonl, sha  # noqa: E402
from arena.judge import panel_verdict, parse_correct  # noqa: E402
from arena.llm import OllamaLLM  # noqa: E402

# The judge prompt of the test run (prompt hash 26e8b947350e), kept to judge the same rows side by side.
TEST_RUN_JUDGE_SYSTEM = (
    "You grade answers to questions against a reference answer. "
    "The candidate answer is CORRECT if it states the essential information of the reference answer "
    "(or of any one reference answer, if several are given), even if it is worded differently, shorter, or longer. "
    "It is INCORRECT if it contradicts the reference, leaves out or gets wrong the essential information, "
    "is too vague to be checked, or does not answer (for example says the information is unknown). "
    'Reply only with JSON: {"correct": true} or {"correct": false}.'
)
assert sha(TEST_RUN_JUDGE_SYSTEM, 12) == "26e8b947350e"
PROMPTS = {"test-run": TEST_RUN_JUDGE_SYSTEM, "current": prompts.JUDGE_SYSTEM}


def load(sheet: str) -> pd.DataFrame:
    df = pd.read_csv(sheet, dtype={"human_correct": str})
    df["human_correct"] = df.human_correct.str.strip().astype(int)
    df["sheet"] = Path(sheet).stem
    return df


def run(out: Path, sheets: list[str]) -> None:
    done = {(r["sheet"], r["item"], r["prompt"], r["judge"]) for r in read_jsonl(out)} if out.exists() else set()
    rows = pd.concat(map(load, sheets))
    with Appender(out) as w:
        for judge in config.JUDGES:  # one model loaded at a time
            llm = OllamaLLM(judge)
            for name, system in PROMPTS.items():
                for r in rows.itertuples():
                    if (r.sheet, r.item, name, judge) in done:
                        continue
                    _, user = prompts.judge_prompt(r.question, r.reference.split(" | "), r.answer)
                    res = llm.chat(system, user, options=config.JUDGE_OPTIONS, schema=prompts.JUDGE_SCHEMA)
                    v = parse_correct(res["text"])
                    w.write({"sheet": r.sheet, "item": r.item, "prompt": name, "prompt_hash": sha(system, 12),
                             "judge": judge, "correct": None if v is None else int(v), "raw": res["text"][:300]})
            print(f"{judge} done", flush=True)


def summary(out: Path, sheets: list[str]) -> None:
    rows = pd.concat(map(load, sheets))
    v = pd.DataFrame(read_jsonl(out)).pivot_table(index=["sheet", "item", "prompt"], columns="judge",
                                                  values="correct", aggfunc="last")
    v["panel"] = [panel_verdict({j: (None if pd.isna(r[j]) else int(r[j])) for j in config.JUDGES}, config.JUDGES[0])
                  for _, r in v.iterrows()]
    m = v.reset_index().merge(rows[["sheet", "item", "human_correct"]], on=["sheet", "item"])
    print("false accept: judged correct, author incorrect (share of author 0); "
          "false reject: judged incorrect, author correct (share of author 1)\n")
    for (sheet, prompt), g in m.groupby(["sheet", "prompt"]):
        h = g.human_correct.to_numpy()
        print(f"{sheet}  prompt={prompt}  n={len(g)}  author 0/1 = {(h == 0).sum()}/{(h == 1).sum()}")
        for j in (*config.JUDGES, "panel"):
            ok = g[j].notna()
            x, y = g.loc[ok, j].astype(int).to_numpy(), h[ok.to_numpy()]
            fa = ((x == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)
            fr = ((x == 0) & (y == 1)).sum() / max((y == 1).sum(), 1)
            print(f"  {j:22s} agree {np.mean(x == y):.3f}  alpha {krippendorff_alpha(np.c_[x, y]):.3f}  "
                  f"false accept {fa:.3f}  false reject {fr:.3f}  unreadable {(~ok).sum()}")
        print()


if __name__ == "__main__":
    cmd, out, *sheets = sys.argv[1:]
    {"run": run, "summary": summary}[cmd](Path(out), sheets)
