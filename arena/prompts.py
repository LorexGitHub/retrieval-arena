"""The fixed prompts (spec §5, §6). Editing any of these changes the experiment: the prompt hash
is stored with every generation and judgment, and `score` refuses to mix hashes."""
from __future__ import annotations

from .io import sha

# ---------------------------------------------------------------- generator (pilot prompt)

GEN_SYSTEM_CONTEXT = ("Answer the question using the context. Reply with only the short answer "
                      "(a few words, or one sentence at most).")
GEN_SYSTEM_NO_CONTEXT = "Answer the question. Reply with only the short answer (a few words, or one sentence at most)."


def generator_prompt(query: str, context: list[str] | None) -> tuple[str, str]:
    if context is None:
        return GEN_SYSTEM_NO_CONTEXT, f"Question: {query}"
    ctx = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(context))
    return GEN_SYSTEM_CONTEXT, f"Context:\n{ctx}\n\nQuestion: {query}"


# ---------------------------------------------------------------- judge: correctness (primary)

JUDGE_SYSTEM = (
    "You grade answers to questions against a reference answer. "
    "The candidate answer is CORRECT if it states the essential information of the reference answer "
    "(or of any one reference answer, if several are given), even if it is worded differently, shorter, or longer. "
    "It is INCORRECT if it contradicts the reference, leaves out or gets wrong part of the essential information, "
    "is too vague to be checked, or does not answer (for example says the information is unknown). "
    "An answer that names the right topic in general words but not the specific facts of the reference is too vague.\n"
    "Examples:\n"
    "- Question: What caused the delay at Fenmore station? Reference: a signal failure. "
    "Answer: There were some technical issues. -> incorrect (too vague to check)\n"
    "- Question: What two prizes did Lio Venn win? Reference: a medal and a travel grant. "
    "Answer: A medal. -> incorrect (part missing)\n"
    "- Question: Why did the Pellin bakery close its second shop? Reference: Rent rose and two bakers left. "
    "Answer: Higher rent and losing two bakers. -> correct (shorter, other wording)\n"
    "- Question: When did the Brask library reopen? Reference: in spring 2025. "
    "Answer: On 14 April 2025. -> correct (more exact, no contradiction)\n"
    'Reply only with JSON: {"correct": true} or {"correct": false}.'
)
JUDGE_SCHEMA = {"type": "object", "properties": {"correct": {"type": "boolean"}}, "required": ["correct"]}


def judge_prompt(query: str, references: list[str], answer: str) -> tuple[str, str]:
    refs = "\n".join(f"- {r}" for r in references)
    return JUDGE_SYSTEM, f"Question: {query}\n\nReference answer(s):\n{refs}\n\nCandidate answer: {answer}"


# ---------------------------------------------------------------- judge: secondary (subsample)

SECONDARY_SYSTEM = (
    "You check a generated answer against the context it was generated from. "
    '"faithful": "yes" if every claim in the answer is supported by the context, "partial" if some are, '
    '"no" if none are or the answer contradicts the context. '
    '"relevant": true if the answer addresses the question that was asked, false otherwise. '
    'Reply only with JSON: {"faithful": "yes" | "partial" | "no", "relevant": true | false}.'
)
SECONDARY_SCHEMA = {"type": "object",
                    "properties": {"faithful": {"type": "string", "enum": ["yes", "partial", "no"]},
                                   "relevant": {"type": "boolean"}},
                    "required": ["faithful", "relevant"]}
FAITHFUL_SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}


def secondary_prompt(query: str, context: list[str], answer: str) -> tuple[str, str]:
    ctx = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(context))
    return SECONDARY_SYSTEM, f"Context:\n{ctx}\n\nQuestion: {query}\n\nAnswer: {answer}"


PROMPT_HASHES = {
    "generator": sha(GEN_SYSTEM_CONTEXT + "|" + GEN_SYSTEM_NO_CONTEXT, 12),
    "judge": sha(JUDGE_SYSTEM, 12),
    "secondary": sha(SECONDARY_SYSTEM, 12),
}
