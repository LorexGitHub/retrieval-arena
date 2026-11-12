# Are the judges lenient on No-Context answers?

Checked 2026-11-10/11 on the test run's data (`first-hpc-run.md` §4.2), as step 1 of problem 1 in
`.scratch/main-run/first-hpc-run-problems.md`. The question: of the No-Context answers the judge panel
called correct, how many does the author mark incorrect under `docs/labelling-rule.md`? The panel is
called lenient if more than 20% are, a threshold fixed in the script before labelling.

**Result: the panel is lenient.** The author marked 23 of 60 accepted answers incorrect, 0.383
[0.261, 0.518]. The whole interval lies above the threshold, so the judge prompt is tightened before
the main run judges anything (step 2).

## The sample

Drawn by `.scratch/main-run/leniency/leniency.py make`, seed 20261110, from the No-Context trials of
the test run. 60 *targets*, answers the panel called correct: 14 per generator on RepLiQA and 6 per
generator on MIRAGE, RepLiQA weighted twice because its documents are invented. 21 *decoys*, answers
the panel called incorrect (5 and 2 per generator), so the rater could not assume every row was
correct; they do not enter the rate. One trial per query, rows shuffled, verdicts hidden in `key.csv`.
The author labelled all 81 rows with the rater kit on 2026-11-10/11. `leniency.py score` gives every
number below.

## Results

| | targets | marked incorrect | share |
|---|---|---|---|
| RepLiQA | 42 | 18 | 0.43 |
| MIRAGE | 18 | 5 | 0.28 |
| granite4.1:30b | 20 | 6 | 0.30 |
| nemotron-3-nano:4b | 20 | 13 | 0.65 |
| qwen3.5:9b | 20 | 4 | 0.20 |
| **all** | **60** | **23** | **0.383 [0.261, 0.518]** |

The cells hold 18 to 42 answers, so the splits are rough. Two points stand out. Leniency is worst on
RepLiQA, where No-Context should be lowest. And nemotron's accepted answers are wrong in about two
of three cases, so its No-Context accuracy is inflated most.

It is not the tie-break judge alone. Of the 44 targets all three judges accepted, the author marked 13
incorrect (30%); of the 16 the judges split on, 10.

The decoys show the opposite error is rare: the author marked 1 of 21 rejected answers correct. Each
judge agrees with the author on 72.8% (gemma4, mistral-small3.2) and 69.1% (llama3.3) of all 81 rows.

## What the accepted-but-wrong answers look like

Most are answers to open RepLiQA questions ("how does", "what benefits") that name the right topic in
general words but not the reference's specific facts. Examples:

| question (shortened) | reference | answer |
|---|---|---|
| How do recycled materials add value to set design? | saves money, adds character, supports sustainability | Use recycled materials to create unique, sustainable set pieces … |
| What benefits do SMEs offer against larger corporations? | closer-knit culture, faster decisions, greater flexibility | Agility and personalized growth opportunities. |
| How will chronically ill patients benefit from nanobots? | precise medication delivery, fewer side effects | Improved targeted therapy and monitoring. |
| What effect did the outage have on the marketing? | stifled the new product line's campaign by stopping transactions | It disrupted their online marketing and customer communication. |

These are the "too vague to check" and "part missing" cases of the labelling rule. A few others are
plausible near-misses ("Nervousness" for "Intimidation", "Protein" for "polypeptide", "Crop rotation"
for "techniques passed down through generations").

All 23 have containment 0; the 37 the author accepted average 0.30. Mean token recall is 0.17 against
0.50. The judge-free outcomes therefore separate the two groups and can serve as the leniency check in
the analysis (step 4).

## Caveats

- One rater, the author, who also wrote the rule. The main run's raters will measure the same thing
  on the label sample, split by condition (step 3).
- A few labels are strict. Item 81 ("One thousandth" for "a factor of one thousandth") reads as
  correct under the rule. It would take 11 flipped labels (12 of 60) to bring the rate down to the
  threshold.
- The rate applies to accepted No-Context answers. It does not say how lenient the panel is on
  retriever trials, where the generator sees the gold chunk and the answers are more specific.

## Consequence

Per the rule fixed in advance, step 2 of problem 1 follows: add two or three "too vague" examples
from the labelling rule to the judge prompt (`arena/prompts.py`), and record the change in
`docs/spec-amendments.md`. Done on 2026-11-11 (spec amendments decision 16). To check that the new
prompt helps, `hpc/rejudge.py` judges these 81 rows and the 150 trial-run labels with both prompts,
before the main run judges anything; the keep rule is in the analysis plan's last section.

## The re-judge (2026-11-12)

HPC job 47732516 (12 min on one H200) judged the 81 leniency rows and the 150 trial-run labels
with the test run's prompt (`26e8b947350e`) and the revised one (`d70cc108702f`), every judge, every
row; no verdict was unreadable. Output in `../hpc-results/rejudge/` (`summary.txt`, `rejudge.jsonl`).

| | test-run prompt | revised prompt |
|---|---|---|
| Leniency sheet, panel agreement with the author | 0.704 (κ 0.425) | 0.790 (κ 0.583) |
| Leniency sheet, author-incorrect answers the panel accepts | 23 of 43 | 12 of 43 |
| Trial-run sheet, panel agreement | 0.927 (κ 0.842) | 0.947 (κ 0.887) |
| Trial-run sheet, author-incorrect answers the panel accepts | 9 of 58 | 5 of 58 |
| Both sheets, author-correct answers the panel rejects | 3 of 130 | 8 of 130 |

**The keep rule fails on both counts, narrowly.** The revised panel rejects 11 of the 23
author-rejected targets (rule: at least 12), and rejects 5 more author-correct answers than the old
panel (rule: at most 3). Both thresholds were fixed before the job ran.

The five new rejections, all RepLiQA:

| sheet, item | reference (shortened) | answer |
|---|---|---|
| leniency 17 | complexity of patent law | High costs and complexity. |
| leniency 33 | hickory, a strong, bacony flavor | Hickory wood, imparting a strong, smoky flavor. |
| leniency 51 | the 'Green Ambassador Program' | a community beautification education program |
| leniency 77 | enrich the soil naturally | … ripen fully on the tree without chemical sprays … |
| trial 126 | a mixed-use hub to attract businesses and residents | To build a mixed-use hub comprising luxury apartments, office spaces, and a public park. |

Some of these are close calls under the labelling rule (51 names no program; 77 gives a different
mechanism). The author's labels stay as they are: relabelling after seeing the judges' verdicts would
bias the check.

**Decision (2026-11-12): the revision is kept** as a recorded override of the keep rule, because
agreement with the author rises on both sheets and the main run's validation (spec amendments §1.3)
remains the binding test. Reasons in the analysis plan's decision of 2026-11-11.
