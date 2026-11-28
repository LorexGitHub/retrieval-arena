# Judge and answer metrics against human labels: trial-run/repliqa

150 labelled trials (30 dev, 120 val), one trial per query per set, stratified across 7 conditions. Humans marked 61.3% correct; the judge 66.0%.

## Judge vs human: val (n = 120)

- Cohen's kappa 0.873 [0.772, 0.949]
- Percent agreement 0.942
- Phi (Pearson r of the two 0/1 labels) 0.874
- Judge sensitivity (finds human-correct answers) 0.974; specificity (rejects human-incorrect answers) 0.886

| | judge correct | judge incorrect |
|---|---|---|
| human correct | 74 | 2 |
| human incorrect | 5 | 39 |

## Judge vs human: dev (n = 30)

- Cohen's kappa 0.727 [0.462, 0.933]
- Percent agreement 0.867
- Phi (Pearson r of the two 0/1 labels) 0.756
- Judge sensitivity (finds human-correct answers) 1.000; specificity (rejects human-incorrect answers) 0.714

| | judge correct | judge incorrect |
|---|---|---|
| human correct | 16 | 0 |
| human incorrect | 4 | 10 |

## Judge vs human: all (n = 150)

- Cohen's kappa 0.842 [0.744, 0.926]
- Percent agreement 0.927
- Phi (Pearson r of the two 0/1 labels) 0.846
- Judge sensitivity (finds human-correct answers) 0.978; specificity (rejects human-incorrect answers) 0.845

| | judge correct | judge incorrect |
|---|---|---|
| human correct | 90 | 2 |
| human incorrect | 9 | 49 |

## Every automatic score against the human labels (all 150)

AUC is threshold-free: the chance that a human-correct answer scores higher than a human-incorrect one (0.5 = no signal, 1 = perfect). Kappa is only defined for the scores that are already 0/1.

| score | AUC [95% CI] | Cohen's kappa [95% CI] |
|---|---|---|
| judge | 0.912 [0.858, 0.958] | 0.842 [0.744, 0.926] |
| exact_match | 0.609 [0.568, 0.653] | 0.177 [0.105, 0.261] |
| containment | 0.641 [0.598, 0.688] | 0.234 [0.152, 0.326] |
| token_recall | 0.889 [0.832, 0.936] | (continuous) |
| rouge_l | 0.911 [0.860, 0.953] | (continuous) |
| semantic_similarity | 0.856 [0.788, 0.914] | (continuous) |

## Continuous scores turned into a verdict

A continuous score needs a cut-off before it can say correct or incorrect. The fair test picks the cut-off that maximises kappa on dev and applies it to val. The optimistic one picks it on val itself.

| score | cut-off from dev | val kappa | best cut-off on val | val kappa (optimistic) |
|---|---|---|---|---|
| judge | none needed | 0.873 | none needed | 0.873 |
| token_recall | 0.636 | 0.444 | 0.357 | 0.674 |
| rouge_l | 0.667 | 0.436 | 0.276 | 0.761 |
| semantic_similarity | 0.655 | 0.531 | 0.546 | 0.606 |

## Per condition: share correct by human vs judge (all 150)

| condition | n | human correct | judge correct | agreement |
|---|---|---|---|---|
| oracle | 21 | 1.000 | 1.000 | 1.000 |
| bm25 | 21 | 0.857 | 0.952 | 0.905 |
| bge-base | 23 | 0.826 | 0.826 | 0.913 |
| bge-small | 22 | 0.682 | 0.773 | 0.909 |
| minilm-l6 | 21 | 0.524 | 0.667 | 0.857 |
| minilm-l12 | 21 | 0.286 | 0.333 | 0.952 |
| no_context | 21 | 0.095 | 0.048 | 0.952 |

Spearman rank correlation of the per-condition shares: 1.000 (n = 7 conditions).

## Every disagreement

| item | set | condition | question | reference | answer | human | judge |
|---|---|---|---|---|---|---|---|
| 9 | dev | minilm-l6 | According to Dr. Lucas Garfield, how does cloud computing affect SMEs' operational costs? | It significantly reduces operational costs by lessening the need for expensive hardware and shifting capital expenses... | It significantly reduces operational costs by negating the need for expensive hardware and offering pay-as-you-go mod... | incorrect | correct |
| 60 | dev | bge-small | What actions has the community-based recycling program in Milltown taken to tackle sing... | The program has organized collection drives and partnered with local businesses to redirect plastics from landfills t... | The program has tackled single-use plastics through collection drives and partnerships with local businesses. | incorrect | correct |
| 80 | dev | bm25 | Who founded Echo Chamber Records and on what date did the company begin its journey? | Rachel Lim founded Echo Chamber Records on a brisk October morning in 2024. | Rachel Lim founded Echo Chamber Records on October 1, 2024. | incorrect | correct |
| 98 | dev | minilm-l12 | What is the reported percentage decrease in time taken for bus maintenance crews to dia... | 30% decrease. | 30% | incorrect | correct |
| 6 | val | minilm-l6 | What are some of the wellness activities offered by CLCs as mentioned in the document? | Seminars on nutrition, mental health workshops, and fitness classes. | Free health check-ups, nutrition workshops, sports activities, soft skills training, and sustainability circles. | incorrect | correct |
| 8 | val | bge-small | What changes did the narrator notice after starting the low-impact exercises suggested ... | Less joint pain and more endurance. | The narrator noticed less joint pain, more endurance, and improved ability to walk further, climb stairs, and join yo... | incorrect | correct |
| 13 | val | bm25 | How have the fans been included in the community sports experience thanks to technology? | Fans participate in interactive prediction games and access real-time player stats on their smartphones via the local... | Fans are included through interactive prediction games, real-time player stats on smartphones, and immersive streamin... | incorrect | correct |
| 42 | val | minilm-l6 | What was the first artifact retrieved from the time capsule during the excavation in El... | An intricately carved figurine of a wyvern. | An intricately carved figurine no larger than a human hand. | incorrect | correct |
| 93 | val | no_context | What features make Emily Tan's Glyph app beneficial for children with dyslexia? | The Glyph app integrates animated graphics and interactive elements onto text to help children with dyslexia better v... | It uses a unique font and audio feedback to help children read and spell more easily. | correct | incorrect |
| 131 | val | bge-base | Who initiated the Mind Matters campaign in Springfield, and what issues did it aim to a... | Mayor Sarah Klein initiated the Mind Matters campaign to address and destigmatize mental health and substance abuse d... | The "Mind Matters" campaign was initiated by the CPRG (Community Partnership for Recovery Group) to address mental he... | correct | incorrect |
| 144 | val | bge-base | According to Dr. Lucas Garfield, how does cloud computing affect SMEs' operational costs? | It significantly reduces operational costs by lessening the need for expensive hardware and shifting capital expenses... | It significantly reduces operational costs by negating the need for expensive hardware investments and reducing energ... | incorrect | correct |
