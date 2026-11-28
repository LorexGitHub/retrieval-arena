# Walkthrough: trial-run/repliqa

1050 trials, 150 queries, 7 conditions. Judge status: {'ok': 1050}.

## Mean per condition

| condition | hit@5 | mrr@5 | ndcg@5 | judge_correct | token_recall | containment | abstained |
|---|---|---|---|---|---|---|---|
| no_context | nan | nan | nan | 0.227 | 0.147 | 0.007 | 0.007 |
| oracle | nan | nan | nan | 0.960 | 0.675 | 0.227 | 0.007 |
| bm25 | 0.940 | 0.880 | 0.854 | 0.913 | 0.654 | 0.240 | 0.000 |
| bge-base | 0.833 | 0.688 | 0.679 | 0.800 | 0.592 | 0.187 | 0.007 |
| bge-small | 0.820 | 0.684 | 0.675 | 0.800 | 0.590 | 0.200 | 0.000 |
| minilm-l12 | 0.527 | 0.422 | 0.400 | 0.513 | 0.418 | 0.100 | 0.020 |
| minilm-l6 | 0.773 | 0.583 | 0.600 | 0.720 | 0.559 | 0.213 | 0.013 | 

## Queries traced through every condition

Chosen deterministically: queries where the retrievers disagree most on the judge verdict, then by query id.

### `annbpcby-q2`

- Question: Who pioneered The Hive Mind Exhibit and what does it offer to viewers?
- Reference answer: Jameson DuPre pioneered The Hive Mind Exhibit, which invites viewers to contribute to a communal art piece.
- Gold chunks: annbpcby#0, annbpcby#1

| condition | hit@5 | first gold rank | answer | token recall | judge |
|---|---|---|---|---|---|
| no_context |  |  | The Hive Mind Exhibit was pioneered by artist **Molly Crabapple** and offers viewers an immersive exploration of collective consciousness... | 0.50 | incorrect |
| oracle |  |  | Jameson DuPre pioneered The Hive Mind Exhibit, which offers viewers tools to contribute to a growing, evolving piece of collective creation. | 0.75 | correct |
| bm25 | 1 | 1 | Jameson DuPre pioneered The Hive Mind Exhibit, which offers viewers brushes, sprays, stencils, and a spectrum of colors to contribute to ... | 0.75 | correct |
| bge-base | 1 | 1 | Jameson DuPre pioneered The Hive Mind Exhibit, which offers viewers the opportunity to contribute their own marks to a growing, evolving ... | 0.75 | correct |
| bge-small | 1 | 1 | Jameson DuPre pioneered The Hive Mind Exhibit, which offers viewers brushes, sprays, stencils, and colors to contribute to a growing, evo... | 0.75 | correct |
| minilm-l12 | 1 | 1 | The context provided does not name the specific pioneer of The Hive Mind Exhibit; it only states that it offers brushes, sprays, stencils... | 0.50 | incorrect |
| minilm-l6 | 1 | 4 | The text does not name the specific pioneer of The Hive Mind Exhibit; it offers viewers brushes, sprays, stencils, and colors to contribu... | 0.50 | incorrect |

### `aomvektu-q1`

- Question: On which date did Cynthia Robinson encounter the Phantom Procession in Glenhollow?
- Reference answer: October 14th, 2023.
- Gold chunks: aomvektu#1

| condition | hit@5 | first gold rank | answer | token recall | judge |
|---|---|---|---|---|---|
| no_context |  |  | October 28, 1997 | 0.33 | incorrect |
| oracle |  |  | October 14th, 2023 | 1.00 | correct |
| bm25 | 0 | 19 | The provided text does not mention Cynthia Robinson or a specific date for her encounter. | 0.00 | incorrect |
| bge-base | 1 | 4 | October 14, 2023 | 0.67 | correct |
| bge-small | 0 | 9 | The provided text does not mention a person named Cynthia Robinson or a specific date for her encounter. | 0.00 | incorrect |
| minilm-l12 | 1 | 2 | October 14, 2023. | 0.67 | correct |
| minilm-l6 | 1 | 3 | October 14, 2023 | 0.67 | correct |

### `apdbrqjs-q3`

- Question: What is the purpose of the Glowing Ember Soup during the Festival of Lanterns according to Chef Aarav Mehta?
- Reference answer: It serves as a symbolic light in the darkness and offers warmth.
- Gold chunks: apdbrqjs#1

| condition | hit@5 | first gold rank | answer | token recall | judge |
|---|---|---|---|---|---|
| no_context |  |  | To bring warmth and light to those in need. | 0.33 | correct |
| oracle |  |  | It serves as a symbolic light in the darkness and a warm reprieve from the cold. | 0.67 | correct |
| bm25 | 1 | 1 | It serves as a symbolic light in the darkness. | 0.67 | correct |
| bge-base | 1 | 1 | It serves as a symbolic light in the darkness and provides a warm reprieve from the cold. | 0.67 | correct |
| bge-small | 1 | 1 | It serves as both a warm reprieve from the cold and a symbolic light in the darkness. | 0.67 | correct |
| minilm-l12 | 0 | 18 | The provided text does not mention a "Glowing Ember Soup," "Chef Aarav Mehta," or a "Festival of Lanterns." | 0.00 | incorrect |
| minilm-l6 | 0 | 15 | The provided text does not mention "Glowing Ember Soup" or "Chef Aarav Mehta," so their purpose cannot be determined from the context. | 0.00 | incorrect |

### `assxbyoe-q4`

- Question: What key topic did attorney Robert Clarkson discuss at the Cyber Law Symposium on November 27, 2023?
- Reference answer: He discussed the intertwining of cybersecurity and legal accountability.
- Gold chunks: assxbyoe#2, assxbyoe#3

| condition | hit@5 | first gold rank | answer | token recall | judge |
|---|---|---|---|---|---|
| no_context |  |  | Cybersecurity and digital privacy. | 0.17 | incorrect |
| oracle |  |  | The intertwining of cybersecurity and legal accountability. | 0.67 | correct |
| bm25 | 1 | 1 | The intertwining of cybersecurity and legal accountability. | 0.67 | correct |
| bge-base | 1 | 1 | The intertwining of cybersecurity and legal accountability. | 0.67 | correct |
| bge-small | 0 | 34 | The provided text does not mention an attorney named Robert Clarkson or his specific discussion topics at the Cyber Law Symposium on Nove... | 0.00 | incorrect |
| minilm-l12 | 1 | 1 | The intertwining of cybersecurity and legal accountability. | 0.67 | correct |
| minilm-l6 | 0 | 9 | The question cannot be answered because the provided context mentions an attorney named Robert Castillo, not Robert Clarkson, and does no... | 0.00 | incorrect |

## Judge versus token metrics

- Judge says correct but token recall < 0.3: 76 of 1050 judged trials.
- Judge says incorrect but the answer contains a reference answer verbatim: 0.

### Correct by the judge, low token recall (up to 8)

| query | condition | answer | reference | token recall |
|---|---|---|---|---|
| `aajchomv-q3` | no_context | The narrator noticed improved mobility and reduced pain. | Less joint pain and more endurance. | 0.20 |
| `abocblif-q2` | bge-base | They use AR sparingly and purposefully. | They use AR sparingly and with the purpose to align with the curator's vision and the artist's intent witho... | 0.24 |
| `abocblif-q2` | bge-small | They use AR sparingly and purposefully to ensure it complements rather than overwhelms the artworks. | They use AR sparingly and with the purpose to align with the curator's vision and the artist's intent witho... | 0.24 |
| `abocblif-q2` | bm25 | They adopt a policy of using AR sparingly and purposefully. | They use AR sparingly and with the purpose to align with the curator's vision and the artist's intent witho... | 0.18 |
| `abocblif-q2` | minilm-l12 | They adopt a policy of using AR sparingly and purposefully. | They use AR sparingly and with the purpose to align with the curator's vision and the artist's intent witho... | 0.18 |
| `abocblif-q2` | oracle | They have adopted a policy of using AR sparingly and purposefully. | They use AR sparingly and with the purpose to align with the curator's vision and the artist's intent witho... | 0.18 |
| `acwygyyp-q4` | bm25 | Equivance United envisions a future where diversity and inclusion are central to its essence, fostering an ... | Their vision is a cohesive and unconditionally accepting future, taking past strides as stepping stones. | 0.10 |
| `acwygyyp-q4` | oracle | To uphold an inclusive culture as its essence and foster unconditional acceptance of diversity. | Their vision is a cohesive and unconditionally accepting future, taking past strides as stepping stones. | 0.00 |

