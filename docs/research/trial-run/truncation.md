# Truncation probe: repliqa, 700 queries, 15660 chunks

| model | native max_seq_length | chunks longer than native limit | Hit@5 native | Hit@5 at 512 | MRR@5 native | MRR@5 at 512 |
|---|---|---|---|---|---|---|
| minilm-l12 | 128 | 91.0% (median 318 tokens) | 0.494 | 0.730 | 0.387 | 0.578 |
| minilm-l6 | 256 | 82.1% (median 318 tokens) | 0.713 | 0.746 | 0.555 | 0.589 |
