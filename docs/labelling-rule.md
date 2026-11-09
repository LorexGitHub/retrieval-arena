# Labelling rule

You label answers that a language model wrote to questions about short texts. Each row of your
sheet gives a question, a reference answer and the model's answer. Decide one thing: does the
answer state the essential information of the reference answer? Write **1** (correct) or **0**
(incorrect) in `human_correct`. You do not see the text the question is about, and you do not need
it. Judge against the reference answer only.

## The rule

**Correct (1)** if the answer states the essential information of the reference answer, or of any
one reference answer when several are given (separated by `|`). Other wording, a shorter answer
and extra details are allowed. A detail more exact than the reference counts as an extra detail,
unless it contradicts the reference.

**Incorrect (0)** if the answer leaves out or gets wrong part of the essential information,
contradicts the reference, gives a different fact, is too vague to check, or does not answer. An
answer that says the information is unknown or not in the text is incorrect.

## Invented examples

| question | reference | answer | label | why |
|---|---|---|---|---|
| Who founded the Tarnwick rowing club? | Edda Morrow | The club was started by Edda Morrow. | 1 | other wording |
| Why did the Pellin bakery close its second shop? | Rent rose and two bakers left. | Higher rent and losing two bakers. | 1 | shorter |
| What did the Oskvale council approve? | a new footbridge | A new footbridge over the canal, costing about 2 million. | 1 | extra details |
| When did the Brask library reopen? | in spring 2025 | On 14 April 2025. | 1 | more exact, no contradiction |
| Which colour was chosen for the trams? | green \| dark green | Dark green. | 1 | matches one reference |
| What two prizes did Lio Venn win? | a medal and a travel grant | A medal. | 0 | part missing |
| How did the Quarry Lane festival change? | It moved to June and dropped the entry fee. | It moved to June and doubled the fee. | 0 | part wrong |
| How many boats joined the regatta? | 30 | 35 | 0 | wrong number |
| What did the mayor say about the dam? | She supports rebuilding it. | She opposes the plan. | 0 | contradicts |
| What is the Hollin app used for? | booking sports courts | Tracking your running times. | 0 | different fact |
| What caused the delay at Fenmore station? | a signal failure | There were some technical issues. | 0 | too vague to check |
| Who designed the Ardley tower? | Mara Quist | The text does not say who designed it. | 0 | does not answer |

## How to label

1. Label the `dev` rows first; they come first in your sheet. Compare them with the author's
   labels, then reread this rule wherever you differ.
2. Label the `val` rows on your own. Do not discuss any `val` row until every rater has finished.
3. Label every row. If you are unsure, decide by the rule above, not by how plausible the answer
   sounds.
4. Unzip the folder you received, then double-click `label.bat` to label in a terminal window. If
   Windows shows "Windows protected your PC", click **More info**, then **Run anyway**. Every answer
   is saved at once, so you can close the window and continue later. When every row is labelled,
   send `annotation_<NAME>.csv` back.
