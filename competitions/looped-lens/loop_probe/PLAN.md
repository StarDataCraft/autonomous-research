# Do different loop passes encode the intermediate?

This protocol fixes the partitions, probes and evaluation before fitting. A probe is a diagnostic classifier, separate from a challenge submission. The goal is to test intermediate-value recovery after controlling for the final answer.

## Data and separation

Use only the public training rows of the two arithmetic families in the pinned CHARLIE cache and its restart-families companion. Recompute intermediate and final values and check the read position against the pinned tokenizer. Hold out six single-digit operation structures for evaluation. They use left and right groupings of addition, multiplication and the identity (x − y) + z = x − (y − z). Hold out three further structures for development, (a*b)-c, c+(a-b) and (a+b)-c. Train on the remaining single-digit structures and the wider-operand arithmetic family. Remove the ordered operand triples of primary test pairs from training and development. Exclude repeated input texts and overlap with earlier public benchmarks.

Construct the primary test by matching the same family of identities, three numbers in identical displayed order and a single final answer. Require opposite groupings, different intermediates and neither intermediate among the literal operands. There are 91 candidate pairs before checks. Their natural-language wrappers can differ. Report the narrower same-wrapper subset separately. The subtraction identity also changes an operator. Report the pure associative subset separately. Secondary single-question evaluation uses all six held-out structures. It may share operand triples with fitting rows. Question templates are exclusive to each split.

## Training and selection

Fit an independent linear ridge decoder at visits 9, 13 and 17 on each of the three passes, plus visit 47. These are physical layers 9, 13 and 17 with offsets of 0, 12 and 24, and a late comparison layer. Consume one incoming 2,304-dimensional vector at the read position only. Unit-normalize each example. Center and rescale by training mean squared distance. Fit centered one-hot targets, with intercept, over the training vocabulary of decimal values. Choose one regularization value from 0.01, 0.1, 1 and 10 by mean development top-one accuracy over visits. Select one visit by its development top-one score at that value. Break ties by earlier listed value or visit. Freeze the exported float32 parameters before scoring test states. Keep all visits visible in the report. Do not combine visits at inference.

## Endpoints

Primary endpoint at the selected visit is forced assignment. For each pair, compare the sum of the two true label scores with the sum after swapping labels. Count ties as half. A final-answer-only predictor always ties. Also report the fraction where both rows individually prefer their own value to its partner, and the stricter fraction where both predictions are correct over the full fitted vocabulary. Report the single-item top-one and top-five rates. The two-choice diagnostic is not full-vocabulary accuracy.

Report paired-assignment uncertainty by resampling final-answer groups 10,000 times with seed 20261217. Estimate the pass-three minus pass-one change averaged over the three aligned layers with the same grouped resampling. Compare to the model's unembedding restricted to the same numeric labels and to a probe fitted with labels permuted within training templates at the selected visit. Report an additive operand-position and template baseline as a shortcut check. No causal claims or predictions of leaderboard scores.

## Independent controls

Build a new balanced bank of symbolic pairs with the exact same ordered operands and final answer. Reserve it for future model runs. Verify both expressions with an independent parser. Never present its generated labels as new inference results.

## Pre-fit coverage amendment

The first metadata-only check found no zero examples in training, with 30 in development, 86 in evaluation and 18 among the 182 paired rows. Before fitting or evaluating any probe, exchange the development structure c+(a-b) with c-(a+b). This gives the training set 30 examples of zero and covers all 51 labels. All six test structures and 91 pairs are unchanged. The development set now contains 333 items. The primary test has 49 final-answer clusters. Use 95% percentile intervals. The same-wrapper subset matches the broad style (Compute, symbolic question, prose or bare expression), not necessarily every character outside the operands.
