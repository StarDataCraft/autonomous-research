# Does prioritizing numbers recover hidden intermediate values?

## Plan before new scoring

On the 323 earlier public examples, 253 of 261 failures never named the correct option in any of ten lists. Only two were ties for first. Of the 30 misses where the best extended lexical rank was 11–20, 29 were arithmetic. We used those 323 and the earlier 288 for exploration. A candidate gained 13 and lost 4 on the first set, then gained one and lost one on the second. These results motivated a separate check.

Fix all visits, the model and its head. At a single visit preserve the leading five Lexical Lens tokens. If at least eight distinct decimal classes occur among the first 128 raw tokens, fill the last five slots with the highest-ranked remaining decimal classes. Otherwise keep the original list. Break ties in the raw prefix using the first 128 entries of torch topk(512), exactly as in exploration. Only tokenizer metadata and the current activation enter this rule. It can promote a distractor, suppress a useful word or merely increase hits on frequent numbers.

Evaluate every remaining eligible public math_two and math_two_sd test item and check mind and typo validation rows for regressions. Exclude all previous exact inputs and IDs. These are new items from familiar templates. Use the same official string matcher. Primary endpoint is mean family accuracy change on the two arithmetic families with a paired, family-stratified 95% percentile interval, 10,000 draws and seed 20261216. Report gains and losses separately.

Also estimate the expected lift if the same readouts were assigned to a different question of the same family and operation kind. Average over all other items within each kind, omit singleton kinds from this diagnostic only, and compare with matched lift on the same rows. This checks how much a generic change in coverage can explain. Never feed answer choices into the lens. Advance only if the primary lower bound exceeds zero, neither control family loses net passes and matched lift exceeds mismatched lift on average. Keep the released candidate unchanged until a broader evaluation.
