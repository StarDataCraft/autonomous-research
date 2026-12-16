# Does prioritizing numbers recover hidden intermediate values?

## Plan before new scoring

On the 323 earlier public examples, 253 of 261 failures never named the correct option in any of ten lists. Only two were ties for first. Of the 30 misses where the best extended lexical rank was 11–20, 29 were arithmetic. We used those 323 and the earlier 288 for exploration. A candidate gained 13 and lost 4 on the first set, then gained one and lost one on the second. These results motivated a separate check.

Fix all visits, the model and its head. At a single visit preserve the leading five Lexical Lens tokens. If at least eight distinct decimal classes occur among the first 128 raw tokens, fill the last five slots with the highest-ranked remaining decimal classes. Otherwise keep the original list. Break ties in the raw prefix using the first 128 entries of torch topk(512), exactly as in exploration. Only tokenizer metadata and the current activation enter this rule. It can promote a distractor, suppress a useful word or merely increase hits on frequent numbers.

Evaluate every remaining eligible public math_two and math_two_sd test item and check mind and typo validation rows for regressions. Exclude all previous exact inputs and IDs. These are new items from familiar templates. Use the same official string matcher. Primary endpoint is mean family accuracy change on the two arithmetic families with a paired, family-stratified 95% percentile interval, 10,000 draws and seed 20261216. Report gains and losses separately.

Also estimate the expected lift if the same readouts were assigned to a different question of the same family and operation kind. Average over all other items within each kind, omit singleton kinds from this diagnostic only, and compare with matched lift on the same rows. This checks how much a generic change in coverage can explain. Never feed answer choices into the lens. Advance only if the primary lower bound exceeds zero, neither control family loses net passes and matched lift exceeds mismatched lift on average. Keep the released candidate unchanged until a broader evaluation.

## Failure accounting

The [audit](diagnosis.json) uses the organizers' local matcher and voting code on the exact ten tokens per visit from the released kit. A missing target means that no line names it under string matching. It does not imply that the concept is absent from the internal state. Counts below are mutually exclusive.

| Data already seen | Passed | Target absent | Named but no vote | Tied for first | Outvoted |
|---|---:|---:|---:|---:|---:|
| 323 public questions | 62 | 253 | 2 | 2 | 4 |
| 288 earlier questions | 60 | 201 | 9 | 4 | 14 |

In 204 of the 253 misses with no target, no option received a vote. A diagnostic extension of each list kept its actual ten tokens and appended new lexical classes in score order. The best exact match appeared at 11–20 on 30 items, 21–50 on 51, 51–100 on 39, and outside the first 100 on 133. The extension is a post-hoc measurement. It never enters the scored lists. Fixing the vote count alone while keeping the returned tokens can recover at most eight cases under this matching rule.

## Frozen evaluation

| New public rows | Lexical Lens | Numeric variant | Gained | Lost |
|---|---:|---:|---:|---:|
| Two operations | 23/132 | 29/132 | 9 | 3 |
| Single-digit operands | 37/220 | 43/220 | 11 | 5 |
| Recall while copying | 0/70 | 0/70 | 0 | 0 |
| Typo completion | 40/60 | 40/60 | 0 | 0 |

Across the two arithmetic families, the equal-weighted score moved from 17.12% to 20.76%. The 95% paired bootstrap interval on the difference was +0.61 to +6.82 percentage points. Both non-arithmetic control families held steady. The zero on recall means this control has no power to detect a loss from an already failing model.

**Decision. Keep the numeric variant experimental.** On the 351 items with another example of the same operation kind, matching each item with its own readout yielded a +3.64 point gain. Assigning a different item's entire readout from that kind yielded a +4.85 point gain. This measures the *change between methods* under each assignment. Both methods still scored higher in absolute terms on matching inputs. The variant increases coverage of likely numbers even when disconnected from the current item. Its incremental score does not demonstrate stronger question-specific decoding. The bootstrap interval above measures only the matched score change.

The mismatch control averages every other candidate for a question inside each operation kind, then averages questions within each family and finally the two families. It uses 5,442 ordered non-self pairings per method and excludes one singleton. The pairings share questions and cannot be counted as 5,442 independent observations. This is a diagnostic, with no change to competition scoring.

[Arithmetic results](numeric_arithmetic.json) · [Non-arithmetic controls](numeric_control.json) · [Decision checks](numeric_checks.txt) · [Exploratory trials](numeric_dev.json)

## Does the previous release pass the same control?

We repeated the comparison post hoc for plain and Lexical Lens on the same two operation families. Recomputing the lexical readouts from the full projection reproduced every stored token ID. See the [paired assignment results](specificity.json). Changes use percentage points and equal family weights on rows with a same-kind partner.

| Comparison | Eligible questions | Matched change | Mismatched change |
|---|---:|---:|---:|
| Plain to Lexical Lens, earlier arithmetic subset | 160 | +7.50 | +9.42 |
| Plain to Lexical Lens, fresh arithmetic subset | 351 | +3.19 | +4.75 |
| Lexical Lens to numeric variant, fresh arithmetic subset | 351 | +3.64 | +4.85 |

The original results remain useful measures of the local judge's pass rate. The contrast above weakens the case that either filtering step improved question-specific arithmetic decoding. It cannot determine whether the differences between matched and mismatched gains are statistically significant.

A more informative next study would vary one operand at a time, balance target frequencies and keep final answers fixed while intermediate values change. Test a learned per-visit projection on held-out expression templates. Require the readout to track the changed intermediate while keeping the same scoring budget. Do not select another method on these used rows.

## Reproduce

Begin with the public cache and pinned checkout described in [REPLAY.md](REPLAY.md). The earlier rounds must already be present. Use the unmodified entry from the kit for `ENTRY`. The following scripts write only aggregate results to this directory. Token rankings stay in the external cache. No remote inference or paid judge runs.

```bash
python -B trace_ranks.py "$CACHE" "$UPSTREAM" "$ENTRY"
python -B diagnose.py "$CACHE" "$UPSTREAM" "$ENTRY"
python -B numeric_trial.py "$CACHE" "$UPSTREAM" "$ENTRY"
python -B fetch_numeric.py "$CACHE"
python -B trace_ranks.py "$CACHE" "$UPSTREAM" "$ENTRY" arithmetic control
python -B numeric_check.py "$CACHE" "$UPSTREAM" "$ENTRY"
python -B verify_numeric.py "$CACHE"
python -B specificity.py "$CACHE" "$UPSTREAM" "$ENTRY"
```

The verifier checks all 1,723 input strings, IDs and activation hashes across the eight partitions. Exact separation leaves shared templates, repeated facts and selection effects in public data. These results cannot estimate the hidden leaderboard score.
