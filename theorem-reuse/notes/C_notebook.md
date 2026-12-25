# C. Research notebook

Hypotheses and predictions are in `PROTOCOL.md`, committed before any outcome was computed. This file records what happened, in order.

1. **Environment.** 2 cores, 8 GB. GitHub reachable; arXiv, OpenAlex APIs blocked from the shell, so papers were read with the web tools.
2. **Question sharpened by the literature.** The first plan was "is importance visible at birth?". Finding the 0.756 correlation, with proof length on both sides,
   turned it into a test of a specific, live claim.
3. **Parser.** Written from scratch for Metamath. Checks: every one of 37,756 proofs in the 2020 snapshot executes to a single conclusion on a stack machine, and
   step counts agree exactly with the faster decoder; citation counts match a separate regular-expression count for all theorems (0 mismatches).
4. **E1/E2, first surprise.** I expected H1 to be weak. I did not expect it to be reversed. The shuffled null exceeded the observed correlation in written set.mm proofs.
5. **Attacks on the reversal (Addendum 1).** Survived: label-matching errors, removing missing theorems, removing the two largest contributors, main library vs personal
   sections, within-contributor comparison, excluding `lem` names, transitive reach, several outcome thresholds. Did *not* fully survive: restricting to longer proofs.
   With at least 9 steps the compression AUC is about 0.5. The reversal comes from short utility lemmas.
   Two of the 12 contributors tested (177 theorems each) show compression AUC above 0.5.
6. **Fragment control, a mistake and its repair (Addendum 2).** I first called unnamed fragments "selection-free". They are not: recurring fragments become lemmas and
   leave the pool. Exponent before repair 6.2, after inlining one level 3.3 (3–32 steps); equal to named lemmas over 6–32 steps. H3 as the cause of the trade-off is rejected
   either way, but the first number was badly biased.
7. **Mathlib, second surprise.** The reversal did not replicate. Compression there is uninformative (0.509) and proof length has no AUC signal.
   The claim was narrowed from "compression anti-predicts reuse" to "compression does not positively predict reuse".
8. **Mathlib retrospective null.** 0.774 observed, 0.772 shuffled. This is the strongest and most general result, and the central claim was moved here.
9. **Birth-time predictability is library-specific.** 0.80 in set.mm; 0.58 in Mathlib with cruder features. Not claimed as general.
10. **Failures along the way.** A partial-clone checkout of Mathlib stalled and was replaced by shallow fetches. Two regressions ran out of memory and were replaced by a small
    IRLS solver (`irls.py`). An early contributor count by `grep` missed wrapped lines; the parser handles them.

## Hypothesis verdicts

| | Verdict | Basis |
|---|---|---|
| H1 compression value | Rejected in both libraries | AUC 0.350 and 0.509; slope on P negative (set.mm) or about zero (Mathlib) |
| H2 applicability | Partly supported | Statement length lowers reuse in both; but P also matters in set.mm |
| H3 library economy as cause | Rejected | Unnamed fragments decline at least as steeply |
| H4 frontier only | Rejected in set.mm | Intrinsic features add 0.10 [0.05, 0.15] AUC |
| H5 hindsight only | Rejected in set.mm, open in Mathlib | 0.80 vs 0.58 |
