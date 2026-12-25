# F. Critical review

| Objection | Test | Outcome |
|---|---|---|
| The metric encodes the conclusion | Outcome counts citations only, never length | Not an issue for the prospective test; it *is* the issue with the published correlation |
| Shuffling destroys real structure and is unfair | It preserves both marginals and the P–S relation, removing only the link to citations | The excess over the null equals the covariance with citations |
| One contributor's habits | Clustered bootstrap; within-contributor AUC 0.286; per-contributor table | Holds for 10 of 12 contributors |
| Renamed or deleted theorems counted as unused | Drop missing (0.349); key-matched only (0.343) | No change |
| Direct citation is too narrow | Transitive dependence (0.387) | Same direction |
| Driven by trivial utility lemmas | Restrict to ≥ 9 steps (0.51), ≥ 17 (0.55) | **Partly true.** The reversal depends on them; the lack of a useful positive signal does not |
| Specific to Metamath | Mathlib replication | **True for the reversal**; false for the null result and "no positive prediction" |
| Selection by librarians creates the trade-off | Unnamed fragments, with and without inlining | Not needed to explain it |
| Already published? | See `B_literature_map.md` | Components are close to [He et al.] and noted informally by others; we found no equivalent test, after a limited search |

**What would decisively weaken the claims**

- Recomputing the published correlation with its exact measures and finding a large excess over a shuffled null.
- A Mathlib analysis with compiled dependencies, including `simp`, in which compression at birth predicts later use with AUC above 0.6.

# E. Findings by strength

- **Supported in two libraries:** the correlation is reproduced by shuffling; compression at birth is not a positive predictor of reuse; longer statements are reused less.
- **Supported in one library:** reversal, forward predictability, size–reuse exponents, celebrated vs used split.
- **Negative results:** the reversal and the strong effect of proof length do not replicate in Mathlib; context adds no AUC beyond the statement and proof.
- **Unresolved:** why the libraries differ; whether any birth-time measure predicts reuse across libraries.

# H. Next questions, ranked by importance and feasibility

1. **Compiled-dependency replication.** Repeat the prospective test on Mathlib with kernel-level dependencies, including automation, and the published length measures. High importance, high feasibility with a build server.
2. **Causal test.** Add lemmas chosen by compression, by brevity, and at random to a frozen library, then measure prover success on later theorems. Highest importance, moderate feasibility.
3. **What does a discovery system produce under each reward?** Compare compression reward with a reward for predicted reuse: destinations or tools? High importance, needs model training.
4. **A birth-time measure of generality that transfers.** Estimate how often a statement would match goals in held-out areas, and test it in set.mm, Mathlib and Isabelle. High importance, moderate feasibility.
5. **Are two-step lemmas special elsewhere?** They give 27% of text saved from 10% of births in set.mm. Test software libraries for the same concentration. Moderate importance, high feasibility.
