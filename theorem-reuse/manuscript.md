# Compression does not foretell reuse: a prospective test on two formal mathematics libraries

**English** · [中文](manuscript.zh.md) · [Illustrated overview](README.md)

*Independent computational study, 24 December 2026. Not peer reviewed, and not publication-ready (see Limitations).*

## Abstract

Several recent proposals treat compression, meaning a long proof behind a short statement, as an intrinsic measure of a theorem's value that could steer autonomous mathematical discovery. The main quantitative support is a rank correlation of 0.756 in Mathlib between a compression ratio and a utility score equal to citations times proof length. Proof length appears in both quantities, and no null model was reported. We test the idea in two ways. First, we recompute correlations of this type and compare them with a null in which citation counts are shuffled among theorems. In Mathlib we obtain 0.774 against a null of 0.772; in Metamath's set.mm, 0.446 against 0.503. The correlation is therefore almost entirely arithmetic. Second, we test prediction. We measure 15,276 set.mm theorems in the year they were born and count citations by other contributors over the next three years. Compression at birth ranks reused theorems *below* unused ones (AUC 0.350, 95% CI 0.313–0.443). In Mathlib (31,677 theorems, two-year horizon) it is uninformative (AUC 0.509, 0.497–0.519). Reuse in set.mm is foreseeable from other birth features: a forward-chained model reaches AUC 0.80, mostly because short, general statements with short proofs are reused. Compression does pick out *celebrated* theorems (AUC 0.65–0.88), and none of the 83 celebrated theorems is among the 2% most cited. Being admired and being used are different kinds of importance. An objective that rewards compression alone targets the first.

## 1. Introduction

Can a system recognise the importance of a discovery before knowing its applications? The question matters for automated discovery, where a system must choose among unlimited valid statements. One family of answers is compression: a result is valuable if it packs much reasoning into little text.

Formal mathematics offers an unusually clean test. Citations are logical dependencies checked by machine rather than social acknowledgements. Libraries keep dated histories, so features can be measured at birth and outcomes observed later.

## 2. Related work

**Compression as value.** Bengio and Malkin [1] proposed that a theorem's usefulness lies in how efficiently it helps compress the set of provable statements. Aksenov et al. [2] modelled human mathematics as its compressible part and proposed proof-to-statement ratios as measures of interest, without validating them on an outcome. Patel et al. [3] defined intrinsic interestingness as proof length over statement description length, trained a 27B model around it, and reported Spearman 0.756 with utility, excluding uncited theorems.

**Closest empirical work.** He et al. [4] related compression to reuse in Mathlib with length controls. They found an odds ratio of about 0.93 per doubling of written proof length, in a cross-sectional design. Gangloff [5] predicted later additions to curated theorem lists and, for definitions, later use; the proof/statement ratio reached AUC 0.67–0.69 on list membership. We found no earlier prospective test of compression against theorem reuse, and no permutation null for the 0.756 correlation. Our search was limited (Section 7), so this is not a claim of priority.

**Background.** Kaliszyk and Urban [6] defined lemma usefulness for automated provers. Veldhuizen [7] derived limits on library reuse from Kolmogorov complexity. Network studies of Metamath [8] and Mathlib [9] describe dependency structure. In science at large, novel papers are riskier and recognised late [10].

## 3. Research question

Does compression at birth foretell how often others will reuse a theorem? If not, what explains the reported correlation, and what does foretell reuse?

We fixed five hypotheses before computing any outcome (`notes/PROTOCOL.md`, committed locally first):

| | Mechanism | Prediction |
|---|---|---|
| H1 Compression value | A theorem is used in proportion to the proof work it saves | Reuse rises with proof length P at fixed statement length S; AUC of P/S ≥ 0.60 |
| H2 Applicability | A theorem is used when a future goal happens to match it; the proof is invisible to the user | Reuse falls with S; no effect of P |
| H3 Library economy | Only lemmas that pay for their storage are kept, so rarely matched ones survive only if long | Reuse falls with P *because of* selection |
| H4 Frontier | Later activity decides, not the theorem | Intrinsic features add < 0.02 AUC to context |
| H5 Hindsight only | Importance is not visible at birth | Birth-feature AUC < 0.60 |

**Why the reported correlation is not diagnostic.** Write p = log P, s = log S and n = log citations among cited theorems. Then

Cov(n + p, p − s) = [Var(p) − Cov(p, s)] + Cov(n, p − s).

The bracket does not involve citations. Shuffling citations sets only the last term to zero in expectation. So the excess over a shuffled null, not the raw correlation, measures whether compression relates to use. This is an identity for covariances; for rank correlations we rely on the permutation itself.

## 4. Methods

**set.mm.** We took year-end snapshots for 2016–2026 from the public repository. For each year T = 2016–2023, the cohort is every theorem contributed that year and present at year end. Features use that snapshot only. The outcome is citation, in the snapshot three years later, by theorems contributed after year T by a *different* contributor. Theorems marked obsolete, alternative or discouraged were excluded. S counts tokens of hypotheses and conclusion. P counts logical steps of the written proof. Unfolded proof length expands every citation down to axioms; unfolded statement size weights symbols by their definitions.

**Mathlib.** We took seven snapshots, June 2023 to December 2026. Births are declarations absent from the previous half-yearly snapshot (three cohorts). Reuse is a textual mention by a new declaration in a different file within two years. We kept theorems whose last name component is unique, contains an underscore and has at least ten characters. S and P count source tokens. Automation such as `simp` hides some uses from this measure.

**Analysis.** AUCs are computed within cohort and averaged. Intervals are percentile bootstraps clustered by contributor (set.mm) or file (Mathlib). Prediction is forward-chained: a cohort is predicted only from cohorts whose three-year outcome was already complete. Models are gradient-boosted trees, or logistic regression for one or two features.

**Unnamed fragments (test of H3).** We sampled connected proof fragments of k steps that nobody named, and counted exact recurrences in later proofs by others. Fragments that recur tend to be turned into lemmas and so disappear from this pool. We therefore repeated the test after inlining, one level deep, every lemma born after the cohort began.

## 5. Results

### 5.1 The retrospective correlation is what shuffled citations give

![Figure 1](figures/en/09_null.png)

*Figure 1. Observed correlation, the same correlation with citation counts shuffled, and the correlation with citations alone.*

| Library, proof measure | Cited theorems | ρ(utility, compression) | Shuffled null, mean [range] | ρ(citations, compression) |
|---|---|---|---|---|
| Mathlib, written | 77,405 | 0.774 | 0.772 [0.769, 0.776] | −0.06 |
| set.mm, written | 40,717 | 0.446 | 0.503 [0.493, 0.512] | −0.19 |
| set.mm, unfolded | 40,717 | 0.927 | 0.927 [0.927, 0.928] | −0.30 |

Our Mathlib value is close to the published 0.756, although our length measures differ. In written set.mm proofs the true correlation is *lower* than chance pairing would produce.

### 5.2 Compression at birth does not predict reuse

![Figure 2](figures/en/05_cohorts.png)

*Figure 2. AUC of single birth features for later reuse by others. Values below 0.5 mean that larger values go with less reuse.*

| AUC | set.mm (N = 15,276) | Mathlib (N = 31,677) |
|---|---|---|
| Compression P/S | 0.350 [0.313, 0.443] | 0.509 [0.497, 0.519] |
| Proof length P | 0.233 [0.191, 0.286] | 0.500 [0.489, 0.512] |
| Statement length S | 0.285 [0.219, 0.335] | 0.478 [0.466, 0.492] |

H1 fails in both libraries. The *reversal* is specific to set.mm, where compression is below 0.5 in all eight cohorts. It also holds when theorems are compared within contributor and cohort (0.286), and for transitive dependence instead of direct citation (0.387).

In regressions controlling for area, contributor record and position, both lengths lower reuse in set.mm. Per doubling, log-odds change by −0.47 [−0.60, −0.28] for P and −0.28 [−0.44, −0.22] for S. In Mathlib the statement effect survives (−0.10 [−0.15, −0.06]) and the proof effect is near zero (−0.02 [−0.04, 0.00]). Since P and S push the same way, their ratio cancels signal.

The set.mm reversal is driven by short utility lemmas. Among theorems with at least 9 proof steps, the compression AUC is 0.51; with at least 17, 0.55. Proof length alone stays below 0.37 in every range tested.

### 5.3 Reuse is foreseeable in set.mm from other features

| Birth features, forward-chained, 2019–2023 | Mean AUC [95% CI] |
|---|---|
| Compression measures | 0.673 [0.626, 0.716] (learned with reversed sign) |
| Proof length only | 0.751 [0.699, 0.796] |
| Context (area, contributor, activity) | 0.701 [0.655, 0.787] |
| Statement features | 0.798 [0.765, 0.837] |
| Statement + proof | 0.804 [0.759, 0.843] |
| Statement + proof + context | 0.801 [0.767, 0.850] |
| Uses already seen by year end | 0.645 [0.595, 0.708] |

Intrinsic features add 0.10 [0.05, 0.15] to context, which rejects H4. Context adds nothing to intrinsic features in AUC, but it raises average precision from 0.27 to 0.34, so it helps identify the top of the list. H5 is rejected for set.mm. It is not rejected for Mathlib, where our cruder birth features reach only 0.58 in cross-validation grouped by file.

![Figure 3](figures/en/07_hindsight.png)

*Figure 3. Predicting reuse in years 3–4 after birth (7,908 set.mm theorems, 2019–2022). Bands are 95% intervals.*

For reuse in years 3–4, the birth-only model scores 0.79. Counting actual uses reaches 0.69 after 12 months and 0.76 after 24. The intervals overlap by 24 months.

### 5.4 The size–reuse trade-off does not need selection

![Figure 4](figures/en/08_scaling.png)

*Figure 4. Mean later uses against size, for named lemmas and unnamed proof fragments (set.mm).*

If storage selection created the trade-off (H3), unnamed fragments should show little of it. They show at least as much. Fitting mean uses ∝ size^(−β) over 3–32 steps gives β = 1.4 [0.8, 1.6] for named lemmas and 3.3 [3.0, 4.4] for fragments after inlining. Over 6–32 steps the exponents agree: 1.4 [1.0, 1.7] and 1.4 [1.2, 2.5]. Without the inlining correction the fragment exponent was 6.2, so our first control was biased. The simplest reading is that longer patterns are rarer to begin with. This refutes the selection explanation. H2 is also incomplete, since P matters in set.mm beyond S.

For named lemmas with three or more steps, β = 1.3 [1.0, 1.6] over all cohorts. The proof text saved by later reuse, uses × (P − 1), therefore shows no clear trend with size. Two-step lemmas stand out: they are 10% of births and 27% of the text saved. In Mathlib uses fall only slightly with P, so by the same formula longer theorems do save more text. That follows from the weighting, not from being used more.

### 5.5 Admired and used theorems differ

![Figure 5](figures/en/01_landscape.png)

*Figure 5. Theorems of set.mm: citations against compression (unfolded proof).*

| AUC over the 2026 set.mm library | Celebrated (83 theorems) | Top 2% by citations |
|---|---|---|
| Compression, written | 0.645 [0.586, 0.702] | 0.258 |
| Compression, unfolded | 0.878 [0.844, 0.908] | 0.188 |
| Citations | 0.333 | – |

Celebrated theorems are those whose comments mention the "Metamath 100" list. Their median citation count is 1, and none is in the top 2%. This agrees with the list-membership result of [5] and explains why compression can look right to experts while failing to predict use.

## 6. Discussion

The evidence separates two notions that "interestingness" merges. Compression tracks *destinations*: results worth reaching. Reuse concentrates in *tools*: short general statements that many later arguments pass through. A system rewarded only for compression should be expected to produce destinations.

The practical lesson is about validation. Any utility defined as count × size will correlate with any intrinsic score that contains size. Reports should give the correlation with the count alone, or the excess over a shuffled null, and keep unused items in the sample.

The libraries disagree about proof length, and we do not know why. set.mm proofs are explicit and heavily minimised, while Lean automation hides both steps and uses. Library culture is another candidate.

**Status of claims.** *Derived:* the covariance identity. *Replicated in two libraries:* the null matches or exceeds the observed correlation; compression at birth does not positively predict reuse; longer statements are reused less. *Observed in one library:* the reversal, the forward AUC of 0.80, the scaling exponents, the split between celebrated and used. *Speculative:* the destination/tool interpretation for automated discovery.

## 7. Limitations

- We did not rerun the analysis of [3] on its data or with its exact length measures. We show that the same construction gives a similar value under a null, not that their computation is wrong. Citations × proof length is also a legitimate definition of text saved; it just cannot show that compressed theorems are used more.
- Reuse is only one form of value. Our outcome says nothing about beauty, difficulty or external applications.
- set.mm has few contributors (6–21 per cohort), so its intervals rest on few clusters.
- Features are measured at year end, up to 12 months after contribution. Proofs may have been shortened in that time.
- Mathlib reuse is textual, restricted to distinctively named theorems, and misses `simp`. Compiled dependency data would be better.
- "External" means a different contributor in set.mm but a different file in Mathlib.
- Fragments are matched by exact proof structure and lemmas are inlined one level only.
- The protocol was committed locally, not publicly registered. The robustness tests, fragment test and celebrated-theorem test were added after the first results; the protocol addenda say which. The addenda were written between runs but committed together with the first results.
- Papers were read through a page-reading tool that returns extracts; [2] and [5] were only partly visible. Items [1] and [6]–[10] are known to us from abstracts or search extracts only.
- Everything is observational.

## 8. Conclusion

In two formal libraries, the correlation offered as evidence that compression signals usefulness is reproduced by shuffling the usefulness data. Measured at birth, compression does not predict reuse in Mathlib and predicts less of it in set.mm. Some future reuse is foreseeable there, but from brevity and generality.

## References

1. Bengio Y, Malkin N. Machine learning and information theory concepts towards an AI Mathematician. [arXiv:2403.04571](https://arxiv.org/abs/2403.04571).
2. Aksenov V, Bodnia E, Freedman MH, Mulligan M. Compression is all you need: Modeling Mathematics. [arXiv:2603.20396](https://arxiv.org/abs/2603.20396), 2026.
3. Patel N, Rammal A, Hayat A, Munos R, Kempe J. Learning to Discover Interesting Mathematics. [arXiv:2609.28603](https://arxiv.org/abs/2609.28603), 2026.
4. He Y, Jiang H, Jiang J, Zhang X, Kirkley A. Knowledge compression and reuse in AI and human contributions to mathematics. [arXiv:2612.04372](https://arxiv.org/abs/2612.04372), 2026.
5. Gangloff S. What makes a theorem interesting? Operationalizing interestingness for open-ended exploration. [arXiv:2611.02905](https://arxiv.org/abs/2611.02905), 2026.
6. Kaliszyk C, Urban J. Learning-assisted theorem proving with millions of lemmas. [arXiv:1402.3578](https://arxiv.org/abs/1402.3578); J. Symbolic Computation, 2015.
7. Veldhuizen TL. Software Libraries and Their Reuse: Entropy, Kolmogorov Complexity, and Zipf's Law. [arXiv:cs/0508023](https://arxiv.org/abs/cs/0508023), 2005.
8. Ribeiro RR, Barbosa VC, Gonzaga FB. Graph based analysis of mathematical knowledge structure on Metamath. [Universidade Federal de Alfenas](https://www.unifal-mg.edu.br/dcc/wp-content/uploads/sites/221/2022/01/TCC_ReuelRRibeiro.pdf).
9. The Network Structure of Mathlib. [arXiv:2604.24797](https://arxiv.org/abs/2604.24797), 2026.
10. Wang J, Veugelers R, Stephan P. Bias against novelty in science. Research Policy 46(8):1416–1436, 2017. [NBER w22180](https://doi.org/10.3386/w22180).

Data: [metamath/set.mm](https://github.com/metamath/set.mm), [leanprover-community/mathlib4](https://github.com/leanprover-community/mathlib4). Exact commits are listed in `code/snapshots_*.txt`.
