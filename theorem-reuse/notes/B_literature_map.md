# B. Literature and conceptual map

Access levels: **R** = page read through a page-reading tool that returns extracts (not a line-by-line reading); **P** = same, but the page was truncated;
**S** = abstract or search extract only. Direct access to the arXiv and OpenAlex APIs was blocked in this environment.

| Source | Access | What it contributes | Gap relevant here |
|---|---|---|---|
| Patel et al., arXiv:2609.28603 | R | Interestingness = proof length / description length; ρ = 0.756 with citations × proof length | Shared factor, uncited theorems excluded, no null, no time split |
| Aksenov et al., arXiv:2603.20396 | P | Mathematics as the compressible region; ratios as measures of interest; notes the correlation is partly built in | No outcome validation; built-in part not quantified |
| He et al., arXiv:2612.04372 | R | Compression debt; about 0.93 odds of being called per doubling of proof length | Cross-sectional; suggests an early indicator but does not test one |
| Gangloff, arXiv:2611.02905 | P | Forward prediction of curated lists; ratio reaches AUC 0.67–0.69 | Theorem reuse not a forward outcome in the visible part |
| Theorem Reuse and the Language of a Formalization, arXiv:2612.32601 | S | Predicts transfer from projects into Mathlib | Different outcome (transfer) |
| Bengio & Malkin, arXiv:2403.04571 | S | Usefulness of a theorem as compression of provable statements | Conceptual |
| Kaliszyk & Urban, arXiv:1402.3578 | S | Lemma usefulness for automated provers | Prover performance, not human reuse |
| Veldhuizen, arXiv:cs/0508023 | S | Kolmogorov-complexity limits on library reuse | No birth-time prediction |
| REFACTOR, arXiv:2402.17032 | S | Extracts reusable Metamath lemmas from proofs | Retrospective reuse |
| Network Structure of Mathlib, arXiv:2604.24797 | S | Dependency graph statistics | Static |
| Ribeiro et al., Metamath graph analysis | S | Degree distributions in Metamath | Static |
| Wang, Veugelers & Stephan 2017 | S | Novel papers: higher variance, delayed recognition | Social citations |
| Urn models with triggering (arXiv:2401.10114, 2307.06147) | S | Adjacent-possible dynamics (shortlisted Q2) | – |
| GuessingGame (arXiv:2509.19593) | S | Information gain of questions (shortlisted Q3) | – |

## How the ideas connect

- **Compression → value** (information theory, AI mathematician proposals) predicts that long-proof, short-statement theorems get used.
- **Applicability → use** (pattern matching, software reuse) predicts that short, general statements get used.
- **Library economy** (minimum description length) says what a rational library keeps, and so what a survivor sample looks like.
- **Recognition over time** (science of science) asks how long one must wait before use reveals importance.

The unresolved point is whether the first idea describes *use* or only *esteem*. The experiments separate the two.
