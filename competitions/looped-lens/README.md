# Looped Lens Challenge · Phase 2

**Local candidate only · No official submission or score.** Checked against the [organizer's runner at 59aa1a3](https://github.com/ndif-team/looped-lens-challenge/tree/59aa1a3038aea47f30c37bd6b146395f754531c6) on 2026-12-16.

[Phase 2 rules](https://ndif.us/looped-lens-challenge/) · [Leaderboard on Hugging Face](https://huggingface.co/spaces/NDIF/looped-lens-challenge) · [Current lens source](lexical_template.py) · [Validation log](lexical-checks.txt)

**[Where does intermediate reasoning go?](passes/)** · [Download Loop Pass Lab](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/passes/loop-pass-lab.zip) · [Interactive report in Chinese](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/passes/report.html)

We compared aligned layers across three passes of Inkling 2 Mini. On 2,175 new public examples, distilling the final distribution reduced exact top-ten target retrieval from 8.23% to 7.19%. On a separate factual benchmark, the original lexical lens passed 238/321 against 178/321 for a supervised map. The paper includes a matched-answer analysis and five-fold probe controls. All results are offline.

## Residual Lens · Testing unseen targets

[Download the offline Chinese report](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/residual/report.html) · [Results and trained decoders](residual/) · [Run on local states](residual/inspect_states.py)

A rank-128 decoder trained on 7,942 examples improved local passes from 88 to 109 on 216 questions from eleven held-out families. On 190 additional prompts, translation and a merged ranking both passed 82 versus 70 for the original. Both lost ground on previously unseen target words. The original remains the candidate. No official score.

## Loop Probe · Matched arithmetic controls

[Download ten trained probes and the interactive report](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/loop_probe/loop-probe.zip) · [Study, controls and limitations](loop_probe/) · [New paired dataset](loop_probe/controls/pairs.csv)

The development-selected probe correctly assigned two possible intermediate values to 63 of 91 same-answer pairs. Only 5 pairs had both correct first choices over the full 51-value vocabulary. The 768 newly generated pairs are a separate bank for future inference. This diagnostic study uses public cached states. The submitted-token interface remains unchanged.

## Lexical Lens · More distinct words per readout

**[Download the offline kit](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/lexical-lens.zip)** · [Instructions](KIT.md) · [SHA-256](lexical-lens.sha256) · [Reproduce](REPLAY.md#repeat-the-calibration-and-lexical-studies)

Unzip and run `python -B demo.py` with Python 3.10 or later. The included example uses synthetic rankings and runs offline with the standard library. The separate `entry/` folder contains the candidate for the organizer's runner. Live testing still needs NDIF access.

The starter's ten highest scores may include punctuation, control tokens or several variants of the same word. Lexical Lens keeps the model scores and visits fixed, skips nonlexical tokens, then retains the highest-ranked representative of each word after trimming whitespace and folding case. A static class table maps 200,058 vocabulary IDs to 133,802 groups and excludes 5,751 IDs. The [builder](build_lexical.py) uses the public tokenizer alone. This can lose information on tasks requiring symbols or partial characters.

### What the additional hits mean

In [a follow-up with a same-operation control](NUMERIC.md), 253 of 261 earlier misses never named the target in the ten returned lists. We tested a numeric variant on 352 new arithmetic questions. It passed 72 against 60 for Lexical Lens, yet its lift was larger when readouts were assigned to unrelated questions of the same operation kind. The previous lexical filter also showed this pattern on the two arithmetic families. Increased coverage of common numbers can raise the exact-match score. The evidence is insufficient to claim better decoding of individual intermediate values. The numeric variant remains experimental and the kit is unchanged.

### Round three · 323 previously unscored public questions

| Family | Plain | Lexical Lens | Extra passes |
|---|---:|---:|---:|
| Two operations | 6/80 | 13/80 | 7 |
| Arithmetic steps | 0/62 | 1/62 | 1 |
| Recall while copying | 1/62 | 1/62 | 0 |
| Typo completion | 28/39 | 29/39 | 1 |
| Two operations with single digits | 13/80 | 18/80 | 5 |
| **Total** | **48/323** | **62/323** | **14** |

**Mean family accuracy rose from 19.43% to 23.27%.** The paired difference was +3.84 percentage points, with a 95% bootstrap interval of +2.00 to +6.00 points. No previously passing question failed. Thirteen of fourteen gains came from arithmetic. Removing any one family left the mean difference positive. Four families share templates with previously inspected data. The interval resamples questions within families and cannot establish performance on new templates.

The [predefined protocol](ROUND3.md) used public cached activations and the organizer's local string matcher. [Bfloat16](lexical.json) and [unrounded float32](sensitivity.json) logits gave identical aggregate outcomes. Both methods passed 6 of 10 known practice questions. The [verification log](verified.txt) covers input separation, artifact integrity and the isolated demo. Live execution, the private tasks and the leaderboard judge remain untested.

In a [follow-up analysis](components.json), filtering alone gave 62/323 and variant merging alone gave 49/323. On the earlier 288 questions, plain, filtering, merging and the combined method passed 54, 59, 56 and 60 respectively. Those 288 items had already been evaluated. They provide an exploratory check. The next live test should cover punctuation-sensitive prompts and the official practice set.

### Round two · Removing shared directions hurt transfer

The [calibration study](ROUND2.md) estimated a mean and three principal directions separately at each visit from 128 unlabeled training examples. Subtracting those directions led on [development](development.json) at 48.20% versus 46.45% for plain. On [340 disjoint public items](fresh.json) the result reversed to 22.25% versus 25.75%, with five gains and nineteen losses. Eleven net losses came from typo completion. The [paired interval](uncertainty.json) was −7.00 to 0.00 percentage points. We dropped this variant. Each round uses different tasks, so compare each lens only to its own matched baseline.

## Round one · What changed when we held the readout fixed?

Agreement recovered 14 net passes when we switched its ten visits to the starter schedule on 288 public auxiliary questions. The plain starter still led by two. We kept Agreement as a research candidate. There is no evidence here to recommend submitting it.

**[Download the offline comparison](https://github.com/StarDataCraft/autonomous-research/raw/refs/heads/main/competitions/looped-lens/report.html)** · [Study plan](PROTOCOL.md) · [Data, licenses and reproduction](REPLAY.md) · [Cache audit](audit.txt)

The comparison uses public Inkling 2 Mini activations from garipovroma's CHARLIE release, the matching output weights and the organizer's string matcher. Each percentage is the unweighted mean of four family pass rates. The question counts in the last column pool the families, so the percentages and pooled fractions can differ.

| Readout | Ten visits | Validation, 152 | Holdout, 288 | Holdout passes |
|---|---|---:|---:|---:|
| Plain | Starter | 46.45% | 23.55% | 54 |
| Agreement | Starter | 46.11% | 22.89% | 52 |
| Plain | Spread | 43.12% | 18.06% | 37 |
| Agreement | Spread | 43.64% | 18.84% | 38 |

The starter visits include 43 through 47. Spread is the candidate's original [schedule](submission/submission.yaml). Both methods return one list of ten tokens per visit.

- **Practice.** Five methods passed the same 6 of 10 official public practice questions in [two precision settings](practice.txt). At the final state all ten top predictions and all 100 top-ten memberships reproduced the cache. These checks cover the output projection. They cannot validate every intermediate block reconstruction.
- **Initial comparison.** The plain starter tied a late schedule on [validation](val.json) and won the predeclared tie-break. On the [public auxiliary holdout](test.json), it passed 16 questions missed by the original candidate. The candidate had no exclusive passes. The differences were nine arithmetic, five calendar and two landmark questions.
- **Exploratory comparison.** We crossed both methods with both schedules after seeing the initial holdout. All five previously measured cells across the two splits reproduced their per-family counts. [Paired outcomes](matched.json) separate gains from losses. The same public holdout cannot serve as fresh confirmation.

The follow-up rounds above hold the visit schedule fixed. Testing with fully disjoint template families remains open.

## Should a lens use the saved block states?

A hidden state can contain a useful direction even when earlier blocks point elsewhere. The [candidate](submission/) preserves the running state and adds bounded support from the saved blocks supplied at that same visit and position. It skips the embedding row. Each remaining unit vector is scaled by its positive cosine with the running state. Their mean is scaled to at most half the running norm and added before the model's final normalization and vocabulary projection. One top-ten list is returned. The method uses no training data, prompt text, other token positions, other visits, or external calls.

The hypothesis is that agreement can retain some benefit of averaging while limiting the cost of stale evidence. A synthetic retrieval check used 512 random unit vectors, a noisy query, three saved states and 1,000 trials per condition. The fixed variant adds the same support without cosine weighting.

| Signal in saved states | Plain top-10 hits | Fixed mix | Agreement |
|---|---:|---:|---:|
| Same target | 687 | 994 | 740 |
| Unrelated target | 687 | 619 | 687 |
| Opposite target | 687 | 35 | 680 |
| Mixed targets | 687 | 946 | 714 |
| Shared distractor | 659 | 653 | 663 |

The fixed mix wins when the saved states are useful. The gate reduces the loss under opposing signals but still falls below the plain baseline. This toy setup is a stress test of the mechanism. It cannot predict an Inkling leaderboard score. The simulation uses 128-dimensional vectors and float32. Separate interface checks use 2,304-dimensional bfloat16 states and a small random CPU head.

## Reproduce locally

Use a trusted checkout of the organizer's repository at the revision above. With its dependencies available, run the following from this folder. The recorded checks used PyTorch 2.14.1+cpu. The official manifest reader, function loader and packager run locally. No model weights or NDIF requests are needed for these checks.

```sh
python -B check.py /path/to/looped-lens-challenge
python -B simulation.py
```

The [10 visits](submission/submission.yaml) cover recurrent and late layers. Interface tests exercise five block counts at each visit. The [input test](smoke.txt) uses the official loader with six original questions and a negative control. The input test makes no model calls.

The event uses NDIF for execution and admission. See the [participation rules](https://github.com/ndif-team/looped-lens-challenge#rules) for registration, terms and publication. This directory contains no account information or registration materials.
