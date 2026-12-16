# Looped Lens Challenge · Phase 2

**Local candidate only · No official submission or score.** Checked against the [organizer's runner at 59aa1a3](https://github.com/ndif-team/looped-lens-challenge/tree/59aa1a3038aea47f30c37bd6b146395f754531c6) on 2026-12-16.

[Phase 2 rules](https://ndif.us/looped-lens-challenge/) · [Leaderboard on Hugging Face](https://huggingface.co/spaces/NDIF/looped-lens-challenge) · [Candidate](submission/agreement.py) · [Validation log](checks.txt)

## What changed when we held the readout fixed?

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

The next experiment needs new questions, with arithmetic and calendar templates split by construction. Keep visits fixed when testing a new readout. The live NDIF runtime and leaderboard judge remain untested.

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
