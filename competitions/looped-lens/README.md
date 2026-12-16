# Looped Lens Challenge · Phase 2

**Local candidate only · No official submission or score.** Checked against the [organizer's runner at 59aa1a3](https://github.com/ndif-team/looped-lens-challenge/tree/59aa1a3038aea47f30c37bd6b146395f754531c6) on 2026-12-16.

[Phase 2 rules](https://ndif.us/looped-lens-challenge/) · [Leaderboard on Hugging Face](https://huggingface.co/spaces/NDIF/looped-lens-challenge) · [Candidate](submission/agreement.py) · [Validation log](checks.txt)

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

The [10 visits](submission/submission.yaml) cover recurrent and late layers. Interface tests exercise all five block counts at each visit. Real multi-device execution, official practice questions, judge behavior and leaderboard results remain untested. A next experiment would compare plain, fixed and gated readouts on identical practice visits before choosing any entry.

The event uses NDIF for execution and admission. See the [participation rules](https://github.com/ndif-team/looped-lens-challenge#rules) for registration, terms and publication. This directory contains no account information or registration materials.
